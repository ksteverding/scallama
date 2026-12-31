package scallama.model

import scallama.gguf.SplitParts
import scallama.pull.{Manifest, Origin, PullName, SplitStore}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{FileVisitResult, Files, NoSuchFileException, Path, SimpleFileVisitor}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}
import java.io.IOException
import java.nio.file.attribute.BasicFileAttributes
import scala.collection.mutable

/** A model in a local Ollama store.
  *
  * @param name      the model and its tag, as `run` and `--model` take them
  * @param bytes     the size of all its files together
  * @param weights   the GGUF file with its weights, or the first part of a split GGUF
  * @param projector the file with its image or sound encoder, if it comes with one
  */
final case class StoredModel(name: String, bytes: Long, weights: Path, projector: Option[Path])

/** The models selected in store order, with diagnostics for incomplete models and unreadable entries. */
final case class StoreListing(models: Seq[StoredModel], unreadable: Seq[String])

/** Resolves a model reference to a GGUF file. The reference is either a path or the name of a
  * model already pulled into a local store by `scallama pull` or by Ollama. Examples are
  * `qwen3:0.6b`, or `hf.co/OWNER/REPO:Q4_K_M` for one from Hugging Face, which both keep under
  * the host's name.
  */
object ModelStore:
  /** The largest size a chat template may be. Published templates are tens of kilobytes. A file
    * of a megabyte is not a template; it is a file that would be read whole into the heap.
    */
  private[scallama] val TemplateBytes = 1 << 20

  private def chosen: Option[Path] = sys.env.get("OLLAMA_MODELS").filter(_.nonEmpty).map(Path.of(_))
  private def home: Path           = Path.of(sys.props("user.home"), ".ollama", "models")

  private def ollamaRoots: Seq[Path] =
    chosen.toSeq ++ Seq(Path.of("/var/lib/ollama"), Path.of("/usr/share/ollama/.ollama/models"), home)

  /** The stores, in the order in which a name is looked for in them. */
  private[scallama] def roots: Seq[Path] = ollamaRoots

  /** Split models have their own manifests and blobs outside Ollama's folders. */
  private[scallama] def splitRoot(root: Path): Path = root.resolve("scallama")

  /** The stores the user may create where they do not exist: the one `OLLAMA_MODELS` names and
    * the one in the home folder. The others belong to an Ollama service.
    */
  private[scallama] def own: Seq[Path] = chosen.toSeq :+ home

  def resolve(ref: String): Either[String, Path] = resolve(ref, ollamaRoots)

  private[scallama] def resolve(ref: String, roots: Seq[Path]): Either[String, Path] =
    val direct = Path.of(ref)
    if Files.isRegularFile(direct) then Right(direct)
    else firstManifest(ref, roots).toRight(unknown(ref)).flatMap(_.weights)

  /** A named encoder's default serving window, where its Ollama package sets num_ctx. */
  def encoderContext(ref: String): Option[Int] =
    packaged(ref, Manifest.Settings).toOption.flatten
      .flatMap(path => Try(ujson.read(Files.readString(path))("num_ctx").num).toOption)
      .collect { case n if n.isValidInt && n > 0 => n.toInt }

  private[scallama] def packagedAssistant(ref: String, roots: Seq[Path]): Either[String, Option[Path]] =
    packaged(ref, Manifest.Draft, roots)

  def assistant(ref: String): Either[String, Path] =
    if Files.isRegularFile(Path.of(ref)) then Left("--draft on needs an Ollama model name; use --draft FILE with a GGUF target")
    else firstManifest(ref, ollamaRoots).toRight(unknown(ref)).flatMap(_.blob(Manifest.Draft)).flatMap(
      _.toRight(s"'$ref' comes without a drafter: leave --draft out, or name one with --draft MODEL or --draft FILE"))

  /** Prefers the embedded template. Ollama puts GPT-OSS's tool manuals, and the form of
    * Mistral 3's calls, in a template layer alongside the weights. A GGUF opened by path has only
    * its embedded metadata. A template layer over `TemplateBytes` is refused after one byte more
    * than that was read, so it cannot take the heap.
    */
  def chatTemplate(ref: String, file: scallama.gguf.GgufFile): Option[String] =
    file.get[String]("tokenizer.chat_template").orElse {
      if Set("gpt-oss", "mistral3")(file[String]("general.architecture")) then optionalBlob(ref, Manifest.Template).map(path => template(ref, path))
      else None
    }

  private def template(ref: String, path: Path): String =
    val bytes =
      try Using.resource(Files.newInputStream(path))(_.readNBytes(TemplateBytes + 1))
      catch case error: IOException =>
        throw IllegalArgumentException(s"the chat template of '$ref' at $path cannot be read (${scallama.Messages.text(error)}).${pullAgain(ref)}", error)
    if bytes.length > TemplateBytes then
      throw IllegalArgumentException(
        s"the chat template of '$ref' at $path is at least ${bytes.length} bytes, over the $TemplateBytes-byte limit for a template: the file is not a chat template, and the model is not started. Remove it, then pull the model again")
    String(bytes, UTF_8)

  /** The file with the image encoder that an Ollama model comes with, if it has one. */
  def projector(ref: String): Option[Path] = optionalBlob(ref, Manifest.Projector)

  private def optionalBlob(ref: String, kind: String): Option[Path] =
    packaged(ref, kind).fold(said => throw IllegalArgumentException(said), identity)

  private def packaged(ref: String, kind: String, roots: Seq[Path] = ollamaRoots): Either[String, Option[Path]] =
    if Files.isRegularFile(Path.of(ref)) then Right(None)
    else firstManifest(ref, roots) match
      case None        => Right(None)
      case Some(entry) => entry.blob(kind)

  private def firstManifest(ref: String, roots: Seq[Path]): Option[StoreManifest] =
    val relative = manifest(ref)
    lazy val hub = (ref.startsWith("hf.co/") || ref.startsWith("huggingface.co/")) && PullName.parse(ref).exists(_.origin == Origin.HuggingFace)
    def in(root: Path, split: Boolean): Option[StoreManifest] =
      val path = root.resolve(relative)
      Option.when(Files.isRegularFile(path))(StoreManifest(root, ref, path, split))
    roots.iterator.flatMap { root =>
      in(root, split = false).orElse(if hub then in(splitRoot(root), split = true) else None)
    }.nextOption()

  private final case class StoreManifest(root: Path, name: String, path: Path, split: Boolean):
    private lazy val text   = Files.readString(path)
    private lazy val layers = ujson.read(text)("layers").arr

    private def read[A](value: => A): Either[String, A] =
      Try(value).toEither.left.map(error => s"the manifest $path cannot be read (${scallama.Messages.text(error)}).${pullAgain(name)}")

    private def declared(kind: String): Either[String, Option[Path]] = read {
      layers.find(_("mediaType").str == kind).map(layer => root.resolve("blobs").resolve(layer("digest").str.replace(':', '-')))
    }

    private def incomplete(reason: String): String =
      s"the files of '$name' are not all in the store: $reason.${pullAgain(name)}"

    def blob(kind: String): Either[String, Option[Path]] =
      declared(kind).flatMap {
        case Some(file) if !readable(file) => Left(incomplete(s"$path lists $kind at $file, which cannot be read"))
        case found                         => Right(found)
      }

    /** Ollama keeps the parts of a split GGUF as one layer each, without the names they are found by. */
    def weights: Either[String, Path] =
      read(layers.count(_("mediaType").str == Manifest.Weights)).flatMap { parts =>
        if split then splitWeights(parts)
        else if parts > 1 then Left(s"the store keeps '$name' as a split GGUF of $parts files, which is read from files only: give the path of its first file, which ends in ${SplitParts.ending(1, parts)}")
        else blob(Manifest.Weights).flatMap(_.toRight(incomplete(s"$path lists no ${Manifest.Weights} layer")))
      }

    private def splitWeights(count: Int): Either[String, Path] =
      if count < 2 then Left(incomplete(s"$path lists fewer than two parts of a split GGUF"))
      else read(SplitStore.parts(root, text, count)).flatMap { files =>
        files.find(file => !readable(file)) match
          case Some(file) => Left(incomplete(s"the part at $file cannot be read"))
          case None       => Right(files.head)
      }

    def model: Either[String, StoredModel] =
      for
        file      <- weights
        projector <- declared(Manifest.Projector)
        bytes     <- read(layers.iterator.map(_("size").num.toLong).sum)
      yield StoredModel(name, bytes, file, projector.filter(readable))

    private def readable(file: Path): Boolean = Files.isRegularFile(file) && Files.isReadable(file)

  /** Whether `ref` names a file here, rather than a model a pull can fetch. */
  private def pathLike(ref: String): Boolean =
    ref.toLowerCase.endsWith(".gguf") || ref.startsWith("/") || ref.startsWith(".") || ref.startsWith("~")

  /** Whether a pull can fetch `ref`. This is a name from Ollama's registry or from Hugging Face
    * that the pull parser takes, not a path. A tag with a character the parser refuses gets no advice.
    */
  private def fetchable(ref: String): Boolean =
    !pathLike(ref) && PullName.parse(ref).isRight

  private def pullAgain(ref: String): String =
    if fetchable(ref) then s" scallama pull $ref fetches it again." else ""

  /** The message for a reference that leads to nothing. For a name, it says how to get the model. */
  private[scallama] def unknown(ref: String): String =
    if pathLike(ref) then s"no such file: $ref"
    else s"'$ref' is neither a file nor a model in a local store: scallama pull $ref fetches it"

  /** The path where a store keeps the manifest of the model `ref` names, using Ollama's names.
    * A name is `model`, `namespace/model` or `host/namespace/model`, each with `:tag` or the
    * tag `latest`. Where they are not given, the registry is Ollama's own and the namespace is
    * `library`. A host may have a port, so the tag is what follows a colon after the last slash.
    */
  private[scallama] def manifest(ref: String): String =
    val colon       = ref.indexOf(':', ref.lastIndexOf('/') + 1)
    val (name, tag) = if colon >= 0 then (ref.take(colon), ref.drop(colon + 1)) else (ref, "latest")
    val repo = name.split('/') match
      case Array(model)            => s"registry.ollama.ai/library/$model"
      case Array(namespace, model) => s"registry.ollama.ai/$namespace/$model"
      case _                       => name
    s"manifests/$repo/$tag"

  /** The models of the local Ollama stores that have their weights, in name order. A model that
    * two stores have is taken from the first store, as it is for `resolve`.
    */
  def stored: Seq[StoredModel] = listing.models

  /** The same, with the manifests that could not be read. `list` can then report them while it
    * lists the others.
    */
  def listing: StoreListing = listing(ollamaRoots)

  private[scallama] def stored(roots: Seq[Path]): Seq[StoredModel] = listing(roots).models

  private[scallama] def listing(roots: Seq[Path]): StoreListing =
    val names: Seq[Either[String, String]] = roots.distinct.flatMap(root => Seq(root, splitRoot(root))).flatMap { root =>
      manifestsOf(root) match
        case Left(said)  => Seq(Left(said))
        case Right(None) => Nil
        case Right(Some(manifests)) =>
          val files    = mutable.ListBuffer.empty[Path]
          val failures = mutable.ListBuffer.empty[String]
          val visitor = new SimpleFileVisitor[Path]:
            override def visitFile(file: Path, attributes: BasicFileAttributes): FileVisitResult =
              // A manifest may be a link to a regular file, as a store that shares manifests has.
              // A link to a folder is not a manifest, and is not walked into either.
              if attributes.isRegularFile || Files.isRegularFile(file) then files += file
              FileVisitResult.CONTINUE
            override def visitFileFailed(file: Path, error: IOException): FileVisitResult =
              failures += s"$file cannot be listed (${scallama.Messages.text(error)}): what it holds is not listed"
              FileVisitResult.CONTINUE
            // A failure after a folder was visited belongs to that folder. The folders after it are still read.
            override def postVisitDirectory(dir: Path, error: IOException): FileVisitResult =
              Option(error).foreach(e => failures += s"$dir cannot be read to its end (${scallama.Messages.text(e)}): what it holds is not all listed")
              FileVisitResult.CONTINUE
          try Files.walkFileTree(manifests, visitor)
          catch case error: IOException =>
            failures += s"$manifests cannot be listed (${scallama.Messages.text(error)}): the models it holds are not listed"
          val entries = files.toList.flatMap(file => named(manifests.relativize(file).iterator.asScala.map(_.toString).toList))
          entries.map(Right(_)) ++ failures.toList.map(Left(_))
    }
    val attempts = names.distinct.flatMap {
      case Right(name) => firstManifest(name, roots).map(_.model)
      case Left(said)  => Some(Left(said))
    }
    StoreListing(
      attempts.collect { case Right(model) => model }.sortBy(_.name),
      attempts.collect { case Left(said) => said }.distinct,
    )

  /** The folder of a store's manifests, or the reason it cannot be read. Returns None where the
    * store has never been written and so has no manifests folder; that is not a failure.
    */
  private def manifestsOf(root: Path): Either[String, Option[Path]] =
    val manifests = root.resolve("manifests")
    try
      val attributes = Files.readAttributes(manifests, classOf[BasicFileAttributes])
      if attributes.isDirectory then Right(Some(manifests))
      else Left(s"$manifests is not a folder: the models it would hold are not listed")
    catch
      case _: NoSuchFileException => Right(None)
      case error: IOException =>
        Left(s"$manifests cannot be listed (${scallama.Messages.text(error)}): the models it holds are not listed")

  /** The shortest name of the model whose manifest lies at `parts`. Returns None for a file in
    * the store that no name leads to.
    */
  private[scallama] def named(parts: List[String]): Option[String] =
    val name = parts match
      case "registry.ollama.ai" :: "library" :: model :: tag :: Nil => s"$model:$tag"
      case "registry.ollama.ai" :: namespace :: model :: tag :: Nil => s"$namespace/$model:$tag"
      case _                                                         => s"${parts.dropRight(1).mkString("/")}:${parts.lastOption.getOrElse("")}"
    Option.when(!parts.exists(_.startsWith(".")) && manifest(name) == parts.mkString("manifests/", "/", ""))(name)
