package scallama.pull

import PullFailure.*
import scallama.gguf.GgufError
import scallama.model.ModelStore
import scallama.traverse
import java.io.{IOException, InputStream, OutputStream}
import java.net.{ConnectException, NoRouteToHostException, SocketTimeoutException, URI, UnknownHostException, http}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{FileSystemException, Files, OpenOption, Path}
import java.nio.file.StandardCopyOption.{ATOMIC_MOVE, REPLACE_EXISTING}
import java.nio.file.StandardOpenOption.{APPEND, CREATE, TRUNCATE_EXISTING, WRITE}
import scala.annotation.tailrec
import scala.util.{Try, Using}

/** A model that is whole in a store.
  *
  * @param fetched  the files that were fetched
  * @param here     the files the store already had
  * @param linked   the files another store has, each with its path; the store links to them
  * @param licences what the model's licence is called, as far as it says
  */
final case class Pulled(name: PullName, store: Path, manifest: Manifest, fetched: Seq[Layer], here: Seq[Layer], linked: Seq[(Layer, Path)], licences: Seq[String], choices: Seq[String] = Nil):
  /** The files with the text of its licence. */
  def licenceFiles: Seq[Path] = manifest.licences.map(layer => store.resolve("blobs").resolve(layer.digest.file))

/** Fetches a model as a registry gives it out.
  *
  * It fetches the manifest, then every file the manifest names as a blob called by its
  * digest, and then writes the manifest into the store last. Thus a name leads only to a
  * model that is whole. A split GGUF has a local manifest outside the registry store.
  *
  * A file arrives under another name (`….part`). It is read again from the disk and checked
  * against its digest, and only then does it get its name. Thus a file that has a blob's
  * name is whole, whenever the process ends. A file that a broken transfer left is asked to
  * be continued.
  *
  * @param pause what is done between two tries
  * @param tries how often a request is made while the network or the registry fails
  */
final class Puller(transport: Transport, progress: Progress = Progress.Silent, pause: () => Unit = () => Thread.sleep(2000), tries: Int = 5):
  def pull(name: PullName, store: Path, others: Seq[Path] = Nil): Either[PullFailure, Pulled] =
    for
      source   <- manifest(name)
      manifest  = source.manifest
      root      = if source.split then ModelStore.splitRoot(store) else store
      blobs     = root.resolve("blobs")
      _        <- templateFits(name, manifest)
      _        <- available(name, store, source.split)
      _        <- written(blobs)(Files.createDirectories(blobs))
      (here, absent)   = manifest.layers.partition(layer => Files.isRegularFile(blobs.resolve(layer.digest.file)))
      stores           = if source.split then others.map(ModelStore.splitRoot) else others
      (linked, wanted) = absent.partitionMap(layer => link(layer, blobs, stores).map(layer -> _).toLeft(layer))
      _ <- if source.split then room(blobs, wanted) else Right(())
      fetched <- fetched(source, wanted, blobs)
      _ <- if source.split then written(blobs)(SplitStore.assemble(root, manifest)) else Right(())
      _ <- available(name, store, source.split)
      _ <- written(root.resolve(name.place))(place(root, name, manifest))
    yield
      val info = source.card.orElse(Option.when(name.origin == Origin.HuggingFace)(card(name)).flatten)
      Pulled(name, root, manifest, fetched.fetched, here ++ fetched.found, linked, licences(info, manifest, blobs), info.fold(Nil)(Hub.choices))

  /** A whole file in this store would hide the split model, including one pulled concurrently. */
  private def available(name: PullName, store: Path, split: Boolean): Either[PullFailure, Unit] =
    Either.cond(!split || !Files.exists(store.resolve(name.place)), (),
      InvalidParts(name, s"a registry manifest already has this name in $store. Choose another store with OLLAMA_MODELS"))

  /** Credit the prefix of each interrupted file. A larger partial will be discarded. */
  private def room(blobs: Path, wanted: Seq[Layer]): Either[PullFailure, Unit] =
    written(blobs) {
      val need = wanted.map { layer =>
        val part = blobs.resolve(layer.digest.file + ".part")
        // Another pull may have finished since this layer was found missing.
        BlobLock.holding(part) {
          if Files.isRegularFile(blobs.resolve(layer.digest.file)) then 0L
          else
            val have = size(part)
            if have <= layer.size then layer.size - have else layer.size
        }
      }.sum
      val free = Files.getFileStore(blobs).getUsableSpace
      Either.cond(need <= free, (), NotWritten(blobs, s"the remaining files need $need bytes and only $free bytes are free"))
    }.flatMap(identity)

  /** What Hugging Face's own interface says of a repository; nothing where it does not answer. */
  def card(name: PullName): Option[ujson.Value] =
    text(Hub.card(name.repository)).toOption.collect { case (200, body) => Try(ujson.read(body)).toOption }.flatten

  private def manifest(name: PullName): Either[PullFailure, Download] =
    text(name.manifestUrl, Seq("Accept" -> "application/vnd.docker.distribution.manifest.v2+json")).flatMap {
      case (200, body) =>
        Manifest.parse(body).toRight(NotAManifest(name.origin.host)).flatMap(found => Either.cond(found.weights.length == 1, Download(name, found), WeightLayers(name, found.weights.length)))
      // Hugging Face answers 400 for a tag it has no file for or a split one, and for a repository without GGUF files.
      case (400, body) if name.origin == Origin.HuggingFace =>
        val said = Try(ujson.read(body)("error").str).toOption.fold("")(Hub.plain)
        if said.contains("sharded") then split(name, InParts(name))
        else if said.contains("tag") then split(name, NoQuantization(name, card(name).fold(Nil)(Hub.quantizations)))
        else Left(Refused(name, said))
      case (404, _) if name.origin == Origin.HuggingFace => split(name, NotThere(name))
      case (status, _) => Left(refusal(name, status))
    }

  private def split(name: PullName, missing: => PullFailure): Either[PullFailure, Download] =
    text(Hub.card(name.repository) + "?blobs=true").flatMap {
      case (200, body) => Download.split(name, body)
      case (404, _)    => Left(missing)
      case (status, _) => Left(refusal(name, status))
    }

  /** What a status that is not an answer means. Hugging Face answers 401 for a repository
    * that is not there, and also for one that is private.
    */
  private def refusal(name: PullName, status: Int): PullFailure = status match
    case 404                                            => NotThere(name)
    case 401 | 403 if name.origin == Origin.HuggingFace => NotThere(name)
    case _                                              => Registry(name.origin.host, status)

  /** A template layer is text that the engine reads whole, so `pull` refuses one over the
    * limit before it fetches any file of the model.
    */
  private def templateFits(name: PullName, manifest: Manifest): Either[PullFailure, Unit] =
    manifest.declarations
      .collectFirst { case layer if layer.kind == Manifest.Template && layer.size > ModelStore.TemplateBytes => TemplateTooLarge(name, layer.size, ModelStore.TemplateBytes) }
      .toLeft(())

  /** What a pull fetched, and what another pull had completed under the lock. */
  private final case class Fetched(fetched: Seq[Layer], found: Seq[Layer])

  /** Makes a file in this store from a file that another store has. It is a second name for
    * that file, or, where the two stores are not on one disk or the file belongs to another
    * user, a link that leads to it. The other store's file is checked against its digest
    * first. Returns None if no other store has the file.
    */
  private def link(layer: Layer, blobs: Path, others: Seq[Path]): Option[Path] =
    val file = blobs.resolve(layer.digest.file)
    val part = blobs.resolve(layer.digest.file + ".part")
    others.iterator
      .map(_.resolve("blobs").resolve(layer.digest.file))
      .find(elsewhere => Try(Files.isRegularFile(elsewhere) && Files.size(elsewhere) == layer.size && Digest.of(elsewhere) == layer.digest).getOrElse(false))
      .filter { elsewhere =>
        Try(BlobLock.holding(part) {
          // A pull that finished while this one looked in another store has created the file.
          // Keep that file, and let `blob` count it as found.
          if Files.isRegularFile(file) then false
          else
            // A link from an earlier pull that leads nowhere any more is in the way.
            Files.deleteIfExists(file)
            val linked = Try(Files.createLink(file, elsewhere)).getOrElse(Files.createSymbolicLink(file, elsewhere.toRealPath()))
            if Try(Files.isRegularFile(linked) && Files.size(linked) == layer.size).getOrElse(false) then true
            else
              Files.deleteIfExists(linked)
              false
        }).getOrElse(false)
      }

  private def fetched(source: Download, wanted: Seq[Layer], blobs: Path): Either[PullFailure, Fetched] =
    progress.begin(Manifest.bytes(wanted))
    try
      // The first part may have been found locally, so check it before any other file.
      val (first, rest) = wanted.span(layer => source.split && layer == source.manifest.layers.head)
      def fetch(layers: Seq[Layer]) = layers.traverse(layer => blob(source, layer, blobs)).map(_.flatten)
      for
        start <- fetch(first)
        _     <- if source.split then written(blobs) {
                   val weights = source.manifest.weights
                   SplitStore.first(blobs.resolve(weights.head.digest.file), weights.size)
                 } else Right(())
        end   <- fetch(rest)
        all    = start ++ end
      yield Fetched(all, wanted.diff(all))
    finally progress.end()

  /** Fetches one file: what is already there is continued, then the file is checked and
    * named. Returns None if another pull completed the file while this pull waited for the
    * lock.
    */
  private def blob(source: Download, layer: Layer, blobs: Path): Either[PullFailure, Option[Layer]] =
    val file = blobs.resolve(layer.digest.file)
    val part = blobs.resolve(layer.digest.file + ".part")
    written(part)(BlobLock.holding(part) {
      if Files.isRegularFile(file) then
        progress.kept(layer.size)
        Right(None)
      else
        for
          _ <- written(part) {
            Files.deleteIfExists(file) // a link that leads nowhere any more
            if Files.isRegularFile(part) && Files.size(part) > layer.size then Files.delete(part)
            progress.kept(size(part))
          }
          _ <- again(tries)(() => transfer(source, layer, part))
          fetched <- written(part)(Digest.of(part) == layer.digest).flatMap { whole =>
            if whole then written(file)(Files.move(part, file, ATOMIC_MOVE)).map(_ => Some(layer))
            else written(part)(Files.delete(part)).flatMap(_ => Left(WrongDigest(layer.digest)))
          }
        yield fetched
    }).flatMap(identity)

  private def size(part: Path): Long = if Files.isRegularFile(part) then Files.size(part) else 0L

  /** One request for the missing part of a file. It is done when the file has its full size. */
  private def transfer(source: Download, layer: Layer, part: Path): Either[PullFailure, Unit] =
    val name = source.name
    val host = name.origin.host
    val have = size(part)
    // An empty file is never requested: its part file is created here, empty.
    if have == layer.size then written(part)(if !Files.exists(part) then Files.createFile(part): Unit).map(_ => ())
    else
      asked(host) {
        transport.fetch(source.url(layer.digest), if have > 0 then Seq("Range" -> s"bytes=$have-") else Nil) {
          case (206, body) if have > 0 => copy(body, part, layer.size - have, APPEND)
          // The whole file, whether it was asked for or not: what was there is overwritten.
          case (200, body) =>
            progress.lost(have)
            copy(body, part, layer.size, TRUNCATE_EXISTING)
          // The registry has no such range: what is here is not the start of its file.
          case (416, _) =>
            progress.lost(have)
            written(part)(Files.delete(part)).flatMap(_ => Left(BrokenOff(host)))
          case (404, _)    => Left(NoFile(name, layer.digest))
          case (status, _) => Left(refusal(name, status))
        }
      }.flatMap { _ =>
        val now = size(part)
        if now == layer.size then Right(())
        else if now < layer.size then Left(BrokenOff(host))
        else written(part)(Files.delete(part)).flatMap(_ => Left(WrongDigest(layer.digest)))
      }

  /** Writes what arrives to the file, and at most one byte beyond what is expected. An answer
    * that is longer than the file is not the file, and the one extra byte shows that. No read
    * asks for zero bytes: a body answers such a read at once, which would be a loop.
    */
  private def copy(body: InputStream, part: Path, expected: Long, how: OpenOption): Either[PullFailure, Unit] =
    val buffer = new Array[Byte](Digest.BlobBufferBytes)
    @tailrec def go(out: OutputStream, arrived: Long): Either[PullFailure, Unit] =
      val room = expected - arrived
      val count =
        if room > 0 then body.read(buffer, 0, Math.min(buffer.length.toLong, room).toInt)
        else if room == 0 then body.read(buffer, 0, 1) // one byte beyond the file, to see whether there is more
        else -1
      if count < 0 then Right(())
      else
        written(part)(out.write(buffer, 0, count)) match
          case Left(failure) => Left(failure)
          case Right(())     =>
            progress.advance(count)
            go(out, arrived + count)
    written(part)(Files.newOutputStream(part, CREATE, WRITE, how)).flatMap(Using.resource(_)(go(_, 0L)))

  /** The manifest as it was received, under a name of its own first and then under the model's. */
  private def place(store: Path, name: PullName, manifest: Manifest): Unit =
    val file = store.resolve(name.place)
    Files.createDirectories(file.getParent)
    val draft = Files.createFile(file.resolveSibling(s".manifest-${java.util.UUID.randomUUID()}.part"))
    try
      Files.writeString(draft, manifest.text)
      Files.move(draft, file, ATOMIC_MOVE, REPLACE_EXISTING): Unit
    finally Files.deleteIfExists(draft): Unit

  /** The name of the licence. It comes from Hugging Face where the model is from there and
    * Hugging Face gives one; otherwise it is the first non-empty line of each licence text
    * that the model comes with.
    */
  private def licences(info: Option[ujson.Value], manifest: Manifest, blobs: Path): Seq[String] =
    info.flatMap(Hub.licence).fold(
      manifest.licences.flatMap(layer => Try(Using.resource(Files.newInputStream(blobs.resolve(layer.digest.file)))(in => String(in.readNBytes(4096), UTF_8))).toOption)
        .flatMap(_.linesIterator.map(Hub.plain).find(_.nonEmpty)),
    )(Seq(_))

  /** A short answer as text, with its status. Anything longer than a manifest is cut. */
  private def text(url: String, headers: Seq[(String, String)] = Nil): Either[PullFailure, (Int, String)] =
    val host = URI.create(url).getHost
    again(tries) { () =>
      asked(host)(Right(transport.fetch(url, headers)((status, body) => status -> String(body.readNBytes(1 << 22), UTF_8)))).flatMap {
        case (status, _) if Registry(host, status).passing => Left(Registry(host, status))
        case answer                                        => Right(answer)
      }
    }

  /** A step, repeated after a pause while its failure is one that can clear up. */
  @tailrec private def again[A](left: Int)(step: () => Either[PullFailure, A]): Either[PullFailure, A] =
    step() match
      case Left(failure) if failure.passing && left > 1 =>
        pause()
        again(left - 1)(step)
      case result => result

  /** A request, with failures of the network turned into a failure that can be reported. */
  private def asked[A](host: String)(request: => Either[PullFailure, A]): Either[PullFailure, A] =
    try request
    catch
      case _: http.HttpTimeoutException | _: SocketTimeoutException => Left(TimedOut(host))
      case e: IOException if Puller.unreached(e)                                      => Left(NoNetwork(host))
      case _: IOException                                                             => Left(BrokenOff(host))

  /** A change to the store, with failures of the disk turned into a failure that can be reported. */
  private def written[A](path: Path)(change: => A): Either[PullFailure, A] =
    try Right(change)
    catch
      case GgufError(said) => Left(BadHeader(said.filterNot(_.isControl).takeRight(600)))
      case e: FileSystemException => Left(NotWritten(path, Option(e.getReason).getOrElse("it may not be written")))
      case e: IOException         => Left(NotWritten(path, Option(e.getMessage).getOrElse("the disk failed")))

object Puller:
  /** Whether a failure says that the host was never reached: no route, no name, nobody listening. */
  private def unreached(error: Throwable): Boolean =
    Iterator.iterate(Option(error))(_.flatMap(e => Option(e.getCause))).takeWhile(_.isDefined).flatten.take(8).exists {
      case _: ConnectException | _: UnknownHostException | _: NoRouteToHostException | _: java.nio.channels.UnresolvedAddressException => true
      case _                                                                                                                                                       => false
    }
