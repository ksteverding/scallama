package scallama.pull

import scallama.{MadeUpGguf, MadeUpStore}
import scallama.MadeUpGguf.Meta
import scallama.model.ModelStore
import java.io.{ByteArrayInputStream, IOException, InputStream}
import java.lang.reflect.{InvocationTargetException, Proxy}
import java.net.URI
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{AccessMode, CopyOption, DirectoryStream, FileSystem, FileSystemException, Files, LinkOption, OpenOption, Path}
import java.nio.file.attribute.{BasicFileAttributes, FileAttribute, FileAttributeView, PosixFilePermissions}
import java.nio.file.spi.FileSystemProvider
import java.security.MessageDigest
import java.util.HexFormat
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit, TimeoutException}
import java.util.concurrent.atomic.AtomicBoolean
import scala.collection.mutable
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** A registry that is made up, in memory: what each address answers with, what it was asked,
  * and transfers that break off. No test here touches a network.
  */
final class MadeUpRegistry extends Transport:
  private val answers = mutable.Map.empty[String, (Int, Array[Byte])]
  private val breaks  = mutable.Map.empty[String, Int]

  /** Every request made, with its headers, in order. */
  val asked = mutable.ListBuffer.empty[(String, Seq[(String, String)])]

  def answer(url: String, status: Int, body: Array[Byte]): Unit = answers(url) = (status, body)

  /** The next answer of `url` ends without its end after `bytes` bytes. */
  def breakAfter(url: String, bytes: Int): Unit = breaks(url) = bytes

  def requests(url: String): Seq[Seq[(String, String)]] = asked.toSeq.collect { case (`url`, headers) => headers }

  def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
    asked += url -> headers
    def body(bytes: Array[Byte]): InputStream = breaks.remove(url).fold(ByteArrayInputStream(bytes))(limit => BrokenStream(bytes.take(limit)))
    val from = headers.collectFirst { case ("Range", s"bytes=$start-") => start.toInt }
    answers.get(url) match
      case None                                             => sink(404, ByteArrayInputStream(Array.emptyByteArray))
      case Some((200, bytes)) if from.exists(_ >= bytes.length) => sink(416, ByteArrayInputStream(Array.emptyByteArray))
      case Some((200, bytes)) if from.isDefined             => sink(206, body(bytes.drop(from.getOrElse(0))))
      case Some((status, bytes))                            => sink(status, body(bytes))

/** A transfer that gives what it has and then fails as a connection that is cut does. */
private final class BrokenStream(bytes: Array[Byte]) extends InputStream:
  private val inner = ByteArrayInputStream(bytes)
  def read(): Int   = throw IOException("not read by the byte")
  override def read(buffer: Array[Byte], from: Int, length: Int): Int =
    if inner.available > 0 then inner.read(buffer, from, length) else throw IOException("Connection reset")

/** Uses the real filesystem, with hooks just before a rename or hard link. */
private final class PullDisk(root: Path, beforeMove: Path => Unit = _ => (), beforeLink: (Path, Path) => Unit = (_, _) => ()):
  private val disk = root.getFileSystem
  private val io   = disk.provider()
  private def real(path: Path): Path = disk.getPath(path.toString)

  private val provider = new FileSystemProvider:
    def getScheme(): String = io.getScheme()
    def newFileSystem(uri: URI, env: java.util.Map[String, ?]): FileSystem = throw UnsupportedOperationException()
    def getFileSystem(uri: URI): FileSystem = system
    def getPath(uri: URI): Path = wrap(io.getPath(uri))
    override def newFileChannel(path: Path, options: java.util.Set[? <: OpenOption], attrs: FileAttribute[?]*) =
      io.newFileChannel(real(path), options, attrs*)
    def newByteChannel(path: Path, options: java.util.Set[? <: OpenOption], attrs: FileAttribute[?]*) =
      io.newByteChannel(real(path), options, attrs*)
    def newDirectoryStream(path: Path, filter: DirectoryStream.Filter[? >: Path]) =
      io.newDirectoryStream(real(path), filter)
    def createDirectory(path: Path, attrs: FileAttribute[?]*): Unit = io.createDirectory(real(path), attrs*)
    override def createLink(link: Path, source: Path): Unit =
      beforeLink(real(link), real(source))
      io.createLink(real(link), real(source))
    override def createSymbolicLink(link: Path, target: Path, attrs: FileAttribute[?]*): Unit =
      io.createSymbolicLink(real(link), real(target), attrs*)
    def delete(path: Path): Unit = io.delete(real(path))
    def copy(from: Path, to: Path, options: CopyOption*): Unit = io.copy(real(from), real(to), options*)
    def move(from: Path, to: Path, options: CopyOption*): Unit =
      beforeMove(real(to))
      io.move(real(from), real(to), options*)
    def isSameFile(a: Path, b: Path): Boolean = io.isSameFile(real(a), real(b))
    def isHidden(path: Path): Boolean = io.isHidden(real(path))
    def getFileStore(path: Path) = io.getFileStore(real(path))
    def checkAccess(path: Path, modes: AccessMode*): Unit = io.checkAccess(real(path), modes*)
    def getFileAttributeView[V <: FileAttributeView](path: Path, kind: Class[V], options: LinkOption*): V =
      io.getFileAttributeView(real(path), kind, options*)
    def readAttributes[A <: BasicFileAttributes](path: Path, kind: Class[A], options: LinkOption*): A =
      io.readAttributes(real(path), kind, options*)
    def readAttributes(path: Path, names: String, options: LinkOption*) = io.readAttributes(real(path), names, options*)
    def setAttribute(path: Path, name: String, value: AnyRef, options: LinkOption*): Unit =
      io.setAttribute(real(path), name, value, options*)

  private val system: FileSystem = new FileSystem:
    def provider(): FileSystemProvider = PullDisk.this.provider
    def close(): Unit = ()
    def isOpen(): Boolean = disk.isOpen()
    def isReadOnly(): Boolean = disk.isReadOnly()
    def getSeparator(): String = disk.getSeparator()
    def getRootDirectories() = disk.getRootDirectories()
    def getFileStores() = disk.getFileStores()
    def supportedFileAttributeViews() = disk.supportedFileAttributeViews()
    def getPath(first: String, more: String*): Path = wrap(disk.getPath(first, more*))
    def getPathMatcher(syntaxAndPattern: String) = disk.getPathMatcher(syntaxAndPattern)
    def getUserPrincipalLookupService() = disk.getUserPrincipalLookupService()
    def newWatchService() = disk.newWatchService()

  private def wrap(path: Path): Path =
    Proxy.newProxyInstance(classOf[Path].getClassLoader, Array(classOf[Path]), (_, method, arguments) =>
      if method.getName == "getFileSystem" then system
      else
        val args = Option(arguments).getOrElse(Array.empty[AnyRef]).map {
          case arg: Path => real(arg)
          case arg       => arg
        }
        val result =
          try method.invoke(path, args*)
          catch case failure: InvocationTargetException => throw failure.getCause
        result match
          case next: Path => wrap(next)
          case value      => value
    ).asInstanceOf[Path]

  val store: Path = wrap(root)

/** Try to lock the same partial file from a second JVM while the first pull is resuming it. */
object BlobContender:
  def main(args: Array[String]): Unit =
    require(System.in.read() == 1)
    val blob = Path.of(args(0))
    val part = blob.resolveSibling(blob.getFileName.toString + ".part")
    val lock = part.resolveSibling(part.getFileName.toString + ".lock")
    Using.resource(java.nio.channels.FileChannel.open(lock, java.nio.file.StandardOpenOption.WRITE)) { channel =>
      require(Option(channel.tryLock()).isEmpty, "a second writer acquired the file lock")
    }
    println("locked")
    BlobLock.holding(part) {
      require(Files.isRegularFile(blob) && !Files.exists(part), "the first writer did not finish")
    }

/** `scallama pull` against a registry and a store that are made up here. */
class PullSuite extends MadeUpStore:
  private val Ollama = "https://registry.ollama.ai/v2"
  private val Hf     = "https://huggingface.co/v2"

  private def digest(bytes: Array[Byte]): String = s"sha256:${HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes))}"

  private val weights  = gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> Seq.tabulate(3000)(i => s"word$i"))
  private val licence  = "\n   Made-up Licence\n   Version 1\n\nDo as you like.".getBytes(UTF_8)
  private val settings = """{"model_format":"gguf"}""".getBytes(UTF_8)

  private def manifestWith(config: Array[Byte], layers: (String, Array[Byte])*): String =
    def entry(kind: String, bytes: Array[Byte]) = ujson.Obj("mediaType" -> kind, "digest" -> digest(bytes), "size" -> bytes.length)
    ujson.write(ujson.Obj(
      "schemaVersion" -> 2,
      "config"        -> entry("application/vnd.docker.container.image.v1+json", config),
      "layers"        -> layers.map(entry(_, _)),
    ))

  private def manifestOf(layers: (String, Array[Byte])*): String = manifestWith(settings, layers*)

  private val manifest = manifestOf("application/vnd.ollama.image.model" -> weights, Manifest.Licence -> licence)

  /** A registry with the model `repository:tag` of these files. */
  private def registry(base: String, repository: String, tag: String, text: String = manifest, files: Seq[Array[Byte]] = Seq(settings, weights, licence)): MadeUpRegistry =
    val made = MadeUpRegistry()
    made.answer(s"$base/$repository/manifests/$tag", 200, text.getBytes(UTF_8))
    files.foreach(bytes => made.answer(s"$base/$repository/blobs/${digest(bytes)}", 200, bytes))
    made

  private def name(ref: String): PullName = PullName.parse(ref).fold(failure => fail(failure.message), identity)

  private def puller(made: Transport, tries: Int = 3): Puller = Puller(made, pause = () => (), tries = tries)

  private def filesOf(root: Path): Seq[String] =
    Using.resource(Files.walk(root))(_.iterator.asScala.filter(Files.isRegularFile(_)).map(root.relativize(_).toString).filterNot(_.endsWith(".lock")).toList).sorted

  private val weightsUrl = s"$Ollama/library/tiny/blobs/${digest(weights)}"

  test("a name says where the model is fetched from and where the store keeps it"):
    val tiny = name("tiny:1b")
    assertEquals((tiny.origin, tiny.manifestUrl, tiny.place), (Origin.Ollama, s"$Ollama/library/tiny/manifests/1b", "manifests/registry.ollama.ai/library/tiny/1b"))
    assertEquals(name("tiny").manifestUrl, s"$Ollama/library/tiny/manifests/latest")
    assertEquals((name("someone/tiny:q8").manifestUrl, name("someone/tiny:q8").place), (s"$Ollama/someone/tiny/manifests/q8", "manifests/registry.ollama.ai/someone/tiny/q8"))
    val hub = name("hf.co/someone/Tiny-GGUF:Q8_0")
    assertEquals((hub.origin, hub.manifestUrl, hub.place), (Origin.HuggingFace, s"$Hf/someone/Tiny-GGUF/manifests/Q8_0", "manifests/hf.co/someone/Tiny-GGUF/Q8_0"))
    // Without a quantization, Q4_K_M is asked for and the model kept as Ollama keeps it: under latest.
    assertEquals((name("hf.co/someone/Tiny-GGUF").manifestUrl, name("hf.co/someone/Tiny-GGUF").place), (s"$Hf/someone/Tiny-GGUF/manifests/Q4_K_M", "manifests/hf.co/someone/Tiny-GGUF/latest"))
    assertEquals(name("https://huggingface.co/someone/Tiny-GGUF").ref, "huggingface.co/someone/Tiny-GGUF")
    for wrong <- Seq("", "a/b/c/d", "example.org/team/tiny", "../../etc:x", "tiny:../x", "hf.co/tiny", ".hidden", "tiny:", "a//b", "with space") do
      assertEquals(PullName.parse(wrong), Left(PullFailure.NotAName(wrong)), wrong)

  test("a manifest names its files by digests and by nothing else"):
    assertEquals(Manifest.parse(manifest).map(_.layers.map(_.size)), Some(Seq(settings.length.toLong, weights.length.toLong, licence.length.toLong)))
    assertEquals(Manifest.parse(manifest.replace(digest(weights), "sha256:../../../somewhere")), None)
    assertEquals(Manifest.parse("<html>busy</html>"), None)
    assertEquals(Manifest.parse("""{"layers":[]}"""), None)
    assertEquals(Manifest.parse(manifest).map(_.weights.map(_.size)), Some(Seq(weights.length.toLong)))

  store.test("a pull leaves the manifest and every file under its digest, and the name finds the model") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    val Right(pulled) = puller(made).pull(name("tiny:1b"), root): @unchecked
    assertEquals(filesOf(root), (Seq(settings, weights, licence).map(bytes => s"blobs/${digest(bytes).replace(':', '-')}") :+ "manifests/registry.ollama.ai/library/tiny/1b").sorted)
    assertEquals(Files.readString(root.resolve("manifests/registry.ollama.ai/library/tiny/1b")), manifest)
    val Seq(model) = ModelStore.stored(Seq(root))
    assertEquals(model.name, "tiny:1b")
    assert(Files.readAllBytes(model.weights).sameElements(weights))
    assertEquals((pulled.fetched.length, pulled.here, pulled.linked, pulled.licences), (3, Nil, Nil, Seq("Made-up Licence")))
    // The manifest first, with what it is; then the files, with nothing said beside the address.
    assertEquals(made.asked.head, s"$Ollama/library/tiny/manifests/1b" -> Seq("Accept" -> "application/vnd.docker.distribution.manifest.v2+json"))
    assertEquals(made.asked.tail.map(_._2).toSeq, Seq(Nil, Nil, Nil))
    val said = PullCommand.done(pulled)
    assertEquals(said.linesIterator.length, 3)
    assert(said.contains("3 files fetched and held against their digests") && said.contains("Each model has a licence of its own: this one's begins \"Made-up Licence\""), said)
    assert(said.endsWith("Run it with: scallama run tiny:1b") && !said.contains("Do as you like"), said)
  }

  store.test("a transfer that breaks off is taken up where it stopped, in the same pull") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    made.breakAfter(weightsUrl, 1000)
    assert(puller(made).pull(name("tiny:1b"), root).isRight)
    assertEquals(made.requests(weightsUrl), Seq(Nil, Seq("Range" -> "bytes=1000-")))
    assert(Files.readAllBytes(root.resolve("blobs").resolve(digest(weights).replace(':', '-'))).sameElements(weights))
  }

  store.test("a pull that fails leaves what it has under another name, no model, and the next one goes on from there") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    made.breakAfter(weightsUrl, 1000)
    val part = root.resolve("blobs").resolve(digest(weights).replace(':', '-') + ".part")
    assertEquals(puller(made, tries = 1).pull(name("tiny:1b"), root), Left(PullFailure.BrokenOff("registry.ollama.ai")))
    assertEquals(Files.size(part), 1000L)
    assert(!Files.exists(root.resolve("manifests")) && ModelStore.stored(Seq(root)).isEmpty && !filesOf(root).contains(s"blobs/${digest(weights).replace(':', '-')}"))
    val Right(pulled) = puller(made, tries = 1).pull(name("tiny:1b"), root): @unchecked
    assertEquals(made.requests(weightsUrl).last, Seq("Range" -> "bytes=1000-"))
    // The configuration was whole before: it is found, and not asked for again.
    assertEquals((pulled.here.length, pulled.fetched.length), (1, 2))
    assertEquals(made.requests(s"$Ollama/library/tiny/blobs/${digest(settings)}").length, 1)
    assert(!Files.exists(part) && ModelStore.stored(Seq(root)).map(_.name) == Seq("tiny:1b"))
  }

  store.test("what is left of another file is not continued: the whole file is fetched") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    val part = root.resolve("blobs").resolve(digest(weights).replace(':', '-') + ".part")
    Files.createDirectories(part.getParent)
    // Longer than the file, and as long as the file with other bytes in it.
    Files.write(part, new Array[Byte](weights.length + 5))
    assert(puller(made).pull(name("tiny:1b"), root).isRight)
    assertEquals(made.requests(weightsUrl), Seq(Nil))
    Files.delete(root.resolve("blobs").resolve(digest(weights).replace(':', '-')))
    Files.write(part, new Array[Byte](weights.length))
    assertEquals(puller(made).pull(name("tiny:1b"), root), Left(PullFailure.WrongDigest(Digest.parse(digest(weights)).get)))
    assert(!Files.exists(part))
  }

  store.test("a name the registry does not have is one sentence, and nothing is left") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    val Left(failure) = puller(made).pull(name("tiny:2b"), root): @unchecked
    assertEquals(failure.message, "Ollama's registry has no model 'tiny:2b': check the name and its tag at https://ollama.com/library.")
    assertEquals((filesOf(root), made.asked.length), (Nil, 1))
    val hub = MadeUpRegistry()
    hub.answer(s"$Hf/someone/None-GGUF/manifests/Q4_K_M", 401, """{"error":"Invalid username or password."}""".getBytes(UTF_8))
    assertEquals(puller(hub).pull(name("hf.co/someone/None-GGUF"), root).left.map(_.message),
      Left("Hugging Face has no public repository 'someone/None-GGUF': check the name at https://huggingface.co/models (a private or gated one is not fetched)."))
  }

  store.test("a file that is not what its digest says is removed and said, and the model is not there") { root =>
    val other = weights.clone()
    other(other.length - 1) = (other.last ^ 1).toByte
    val made = registry(Ollama, "library/tiny", "1b")
    made.answer(weightsUrl, 200, other)
    val Left(failure) = puller(made).pull(name("tiny:1b"), root): @unchecked
    assertEquals(failure, PullFailure.WrongDigest(Digest.parse(digest(weights)).get))
    assert(failure.message.startsWith(s"A file that was fetched is not what its digest says (${digest(weights)}), and was removed."), failure.message)
    assertEquals(filesOf(root), Seq(s"blobs/${digest(settings).replace(':', '-')}"))
    // An answer that is longer than the file is not written to its end.
    made.answer(weightsUrl, 200, weights ++ new Array[Byte](3 << 20))
    assertEquals(puller(made).pull(name("tiny:1b"), root), Left(failure))
    assertEquals(filesOf(root), Seq(s"blobs/${digest(settings).replace(':', '-')}"))
  }

  store.test("a file that a store has already is not fetched again: found in this one, linked from another") { root =>
    val made   = registry(Ollama, "library/tiny", "1b")
    val system = Files.createDirectories(root.resolve("system"))
    val mine   = Files.createDirectories(root.resolve("mine"))
    assert(puller(made).pull(name("tiny:1b"), system).isRight)
    made.asked.clear()
    // The same files under another name, into a store beside the first.
    made.answer(s"$Ollama/library/tiny/manifests/2b", 200, manifest.getBytes(UTF_8))
    val Right(linked) = puller(made).pull(name("tiny:2b"), mine, Seq(system)): @unchecked
    assertEquals((made.asked.map(_._1).toSeq, linked.fetched, linked.linked.length), (Seq(s"$Ollama/library/tiny/manifests/2b"), Nil, 3))
    assert(Files.readAllBytes(ModelStore.stored(Seq(mine)).head.weights).sameElements(weights))
    assert(PullCommand.done(linked).contains(s"3 files found in ${system.resolve("blobs")}, held against their digests and linked, not fetched again"), PullCommand.done(linked))
    val Right(found) = puller(made).pull(name("tiny:1b"), mine, Seq(system)): @unchecked
    assertEquals((found.here.length, found.fetched, found.linked), (3, Nil, Nil))
    assert(PullCommand.done(found).contains("3 files here already and not fetched again"))
    // A file of another store that is not what its name says is not taken from there.
    val damaged = Files.createDirectories(root.resolve("damaged/blobs")).resolve(digest(weights).replace(':', '-'))
    Files.write(damaged, new Array[Byte](weights.length))
    val Right(fetched) = puller(made).pull(name("tiny:1b"), root.resolve("third"), Seq(damaged.getParent.getParent)): @unchecked
    assertEquals((fetched.fetched.length, fetched.linked), (3, Nil))
  }

  store.test("a pull leaves usable blobs when hard links are unavailable") { root =>
    val source = root.resolve("other")
    val tiny   = name("tiny:1b")
    val made   = registry(Ollama, "library/tiny", "1b")
    assert(puller(made).pull(tiny, source).isRight)
    val working  = Path.of("").toAbsolutePath
    val relative = working.relativize(source)
    // Keep the link's parent too deep for a target relative to the working directory to resolve by chance.
    val target = root.resolve("mine").resolve("nested/".repeat(working.getNameCount))
    val weightDigest  = Digest.parse(digest(weights)).get
    val licenceDigest = Digest.parse(digest(licence)).get
    val disk = PullDisk(target, beforeLink = (_, existing) =>
      // The licence goes away after verification. The weights are still available via symlink.
      if existing.getFileName.toString == licenceDigest.file then Files.delete(existing)
      throw FileSystemException(existing.toString, null, "hard links are unavailable")
    )
    val result = puller(made).pull(tiny, disk.store, Seq(relative))
    assert(result.isRight, result)
    val actual = Seq(weightDigest, licenceDigest).map { expected =>
      val blob = target.resolve("blobs").resolve(expected.file)
      Option.when(Files.isRegularFile(blob))(Digest.of(blob))
    }
    assertEquals(actual, Seq(Some(weightDigest), Some(licenceDigest)))
  }

  store.test("a pull of a model that is here fetches only the layers a newer manifest adds, and writes the manifest last") { root =>
    val assistant = gguf("general.architecture" -> "gemma4-assistant", "tokenizer.ggml.tokens" -> Seq.tabulate(3000)(i => s"word$i"))
    val oldManifest = manifestOf(Manifest.Weights -> weights, Manifest.Licence -> licence)
    val made        = registry(Ollama, "library/gemma4", "12b", oldManifest, Seq(settings, weights, licence))
    assert(puller(made).pull(name("gemma4:12b"), root).isRight)
    // The registry has added the assistant layer to the manifest of the same tag.
    val newManifest = manifestOf(Manifest.Weights -> weights, "application/vnd.ollama.image.draft" -> assistant, Manifest.Licence -> licence)
    made.answer(s"$Ollama/library/gemma4/manifests/12b", 200, newManifest.getBytes(UTF_8))
    made.answer(s"$Ollama/library/gemma4/blobs/${digest(assistant)}", 200, assistant)
    made.asked.clear()
    val Right(pulled) = puller(made).pull(name("gemma4:12b"), root): @unchecked
    // The new manifest first, then only the assistant: the weights, the licence and the configuration are not asked for again.
    assertEquals(made.asked.map(_._1).toSeq, Seq(s"$Ollama/library/gemma4/manifests/12b", s"$Ollama/library/gemma4/blobs/${digest(assistant)}"))
    assertEquals(pulled.fetched.map(_.size), Seq(assistant.length.toLong))
    assertEquals(pulled.here.map(_.size).sorted, Seq(settings.length.toLong, weights.length.toLong, licence.length.toLong).sorted)
    assert(Files.readString(root.resolve("manifests/registry.ollama.ai/library/gemma4/12b")) == newManifest)
    assert(Files.readAllBytes(root.resolve("blobs").resolve(digest(assistant).replace(':', '-'))).sameElements(assistant))
    assert(Files.readAllBytes(ModelStore.stored(Seq(root)).head.weights).sameElements(weights))
  }

  store.test("a repository of Hugging Face is fetched the same way and kept where Ollama keeps it") { root =>
    val made = registry(Hf, "someone/Tiny-GGUF", "Q4_K_M", manifestOf("application/vnd.ollama.image.model" -> weights), Seq(settings, weights))
    made.answer(Hub.card("someone/Tiny-GGUF"), 200, """{"tags":["gguf","license:apache-2.0"],"cardData":{"license":"apache-2.0"}}""".getBytes(UTF_8))
    val Right(pulled) = puller(made).pull(name("hf.co/someone/Tiny-GGUF"), root): @unchecked
    assert(Files.isRegularFile(root.resolve("manifests/hf.co/someone/Tiny-GGUF/latest")))
    assertEquals(ModelStore.stored(Seq(root)).map(_.name), Seq("hf.co/someone/Tiny-GGUF:latest"))
    assertEquals(pulled.licences, Seq("apache-2.0"))
    val said = PullCommand.done(pulled)
    assert(said.contains("Each model has a licence of its own: Hugging Face names this one's as apache-2.0 (https://huggingface.co/someone/Tiny-GGUF)."), said)
    assert(said.endsWith("Run it with: scallama run hf.co/someone/Tiny-GGUF"), said)
    assert(PullCommand.begun(name("hf.co/someone/Tiny-GGUF"), StoreChoice(root, Nil, Nil)).startsWith("Pulling hf.co/someone/Tiny-GGUF from Hugging Face into "))
    assert(PullCommand.begun(name("tiny:1b"), StoreChoice(root, Nil, Nil)).startsWith("Pulling tiny:1b from Ollama's registry into "))
  }

  store.test("a repository without the quantization says which it has") { root =>
    val made = MadeUpRegistry()
    val no   = """{"error":"The specified tag is not available in the repository. Please use another tag or \"latest\""}""".getBytes(UTF_8)
    made.answer(s"$Hf/someone/Tiny-GGUF/manifests/Q4_K_M", 400, no)
    made.answer(s"$Hf/someone/Tiny-GGUF/manifests/Q2_K", 400, no)
    made.answer(Hub.card("someone/Tiny-GGUF"), 200,
      """{"siblings":[{"rfilename":"README.md"},{"rfilename":"Tiny-Q8_0.gguf"},{"rfilename":"tiny-f16.gguf"},{"rfilename":"Tiny-UD-IQ3_XXS.gguf"},{"rfilename":"Tiny.Q8_0.gguf"}]}""".getBytes(UTF_8))
    assertEquals(puller(made).pull(name("hf.co/someone/Tiny-GGUF"), root).left.map(_.message),
      Left("someone/Tiny-GGUF on Hugging Face has no Q4_K_M file, which is taken where none is named. It has F16, IQ3_XXS, Q8_0: name one, as in scallama pull hf.co/someone/Tiny-GGUF:Q8_0."))
    assertEquals(puller(made).pull(name("hf.co/someone/Tiny-GGUF:Q2_K"), root).left.map(_.message),
      Left("someone/Tiny-GGUF on Hugging Face has no file of the quantization 'Q2_K'. It has F16, IQ3_XXS, Q8_0: name one, as in scallama pull hf.co/someone/Tiny-GGUF:Q8_0."))
    made.answer(s"$Hf/someone/Words/manifests/Q4_K_M", 400, "{\"error\":\"Repository is not GGUF\\u001b[2J or is not compatible with llama.cpp\"}".getBytes(UTF_8))
    assertEquals(puller(made).pull(name("hf.co/someone/Words"), root).left.map(_.message),
      Left("Hugging Face does not give someone/Words out as a model, and says: \"Repository is not GGUF[2J or is not compatible with llama.cpp\""))
    assertEquals(filesOf(root), Nil)
  }

  store.test("a quantization in several files is said to be one, and where to get its parts") { root =>
    val made = MadeUpRegistry()
    // The two answers of Hugging Face, shortened: to a tag that is split, and where every tag is.
    for (tag, no) <- Seq("Q8_0" -> "This tag is a sharded GGUF. Ollama does not yet support pulling sharded GGUF via the registry",
        "Q4_K_M" -> "This repository only contains sharded GGUF files. Ollama does not yet support pulling sharded GGUF via the registry") do
      made.answer(s"$Hf/someone/Large-GGUF/manifests/$tag", 400, ujson.write(ujson.Obj("error" -> no)).getBytes(UTF_8))
      assertEquals(puller(made).pull(name(s"hf.co/someone/Large-GGUF:$tag"), root).left.map(_.message),
        Left(s"hf.co/someone/Large-GGUF:$tag is split into several files, which Hugging Face does not give out to a pull. Download all of its parts from https://huggingface.co/someone/Large-GGUF into one folder, then give the first: scallama run FOLDER/…-00001-of-0000N.gguf."))
    assertEquals(filesOf(root), Nil)
  }

  store.test("no network, a registry that does not answer and one that fails are each said, and tried again where that may help") { root =>
    def failing(error: => IOException): Transport = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A = throw error
    val unresolved = java.net.ConnectException()
    unresolved.initCause(java.nio.channels.UnresolvedAddressException())
    assertEquals(puller(failing(unresolved)).pull(name("tiny:1b"), root), Left(PullFailure.NoNetwork("registry.ollama.ai")))
    assertEquals(puller(failing(java.net.http.HttpConnectTimeoutException("slow"))).pull(name("tiny:1b"), root), Left(PullFailure.TimedOut("registry.ollama.ai")))
    val busy = MadeUpRegistry()
    busy.answer(s"$Ollama/library/tiny/manifests/1b", 503, Array.emptyByteArray)
    assertEquals(puller(busy).pull(name("tiny:1b"), root), Left(PullFailure.Registry("registry.ollama.ai", 503)))
    assertEquals(busy.asked.length, 3)
    busy.answer(s"$Ollama/library/tiny/manifests/1b", 200, "<html>busy</html>".getBytes(UTF_8))
    assertEquals(puller(busy).pull(name("tiny:1b"), root), Left(PullFailure.NotAManifest("registry.ollama.ai")))
    for failure <- Seq(PullFailure.NoNetwork("h"), PullFailure.TimedOut("h"), PullFailure.Registry("h", 503), PullFailure.BrokenOff("h"), PullFailure.NotAManifest("h")) do
      assert(failure.message.contains("un the command again") && !failure.message.contains("\n"), failure.message)
    assertEquals(filesOf(root), Nil)
  }

  store.test("a model goes to the first store that can be written, and one that is made if it is not there") { root =>
    val system = Files.createDirectories(root.resolve("system"))
    val home   = root.resolve("home/models")
    Files.setPosixFilePermissions(system, PosixFilePermissions.fromString("r-xr-xr-x"))
    try
      assume(!Files.isWritable(system), "this user writes everywhere")
      assertEquals(StoreChoice.of(Seq(system, home), Seq(home)), Right(StoreChoice(home, Seq(system), Seq(system))))
      assert(Files.isDirectory(home))
      assert(PullCommand.begun(name("tiny:1b"), StoreChoice(home, Seq(system), Seq(system))).endsWith(s"into $home: the store at $system is not this user's to write."))
      // A store named first is the one, and is made; one that is nobody's to make is not.
      val named = root.resolve("named")
      assertEquals(StoreChoice.of(Seq(named, system, home), Seq(named, home)), Right(StoreChoice(named, Nil, Seq(system, home))))
      assertEquals(StoreChoice.of(Seq(system, root.resolve("absent")), Nil).left.map(_.message.take(39)), Left("None of the model stores can be written"))
    finally Files.setPosixFilePermissions(system, PosixFilePermissions.fromString("rwxr-xr-x")): Unit
  }

  store.test("a later store of the user is not made when an earlier one is writable") { root =>
    val first = root.resolve("first")
    val later = root.resolve("later")
    assertEquals(StoreChoice.of(Seq(first, later), Seq(first, later)), Right(StoreChoice(first, Nil, Seq(later))))
    assert(Files.isDirectory(first))
    assert(!Files.exists(later))
  }

  store.test("a store that cannot be made says why, not only that none could be written") { root =>
    val blocker = Files.writeString(root.resolve("blocker"), "not a folder")
    val blocked = blocker.resolve("store")
    val Left(failure) = StoreChoice.of(Seq(blocked), Seq(blocked)): @unchecked
    assert(failure.message.contains(blocked.toString), failure.message)
    assert(failure.message.contains("Not a directory"), failure.message)
    // The filesystem's own sentence begins with the path, which the line already gives.
    assertEquals(failure.message.sliding(blocked.toString.length).count(_ == blocked.toString), 1, failure.message)
  }

  store.test("a store failure keeps the constructor and extractor of main, and prints each failed path once") { root =>
    val first  = root.resolve("first")
    val second = root.resolve("second")
    // One path list, as main constructed and matched it.
    val plain = PullFailure.NoStore(Seq(first, second))
    val tried = plain match
      case PullFailure.NoStore(paths) => paths
    assertEquals(tried, Seq(first, second))
    assert(plain.message.startsWith("None of the model stores can be written"), plain.message)
    assertEquals(plain.message.sliding(first.toString.length).count(_ == first.toString), 1, plain.message)
    // The reasons are carried beside the paths, and each path is still printed once.
    val reasons = PullFailure.NoStore(Seq(first, second), Seq(UnusableStore(first, "it is not writable"), UnusableStore(second, "it is not there")))
    assertEquals(reasons.match { case PullFailure.NoStore(paths) => paths }, Seq(first, second))
    assertEquals(reasons.message.sliding(first.toString.length).count(_ == first.toString), 1, reasons.message)
    assertEquals(reasons.message.sliding(second.toString.length).count(_ == second.toString), 1, reasons.message)
    assert(reasons.message.contains(s"$first (it is not writable)") && reasons.message.contains(s"$second (it is not there)"), reasons.message)
    // A reason that names the path itself, as a filesystem error does, does not print it again.
    val fromFilesystem = PullFailure.NoStore(Seq(second), Seq(UnusableStore(second, s"$second: Not a directory")))
    assert(fromFilesystem.message.contains(s"$second (Not a directory)"), fromFilesystem.message)
    assertEquals(fromFilesystem.message.sliding(second.toString.length).count(_ == second.toString), 1, fromFilesystem.message)
  }

  store.test("an answer that is longer than the file is read one byte beyond it and no more") { root =>
    val made = registry(Ollama, "library/tiny", "1b")
    made.answer(weightsUrl, 200, weights ++ new Array[Byte](3 << 20))
    var advanced = 0L
    val counting = new Progress:
      def begin(total: Long): Unit   = ()
      def kept(bytes: Long): Unit    = ()
      def advance(bytes: Long): Unit = advanced += bytes
      def lost(bytes: Long): Unit    = ()
      def end(): Unit                = ()
    val Left(failure) = Puller(made, counting, () => (), 3).pull(name("tiny:1b"), root): @unchecked
    assert(failure.isInstanceOf[PullFailure.WrongDigest], failure)
    assertEquals(advanced, settings.length.toLong + weights.length + 1L)
  }

  store.test("a manifest without a file of weights, or with two, is refused and nothing is written") { root =>
    val none = registry(Ollama, "library/tiny", "1b", manifestOf(Manifest.Licence -> licence))
    assertEquals(puller(none).pull(name("tiny:1b"), root), Left(PullFailure.WeightLayers(name("tiny:1b"), 0)))
    val more = registry(Ollama, "library/tiny", "1b", manifestOf(Manifest.Weights -> weights, Manifest.Weights -> licence))
    val Left(failure) = puller(more).pull(name("tiny:1b"), root): @unchecked
    assertEquals(failure, PullFailure.WeightLayers(name("tiny:1b"), 2))
    assert(failure.message.contains("lists 2 files of weights where a model has one"), failure.message)
    assertEquals((filesOf(root), more.asked.length), (Nil, 1))
  }

  store.test("a file that the registry lists and does not have is not said to be a wrong name") { root =>
    val made = registry(Ollama, "library/tiny", "1b", files = Seq(settings, licence))
    val Left(failure) = puller(made).pull(name("tiny:1b"), root): @unchecked
    assertEquals(failure, PullFailure.NoFile(name("tiny:1b"), Digest.parse(digest(weights)).get))
    assert(failure.message.contains("lists a file of tiny:1b that it does not give out") && !failure.message.contains("check the name"), failure.message)
  }

  store.test("a file of no bytes is made, and the model is whole") { root =>
    val empty = Array.emptyByteArray
    val made  = registry(Ollama, "library/tiny", "1b", manifestOf(Manifest.Weights -> weights, "application/vnd.ollama.image.params" -> empty), Seq(settings, weights, empty))
    assert(puller(made).pull(name("tiny:1b"), root).isRight)
    assertEquals(Files.size(root.resolve("blobs").resolve(digest(empty).replace(':', '-'))), 0L)
  }

  test("an error that will not change is not said to pass"):
    assert(PullFailure.Registry("example.org", 503).message.contains("Run the command again in a while"))
    val refused = PullFailure.Registry("example.org", 400).message
    assert(refused.contains("Trying again will not change it") && !refused.contains("Run the command again"), refused)

  test("the quantization of a file is read up to the end of what names one"):
    val card = ujson.Obj("siblings" -> ujson.Arr("model-Q4_K_M_final.gguf", "m-IQ3_XXS.gguf", "m-Q8_0-00001-of-00002.gguf", "m-BF16.gguf").value.map(file => ujson.Obj("rfilename" -> file)))
    assertEquals(Hub.quantizations(card), Seq("BF16", "IQ3_XXS", "Q4_K_M", "Q8_0"))
    // An entry without a file name, or with one that is not a string, is passed over, not the whole list.
    assertEquals(Hub.quantizations(ujson.Obj("siblings" -> ujson.Arr(ujson.Obj("size" -> 1), ujson.Obj("rfilename" -> 1), ujson.Obj("rfilename" -> "m-Q8_0.gguf")))), Seq("Q8_0"))

  store.test("a pull says when run would read another copy of the name first") { root =>
    val system = Files.createDirectories(root.resolve("system"))
    val home   = root.resolve("home")
    val tiny   = name("tiny:1b")
    val choice = StoreChoice(home, Seq(system), Seq(system))
    assertEquals(PullCommand.shadowed(tiny, choice), None)
    Files.createDirectories(system.resolve(tiny.place).getParent)
    Files.writeString(system.resolve(tiny.place), manifest)
    val said = PullCommand.shadowed(tiny, choice).getOrElse(fail("nothing said"))
    assert(said.contains(s"reads the copy in $system first") && said.contains(s"OLLAMA_MODELS to the folder $home"), said)
  }

  test("a local tag whose manifest is empty or lacks a layer field is a Left, not a thrown error"):
    val home     = Files.createTempDirectory("scallama-home")
    val previous = sys.props("user.home")
    try
      System.setProperty("user.home", home.toString)
      val manifest = home.resolve(".ollama/models/manifests/registry.ollama.ai/library/damaged/latest")
      Files.createDirectories(manifest.getParent)
      for text <- Seq("", "{}", """{"layers":[{}]}""") do
        Files.writeString(manifest, text)
        scala.util.Try(ModelStore.resolve("damaged:latest")) match
          case scala.util.Success(Left(failure)) => assert(failure.contains(manifest.toString), failure)
          case other                              => fail(s"$text: $other")
    finally
      System.setProperty("user.home", previous)
      Using.resource(Files.walk(home))(_.iterator.asScala.toList).reverse.foreach(Files.delete(_))

  store.test("a declared size beyond what the body has ends at the first byte, not in a loop") { root =>
    val huge = ujson.read(manifestOf(Manifest.Weights -> weights))
    huge("layers").arr.foreach(layer => if layer("mediaType").str == Manifest.Weights then layer("size") = Long.MaxValue.toDouble)
    val made = MadeUpRegistry()
    made.answer(s"$Ollama/library/tiny/manifests/1b", 200, ujson.write(huge).getBytes(UTF_8))
    made.answer(s"$Ollama/library/tiny/blobs/${digest(settings)}", 200, settings)
    // The JDK's body stream answers a read of no bytes at once; this one says it was asked,
    // so that the defect fails the test instead of holding it for ever.
    val zeroLength = AtomicBoolean(false)
    val empty = new InputStream:
      def read(): Int = -1
      override def read(buffer: Array[Byte], from: Int, length: Int): Int =
        if length == 0 then
          zeroLength.set(true)
          throw IOException("a read of no bytes was asked for")
        else -1
    val body = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url == weightsUrl then
          made.asked += url -> headers
          sink(200, empty)
        else made.fetch(url, headers)(sink)
    assertEquals(puller(body, tries = 1).pull(name("tiny:1b"), root), Left(PullFailure.BrokenOff("registry.ollama.ai")))
    assert(!zeroLength.get, "the copy asked for no bytes, which a body answers at once: that is a loop")
  }

  store.test("a template layer beyond the limit is refused before any file is fetched") { root =>
    val oversized = new Array[Byte]((1 << 20) + 1)
    val made = registry(Ollama, "library/oss", "1b", manifestOf(Manifest.Weights -> weights, "application/vnd.ollama.image.template" -> oversized), Seq(settings, weights))
    val templateUrl = s"$Ollama/library/oss/blobs/${digest(oversized)}"
    val Left(failure) = puller(made).pull(name("oss:1b"), root): @unchecked
    assertEquals(failure, PullFailure.TemplateTooLarge(name("oss:1b"), oversized.length.toLong, ModelStore.TemplateBytes))
    assert(failure.message.contains(s"${oversized.length} bytes") && failure.message.contains(s"${ModelStore.TemplateBytes}-byte limit"), failure.message)
    assert(!made.asked.exists(_._1 == templateUrl), "the template blob was asked for")
    assertEquals(filesOf(root), Nil)
  }

  store.test("a template declaration is checked before a repeat of its digest is dropped") { root =>
    val oversized = new Array[Byte](ModelStore.TemplateBytes + 1)
    val text = manifestWith(settings, Manifest.Weights -> oversized, Manifest.Template -> oversized)
    val made = registry(Ollama, "library/oss", "1b", text, Seq(settings, oversized))
    val Left(failure) = puller(made).pull(name("oss:1b"), root): @unchecked
    assertEquals(failure, PullFailure.TemplateTooLarge(name("oss:1b"), oversized.length.toLong, ModelStore.TemplateBytes))
    assertEquals(made.asked.map(_._1).toSeq, Seq(s"$Ollama/library/oss/manifests/1b"))
    assertEquals(filesOf(root), Nil)
  }

  store.test("a store's chat template over the limit is refused before it is read") { root =>
    val previous = sys.props("user.home")
    val oversized = new Array[Byte]((1 << 20) + 1)
    try
      System.setProperty("user.home", root.toString)
      put(root.resolve(".ollama/models"), "registry.ollama.ai/library/oss/1b",
        "model" -> gguf("general.architecture" -> "gpt-oss"), "template" -> oversized)
      MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("gpt-oss")), Nil) { file =>
        val failure = intercept[IllegalArgumentException](ModelStore.chatTemplate("oss:1b", file))
        assert(failure.getMessage.contains("chat template") && failure.getMessage.contains(oversized.length.toString) && failure.getMessage.contains(ModelStore.TemplateBytes.toString), failure.getMessage)
      }
    finally System.setProperty("user.home", previous): Unit
  }

  store.test("a store's chat template is read no further than one byte past the limit") { root =>
    val previous = sys.props("user.home")
    val huge     = new Array[Byte](ModelStore.TemplateBytes * 4)
    try
      System.setProperty("user.home", root.toString)
      put(root.resolve(".ollama/models"), "registry.ollama.ai/library/oss/1b",
        "model" -> gguf("general.architecture" -> "gpt-oss"), "template" -> huge)
      MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("gpt-oss")), Nil) { file =>
        val failure = intercept[IllegalArgumentException](ModelStore.chatTemplate("oss:1b", file))
        assert(failure.getMessage.contains(s"${ModelStore.TemplateBytes + 1} bytes"), failure.getMessage)
        assert(!failure.getMessage.contains(s"${huge.length} bytes"), failure.getMessage)
      }
    finally System.setProperty("user.home", previous): Unit
  }

  store.test("overlapping pulls publish their own manifests") { root =>
    val firstName  = name("tiny:1b")
    val secondName = name("other:1b")
    val secondWeights  = gguf("general.architecture" -> "llama", "tokenizer.ggml.tokens" -> Seq("other"))
    val secondManifest = manifestOf(Manifest.Weights -> secondWeights)
    val firstRegistry  = registry(Ollama, "library/tiny", "1b")
    val secondRegistry = registry(Ollama, "library/other", "1b", secondManifest, Seq(settings, secondWeights))
    val firstPlace  = root.resolve(firstName.place)
    val secondPlace = root.resolve(secondName.place)
    val publishing  = CountDownLatch(1)
    Using.resource(Executors.newSingleThreadExecutor()) { pool =>
      val second = pool.submit(() =>
        assert(publishing.await(30, TimeUnit.SECONDS), "the first pull never reached publication")
        puller(secondRegistry).pull(secondName, root)
      )
      val disk = PullDisk(root, beforeMove = target =>
        if target == firstPlace then
          // The first draft is written. Let the other pull publish before the first renames it.
          publishing.countDown()
          try second.get(15, TimeUnit.SECONDS): Unit
          catch case _: TimeoutException => () // Allow a fix that serializes publication.
      )
      val first = try puller(firstRegistry).pull(firstName, disk.store) finally publishing.countDown()
      val other = second.get(30, TimeUnit.SECONDS)
      assert(first.isRight && other.isRight, (first, other))
      assertEquals(Files.readString(firstPlace), manifest)
      assertEquals(Files.readString(secondPlace), secondManifest)
    }
  }

  store.test("a second JVM can enter a resumed transfer only after the blob is complete") { root =>
    val blob = Files.createDirectories(root.resolve("blobs")).resolve(digest(weights).replace(':', '-'))
    val part = blob.resolveSibling(blob.getFileName.toString + ".part")
    Files.write(part, weights.take(7))
    val made = registry(Ollama, "library/tiny", "1b")
    val second = scallama.Fixtures.testJvm("scallama.pull.BlobContender", blob.toString).start()
    val transfer = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url == weightsUrl then
          assertEquals(headers, Seq("Range" -> "bytes=7-"))
          second.getOutputStream.write(1)
          second.getOutputStream.flush()
          val ready = java.util.concurrent.CompletableFuture.supplyAsync(() =>
            second.inputReader().lines().anyMatch(_ == "locked"))
          assert(ready.get(10, TimeUnit.SECONDS), "the other JVM did not find the file locked")
        made.fetch(url, headers)(sink)
    try
      val result = puller(transfer, tries = 1).pull(name("tiny:1b"), root)
      assert(result.isRight, clues(result))
      assert(second.waitFor(10, TimeUnit.SECONDS))
      assertEquals(second.exitValue(), 0)
      assert(Files.readAllBytes(blob).sameElements(weights))
      assert(!Files.exists(part))
    finally if second.isAlive then second.destroyForcibly().waitFor(): Unit
  }

  store.test("two pulls of one model keep the blob that either completes") { root =>
    val configB = """{"model_format":"gguf","name":"b"}""".getBytes(UTF_8)
    val manifestB = manifestWith(configB, Manifest.Weights -> weights, Manifest.Licence -> licence)
    val manifestUrl = s"$Ollama/library/tiny/manifests/1b"
    val bConfigUrl   = s"$Ollama/library/tiny/blobs/${digest(configB)}"
    val settingsUrl  = s"$Ollama/library/tiny/blobs/${digest(settings)}"
    val first  = registry(Ollama, "library/tiny", "1b")
    val second = MadeUpRegistry()
    second.answer(manifestUrl, 200, manifestB.getBytes(UTF_8))
    second.answer(bConfigUrl, 200, configB)
    second.answer(settingsUrl, 200, settings)
    second.answer(weightsUrl, 200, Array.emptyByteArray)
    second.answer(s"$Ollama/library/tiny/blobs/${digest(licence)}", 200, licence)
    val inBlob    = CountDownLatch(1)
    val firstDone = CountDownLatch(1)
    val gatedFirst = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url != manifestUrl && !inBlob.await(30, TimeUnit.SECONDS) then throw IOException("the second pull never began")
        first.fetch(url, headers)(sink)
    val gatedSecond = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url == bConfigUrl then
          inBlob.countDown()
          if !firstDone.await(30, TimeUnit.SECONDS) then throw IOException("the first pull never finished")
        second.fetch(url, headers)(sink)
    Using.resource(Executors.newFixedThreadPool(2)) { pool =>
      val a = pool.submit(() => try puller(gatedFirst, tries = 1).pull(name("tiny:1b"), root) finally firstDone.countDown())
      val b = pool.submit(() => puller(gatedSecond, tries = 1).pull(name("tiny:1b"), root))
      val firstResult  = a.get(60, TimeUnit.SECONDS)
      val secondResult = b.get(60, TimeUnit.SECONDS)
      assert(firstResult.isRight, firstResult)
      assert(secondResult.isRight, secondResult)
      val blob = root.resolve("blobs").resolve(digest(weights).replace(':', '-'))
      assert(Files.isRegularFile(blob), "the completed weights blob was removed")
      assert(Files.readAllBytes(blob).sameElements(weights))
    }
  }

  store.test("a pull that fails after another completed leaves the completed blob") { root =>
    val configB = """{"model_format":"gguf","name":"b"}""".getBytes(UTF_8)
    val extra   = """{"model_format":"gguf","name":"later"}""".getBytes(UTF_8)
    val manifestB = manifestWith(configB, Manifest.Weights -> weights, Manifest.Licence -> licence, "application/vnd.ollama.image.params" -> extra)
    val manifestUrl = s"$Ollama/library/tiny/manifests/1b"
    val bConfigUrl   = s"$Ollama/library/tiny/blobs/${digest(configB)}"
    val settingsUrl  = s"$Ollama/library/tiny/blobs/${digest(settings)}"
    val first  = registry(Ollama, "library/tiny", "1b")
    val second = MadeUpRegistry()
    second.answer(manifestUrl, 200, manifestB.getBytes(UTF_8))
    second.answer(bConfigUrl, 200, configB)
    second.answer(settingsUrl, 200, settings)
    second.answer(weightsUrl, 200, Array.emptyByteArray)
    second.answer(s"$Ollama/library/tiny/blobs/${digest(licence)}", 200, licence)
    val inBlob    = CountDownLatch(1)
    val firstDone = CountDownLatch(1)
    val gatedFirst = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url != manifestUrl && !inBlob.await(30, TimeUnit.SECONDS) then throw IOException("the second pull never began")
        first.fetch(url, headers)(sink)
    val gatedSecond = new Transport:
      def fetch[A](url: String, headers: Seq[(String, String)])(sink: (Int, InputStream) => A): A =
        if url == bConfigUrl then
          inBlob.countDown()
          if !firstDone.await(30, TimeUnit.SECONDS) then throw IOException("the first pull never finished")
        second.fetch(url, headers)(sink)
    Using.resource(Executors.newFixedThreadPool(2)) { pool =>
      val a = pool.submit(() => try puller(gatedFirst, tries = 1).pull(name("tiny:1b"), root) finally firstDone.countDown())
      val b = pool.submit(() => puller(gatedSecond, tries = 1).pull(name("tiny:1b"), root))
      val firstResult  = a.get(60, TimeUnit.SECONDS)
      val secondResult = b.get(60, TimeUnit.SECONDS)
      assert(firstResult.isRight, firstResult)
      assertEquals(secondResult, Left(PullFailure.NoFile(name("tiny:1b"), Digest.parse(digest(extra)).get)))
      val blob = root.resolve("blobs").resolve(digest(weights).replace(':', '-'))
      assert(Files.isRegularFile(blob), "the completed weights blob was removed")
      assert(Files.readAllBytes(blob).sameElements(weights))
      assertEquals(Files.readString(root.resolve(name("tiny:1b").place)), manifest)
    }
  }

  test("the progress is a line that a terminal rewrites and anything else gets at intervals"):
    def run(terminal: Boolean): String =
      val written = StringBuilder()
      val times   = Iterator.iterate(0L)(_ + 4_000_000_000L)
      val line    = ProgressLine(written.append(_): Unit, terminal, () => times.next())
      line.begin(500_000_000L)
      line.kept(100_000_000L)
      (1 to 4).foreach(_ => line.advance(100_000_000L))
      line.end()
      line.end()
      written.toString
    assertEquals(run(terminal = false), "  300 MB of 500 MB (60%), 16.7 MB/s\n  500 MB of 500 MB (100%), 16.7 MB/s\n")
    val drawn = run(terminal = true)
    assert(drawn.startsWith("\r  100 MB of 500 MB (20%), 0.0 MB/s\r  200 MB of 500 MB (40%), 12.5 MB/s") && drawn.endsWith("\r  500 MB of 500 MB (100%), 16.7 MB/s\n"), drawn)
    // Nothing to fetch, nothing said.
    val silent = StringBuilder()
    val none   = ProgressLine(silent.append(_): Unit, terminal = true)
    none.begin(0L)
    none.end()
    assertEquals(silent.toString, "")
