package scallama.pull

import PullFailure.*
import scallama.model.ModelStore
import java.io.{IOException, InputStream, OutputStream}
import java.net.URI
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{FileSystemException, Files, Path}
import java.nio.file.StandardCopyOption.{ATOMIC_MOVE, REPLACE_EXISTING}
import java.nio.file.StandardOpenOption.{APPEND, CREATE, TRUNCATE_EXISTING, WRITE}
import scala.annotation.tailrec
import scala.util.{Try, Using}

/** A model that is whole in a store.
  *
  * @param fetched  the files that were fetched
  * @param here     those the store had already
  * @param linked   those another store has, each with where: the store links to them
  * @param licences what the model's licence is called, as far as it says
  */
final case class Pulled(name: PullName, store: Path, manifest: Manifest, fetched: Seq[Layer], here: Seq[Layer], linked: Seq[(Layer, Path)], licences: Seq[String]):
  /** The files with the text of its licence. */
  def licenceFiles: Seq[Path] = manifest.licences.map(layer => store.resolve("blobs").resolve(layer.digest.file))

/** Fetches a model as a registry gives it out: the manifest, then every file it names as a
  * blob called by its digest, then the manifest into the store, last, so that a name leads
  * only to a model that is whole. It is what `ollama pull` does and leaves what it leaves.
  *
  * A file arrives under another name (`….part`), is read again from the disk and held
  * against its digest, and only then gets its name: what has a blob's name is whole,
  * whenever the process ends. What a broken transfer left is asked to be continued.
  *
  * @param pause what is done between two tries
  * @param tries how often a request is made while the network or the registry fails
  */
final class Puller(transport: Transport, progress: Progress = Progress.Silent, pause: () => Unit = () => Thread.sleep(2000), tries: Int = 5):
  def pull(name: PullName, store: Path, others: Seq[Path] = Nil): Either[PullFailure, Pulled] =
    val blobs = store.resolve("blobs")
    for
      manifest <- manifest(name)
      _        <- templateFits(name, manifest)
      _        <- written(blobs)(Files.createDirectories(blobs))
      (here, absent)   = manifest.layers.partition(layer => Files.isRegularFile(blobs.resolve(layer.digest.file)))
      (linked, wanted) = absent.partitionMap(layer => link(layer, blobs, others).map(layer -> _).toLeft(layer))
      fetched <- fetched(name, wanted, blobs)
      _ <- written(store.resolve(name.place))(place(store, name, manifest))
    yield Pulled(name, store, manifest, fetched.fetched, here ++ fetched.found, linked, licences(name, manifest, blobs))

  /** What Hugging Face's own interface says of a repository; nothing where it does not answer. */
  def card(name: PullName): Option[ujson.Value] =
    text(Hub.card(name.repository)).toOption.collect { case (200, body) => Try(ujson.read(body)).toOption }.flatten

  private def manifest(name: PullName): Either[PullFailure, Manifest] =
    text(name.manifestUrl, Seq("Accept" -> "application/vnd.docker.distribution.manifest.v2+json")).flatMap {
      case (200, body) =>
        Manifest.parse(body).toRight(NotAManifest(name.origin.host)).flatMap(found => Either.cond(found.weights.length == 1, found, WeightLayers(name, found.weights.length)))
      // Hugging Face answers 400 for a tag it has no file for or a split one, and for a repository without GGUF files.
      case (400, body) if name.origin == Origin.HuggingFace =>
        val said = Try(ujson.read(body)("error").str).toOption.fold("")(Hub.plain)
        Left(
          if said.contains("sharded") then InParts(name)
          else if said.contains("tag") then NoQuantization(name, card(name).fold(Nil)(Hub.quantizations)) else Refused(name, said))
      case (status, _) => Left(refusal(name, status))
    }

  /** What a status that is not an answer means. Hugging Face says 401 of a repository that
    * is not there as of one that is private.
    */
  private def refusal(name: PullName, status: Int): PullFailure = status match
    case 404                                            => NotThere(name)
    case 401 | 403 if name.origin == Origin.HuggingFace => NotThere(name)
    case _                                              => Registry(name.origin.host, status)

  /** A template layer is text the engine reads whole, so `pull` refuses one over the limit
    * before fetching any file of the model.
    */
  private def templateFits(name: PullName, manifest: Manifest): Either[PullFailure, Unit] =
    manifest.declarations
      .collectFirst { case layer if layer.kind == Manifest.Template && layer.size > ModelStore.TemplateBytes => TemplateTooLarge(name, layer.size, ModelStore.TemplateBytes) }
      .toLeft(())

  /** What a pull fetched, and what another pull had completed under the lock. */
  private final case class Fetched(fetched: Seq[Layer], found: Seq[Layer])

  /** Makes a file that another store has a file of this one: a second name for it, or where
    * the two are not on one disk or the file is another user's, a link that leads to it.
    * The other store's file is held against its digest first. None where there is none.
    */
  private def link(layer: Layer, blobs: Path, others: Seq[Path]): Option[Path] =
    val file = blobs.resolve(layer.digest.file)
    val part = blobs.resolve(layer.digest.file + ".part")
    others.iterator
      .map(_.resolve("blobs").resolve(layer.digest.file))
      .find(elsewhere => Try(Files.isRegularFile(elsewhere) && Files.size(elsewhere) == layer.size && Digest.of(elsewhere) == layer.digest).getOrElse(false))
      .filter { elsewhere =>
        Try(BlobLock.holding(part) {
          // A pull that finished while this one looked in another store has made the file:
          // keep it, and let `blob` count it as found.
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

  private def fetched(name: PullName, wanted: Seq[Layer], blobs: Path): Either[PullFailure, Fetched] =
    progress.begin(wanted.map(_.size).sum)
    try
      wanted.foldLeft[Either[PullFailure, Fetched]](Right(Fetched(Nil, Nil))) { (done, layer) =>
        done.flatMap(sofar =>
          blob(name, layer, blobs).map {
            case Some(fetched) => Fetched(sofar.fetched :+ fetched, sofar.found)
            case None          => Fetched(sofar.fetched, sofar.found :+ layer)
          })
      }
    finally progress.end()

  /** One file: what is there of it continued, checked, and named. None where another pull
    * has completed it while this one waited for the lock.
    */
  private def blob(name: PullName, layer: Layer, blobs: Path): Either[PullFailure, Option[Layer]] =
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
          _ <- again(tries)(() => transfer(name, layer, part))
          fetched <- written(part)(Digest.of(part) == layer.digest).flatMap { whole =>
            if whole then written(file)(Files.move(part, file, ATOMIC_MOVE)).map(_ => Some(layer))
            else written(part)(Files.delete(part)).flatMap(_ => Left(WrongDigest(layer.digest)))
          }
        yield fetched
    }).flatMap(identity)

  private def size(part: Path): Long = if Files.isRegularFile(part) then Files.size(part) else 0L

  /** One request for what is missing of a file. It has done its part when the file has its size. */
  private def transfer(name: PullName, layer: Layer, part: Path): Either[PullFailure, Unit] =
    val host = name.origin.host
    val have = size(part)
    // A file of no bytes is never asked for: its part is made here, empty.
    if have == layer.size then written(part)(if !Files.exists(part) then Files.createFile(part): Unit).map(_ => ())
    else
      asked(host) {
        transport.fetch(name.blobUrl(layer.digest), if have > 0 then Seq("Range" -> s"bytes=$have-") else Nil) {
          case (206, body) if have > 0 => copy(body, part, layer.size - have, APPEND)
          // The whole file, asked for or not: what was there is written over.
          case (200, body) =>
            progress.lost(have)
            copy(body, part, layer.size, TRUNCATE_EXISTING)
          // The registry has no such stretch: what is here is not a beginning of its file.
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

  /** Writes what arrives to the file, and no more than one byte beyond what is expected:
    * an answer that is longer than the file is not the file, and the one byte says so.
    * No read asks for no bytes: a body answers such a read at once, which would be a loop.
    */
  private def copy(body: InputStream, part: Path, expected: Long, how: java.nio.file.OpenOption): Either[PullFailure, Unit] =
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

  /** What the licence is called: by Hugging Face where the model is from there and it says
    * so, else by the first line of each text of a licence the model comes with.
    */
  private def licences(name: PullName, manifest: Manifest, blobs: Path): Seq[String] =
    Option.when(name.origin == Origin.HuggingFace)(card(name).flatMap(Hub.licence)).flatten.fold(
      manifest.licences.flatMap(layer => Try(Using.resource(Files.newInputStream(blobs.resolve(layer.digest.file)))(in => String(in.readNBytes(4096), UTF_8))).toOption)
        .flatMap(_.linesIterator.map(Hub.plain).find(_.nonEmpty)),
    )(Seq(_))

  /** A short answer as text, with its status; what is longer than a manifest is cut. */
  private def text(url: String, headers: Seq[(String, String)] = Nil): Either[PullFailure, (Int, String)] =
    val host = URI.create(url).getHost
    again(tries) { () =>
      asked(host)(Right(transport.fetch(url, headers)((status, body) => status -> String(body.readNBytes(1 << 22), UTF_8)))).flatMap {
        case (status, _) if Registry(host, status).passing => Left(Registry(host, status))
        case answer                                        => Right(answer)
      }
    }

  /** A step, made again after a pause while its failure is one that may pass. */
  @tailrec private def again[A](left: Int)(step: () => Either[PullFailure, A]): Either[PullFailure, A] =
    step() match
      case Left(failure) if failure.passing && left > 1 =>
        pause()
        again(left - 1)(step)
      case result => result

  /** A request, with what the network does to it as a failure that can be said. */
  private def asked[A](host: String)(request: => Either[PullFailure, A]): Either[PullFailure, A] =
    try request
    catch
      case _: java.net.http.HttpTimeoutException | _: java.net.SocketTimeoutException => Left(TimedOut(host))
      case e: IOException if Puller.unreached(e)                                      => Left(NoNetwork(host))
      case _: IOException                                                             => Left(BrokenOff(host))

  /** A change to the store, with what the disk does to it as a failure that can be said. */
  private def written[A](path: Path)(change: => A): Either[PullFailure, A] =
    try Right(change)
    catch
      case e: FileSystemException => Left(NotWritten(path, Option(e.getReason).getOrElse("it may not be written")))
      case e: IOException         => Left(NotWritten(path, Option(e.getMessage).getOrElse("the disk failed")))

object Puller:
  /** Whether a failure says that the host was never reached: no route, no name, nobody listening. */
  private def unreached(error: Throwable): Boolean =
    Iterator.iterate(Option(error))(_.flatMap(e => Option(e.getCause))).takeWhile(_.isDefined).flatten.take(8).exists {
      case _: java.net.ConnectException | _: java.net.UnknownHostException | _: java.net.NoRouteToHostException | _: java.nio.channels.UnresolvedAddressException => true
      case _                                                                                                                                                       => false
    }
