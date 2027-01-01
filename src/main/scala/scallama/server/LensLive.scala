package scallama.server

import com.sun.net.httpserver.HttpExchange
import scallama.{Args, Engine, EngineOptions, LensCommand, LensEnglish, LensPicture, LensRequests, Messages, OutputHandover, Rejection, ResponsePart, UsageError}
import scallama.model.{LensAsk, LensReading}
import java.net.{InetAddress, InetSocketAddress, SocketException, URI, URLDecoder}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import scala.util.{Try, Using}

/** The page of `scallama lens` with the model behind it. One asks on the page. The model answers, and the page
  * shows the prompt and the reply on their way through the layers. A word that the page's own lists do not
  * have is looked up in the model.
  *
  * It is for this computer only: it listens on the loopback address, and a page of another site can neither
  * ask nor read here. One question is answered after the other.
  */
private[scallama] final class LensLive(port: Int, engine: Engine, opts: Args, ask: LensAsk, gloss: Map[String, String]) extends AutoCloseable:
  import LensLive.*

  private val worker = Executors.newSingleThreadExecutor()
  private val http   =
    try OpenAiServer.listener(InetSocketAddress(InetAddress.getLoopbackAddress, port))
    catch case e: SocketException => throw UsageError(Messages.cannotListen("127.0.0.1", port, e))
  /** What the page shows, and the second page where there is one beside it. */
  private val sides  = IndexedSeq.fill(2)(AtomicReference(Shown("", LensCommand.replyTokens(ask))))
  http.setExecutor(worker)
  http.createContext("/", ex => route(ex))

  def start(): Unit = http.start()
  def url: String = Messages.httpUrl("127.0.0.1", http.getAddress.getPort, "/")
  def close(): Unit =
    http.stop(0)
    worker.shutdown()

  private[server] def route(ex: HttpExchange): Unit = Using.resource(ex) { ex =>
    val query = fields(Option(ex.getRequestURI.getRawQuery).getOrElse(""))
    val side  = query.get("side").flatMap(_.toIntOption).filter(sides.indices.contains).getOrElse(0)
    // Another window can have asked on the same side since. Its reading is another one.
    def current = query.get("reading").contains(sides(side).get.number)
    (ex.getRequestMethod, ex.getRequestURI.getPath) match
      case _ if !fromHere(ex)  => send(ex, 403, Plain, "This page is for the computer that it runs on.")
      case ("GET", "/")        => send(ex, 200, Html, page(side))
      case ("GET", "/beside")  => send(ex, 200, Html, LensPicture.besideAt("/?side=0", "/?side=1"))
      case ("POST", "/")       =>
        question(ex) match
          case None        => send(ex, 400, Plain, BadQuestion)
          case Some(asked) =>
            sides(side).set(answered(asked))
            ex.getResponseHeaders.set("Location", s"/?side=$side")
            ex.sendResponseHeaders(303, -1)
      case ("POST", "/writing") =>
        question(ex) match
          case None        => send(ex, 400, Plain, BadQuestion)
          case Some(asked) => writing(ex, asked, sides(side).set(_))
      case ("POST", "/english") =>
        if current then sides(side).set(inEnglish(sides(side).get))
        ex.getResponseHeaders.set("Location", s"/?side=$side")
        ex.sendResponseHeaders(303, -1)
      case ("GET", "/places")  =>
        query.get("word").filter(_.nonEmpty) match
          case None       => send(ex, 400, Plain, "'word' is missing.")
          case Some(word) =>
            val said = if current then places(sides(side).get, word) else ujson.Obj("problem" -> "Another window has asked since. Load this page again to see that question.")
            send(ex, 200, "application/json", said.render())
      case _ => send(ex, 404, Plain, "There is only the page itself here.")
  }

  /** Answers `asked` and sends the reply as it comes, in lines of JSON: the text, its pieces, and what the model
    * leaned towards on the way to each of them. The last line says that the page has the whole reading. A window that
    * was closed ends the answer, and the page keeps what it had.
    */
  private def writing(ex: HttpExchange, asked: Shown, keep: Shown => Unit): Unit =
    headers(ex, "application/x-ndjson")
    ex.sendResponseHeaders(200, 0)
    def line(said: ujson.Obj): Unit =
      ex.getResponseBody.write((said.render() + "\n").getBytes(UTF_8))
      ex.getResponseBody.flush()
    def visible(token: Int) = LensCommand.visible(engine.tokenizer.bytes(token))
    val ring = OutputHandover(engine.servingLimits.handoverEntries, engine.servingLimits.handoverBytes, () => ())
    try
      keep(ring.reading({
        case ResponsePart.Text(batch, _, readings) =>
          val pieces = for reading <- readings; token <- reading.answer.toSeq.flatten if !engine.tokenizer.isSpecial(token); cell <- reading.cells; leaning <- cell.top.headOption yield
            ujson.Obj("piece" -> visible(token), "leaning" -> visible(leaning.id), "probability" -> Math.exp(leaning.logProb), "right" -> (leaning.id == token))
          line(ujson.Obj("text" -> batch.text, "pieces" -> pieces))
        case _: ResponsePart.Sound => ()
      })(answered(asked)))
      line(ujson.Obj("done" -> true))
    finally ring.close()

  private def answered(asked: Shown): Shown =
    engine.lens(LensCommand.withDefaultEffort(LensCommand.prompt(opts, asked.prompt), engine), LensCommand.replying(ask, asked.tokens).copy(top = ask.top.min(engine.config.vocabSize)))
      .fold(rejection => asked.copy(problem = Some(rejection.message)), reading => asked.copy(number = UUID.randomUUID.toString, reading = Some(reading), picture = Some(drawn(reading).copy(gloss = gloss, asked = Some(asked.prompt)))))

  private def inEnglish(now: Shown): Shown = now.picture.filter(_.own.isEmpty).fold(now) { picture =>
    LensEnglish.added(engine, picture).fold(rejection => now.copy(problem = Some(rejection.message)), english => now.copy(picture = Some(english)))
  }

  private def page(side: Int): String =
    val now     = sides(side).get
    val picture = now.picture.getOrElse(LensPicture(engine.modelName, LensCommand.nameOf(ask), None, Map.empty, Map.empty, Nil))
    LensPicture.page(picture, live = Some(LensPicture.Live(now.prompt, now.tokens, now.problem, side, now.number, now.picture.exists(_.own.isEmpty))))

  private def drawn(reading: LensReading): LensPicture = LensPicture.of(engine.modelName, LensCommand.nameOf(ask), engine.tokenizer, reading)

  /** The place of `word` in every layer and position of the reading, or the pieces that the model cuts it into. */
  private def places(now: Shown, word: String): ujson.Value =
    now.reading.toRight(Rejection.InvalidInput("There is no reading yet.")).flatMap(reading => LensRequests.places(engine, ask, reading, word).map(reading -> _)) match
      case Left(rejection)                                     => ujson.Obj("problem" -> rejection.message)
      case Right((_, finding)) if finding.spec.multiToken      => ujson.Obj("cut" -> finding.spec.encodedTokens)
      case Right((reading, finding))                           =>
        val end = reading.prompt.length + reading.answer.fold(0)(_.length)
        ujson.Obj("found" -> finding.hits.groupBy(_.tokenId).toSeq.sortBy(_._1).map { (token, hits) =>
          ujson.Obj("token" -> LensCommand.visible(engine.tokenizer.bytes(token)), "places" ->
            hits.flatMap(hit => LensPicture.places(hit.position, reading.prompt.length, end).map(at => ujson.Arr(hit.layer, at, hit.rank))))
        })

private[scallama] object LensLive:
  /** The server of the API has its own port, so both can run. */
  val DefaultPort = EngineOptions.DefaultPort + 1

  /** What the page shows: the question, the most tokens of its reply, and the reading with its picture or why there is
    * none. No two readings have the same `number`, also of two runs of the program.
    */
  private final case class Shown(prompt: String, tokens: Int, number: String = "", reading: Option[LensReading] = None, picture: Option[LensPicture] = None, problem: Option[String] = None)

  private inline val Plain = "text/plain; charset=utf-8"
  private inline val Html  = "text/html; charset=utf-8"
  /** The longest question, chosen so that a long document still fits. */
  private inline val MostBytes = 1 << 20
  private val BadQuestion = s"A question has a 'prompt' of at most $MostBytes bytes and a whole number of 'tokens'."
  private val Here = Set("127.0.0.1", "localhost")

  /** A name that another site made to mean this computer is not one of its own names. And a form or a script of
    * another site names that site as its origin. What costs the model's time needs more: a form has to name this page,
    * and a browser that says where a request comes from has to say that it comes from here.
    */
  private def fromHere(ex: HttpExchange): Boolean =
    def header(name: String) = Option(ex.getRequestHeaders.getFirst(name))
    def host(url: String) = Try(Option(URI(url).getHost)).toOption.flatten
    val post   = ex.getRequestMethod == "POST"
    val costly = post || ex.getRequestURI.getPath == "/places"
    val origin = header("Origin")
    header("Host").exists { name =>
      host("http://" + name).exists(Here) && origin.forall(_ == "http://" + name) && (origin.isDefined || !post) &&
        (!costly || header("Sec-Fetch-Site").forall(_ == "same-origin"))
    }

  private def fields(form: String): Map[String, String] =
    form.split('&').iterator.map(_.split("=", 2)).collect { case Array(name, value) => name -> URLDecoder.decode(value, UTF_8) }.toMap

  private def question(ex: HttpExchange): Option[Shown] =
    val bytes = ex.getRequestBody.readNBytes(MostBytes + 1)
    for
      form   <- Option.when(bytes.length <= MostBytes)(fields(String(bytes, UTF_8)))
      prompt <- form.get("prompt").filter(_.nonEmpty)
      tokens <- form.get("tokens").flatMap(_.toIntOption).filter(_ >= 0)
    yield Shown(prompt, tokens)

  private def headers(ex: HttpExchange, kind: String): Unit =
    ex.getResponseHeaders.set("Content-Type", kind)
    ex.getResponseHeaders.set("Cache-Control", "no-store")
    // No page of another site has this one in a frame.
    ex.getResponseHeaders.set("Content-Security-Policy", "frame-ancestors 'self'")

  private def send(ex: HttpExchange, status: Int, kind: String, text: String): Unit =
    val bytes = text.getBytes(UTF_8)
    headers(ex, kind)
    ex.sendResponseHeaders(status, bytes.length)
    ex.getResponseBody.write(bytes)
