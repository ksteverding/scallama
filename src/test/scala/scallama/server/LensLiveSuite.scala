package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.net.{URI, URLEncoder}
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Using
import scallama.{Args, Device, Engine, EngineOptions, LensCommand, LensPicture, Prompt}
import scallama.model.{LensAsk, LensPositions, Qwen4File}

class LensLiveSuite extends munit.FunSuite:
  private val opts = Args.parse(List("--raw"))
  private val ask  = LensAsk(positions = LensPositions.Conversation(LensPicture.MostPositions, 3), top = 5)

  private def live[A](run: (Engine, LensLive) => A): A = Qwen4File { file =>
    Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 256, parallel = 1))) { engine =>
      Using.resource(LensLive(0, engine, opts, ask, Map.empty))(run(engine, _))
    }
  }

  private def drawn(page: String): ujson.Value =
    val element = """<script id="reading" type="application/json">"""
    val from    = page.indexOf(element) + element.length
    ujson.read(page.substring(from, page.indexOf("</script>", from)))

  test("a question asked on the page comes back with its reply, and a word is looked up in every layer") {
    live { (engine, page) =>
      page.start()
      val client = HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).build()
      def get(path: String) = client.send(HttpRequest.newBuilder(URI(page.url + path)).build(), HttpResponse.BodyHandlers.ofString())
      def post(form: String, path: String = "") = client.send(HttpRequest.newBuilder(URI(page.url + path)).header("Origin", page.url.stripSuffix("/"))
        .POST(HttpRequest.BodyPublishers.ofString(form)).build(), HttpResponse.BodyHandlers.ofString())

      val empty = drawn(get("").body)
      assertEquals((empty("columns").arr.length, empty("live")("prompt").str, empty("live")("tokens").num.toInt), (0, "", 3))

      val answered = drawn(post("prompt=rainy&tokens=2").body)
      val reading  = engine.lens(Prompt.Raw("rainy"), LensCommand.replying(ask, 2)).fold(e => fail(e.message), identity)
      val direct   = drawn(LensPicture.page(LensPicture.of(engine.modelName, "logit lens", engine.tokenizer, reading)))
      assertEquals(answered("live")("prompt").str, "rainy")
      assertEquals(answered("cells"), direct("cells"))
      assertEquals(drawn(get("").body), answered, "the page can be loaded again")

      // The second page has its own question, and the first keeps its.
      val second = post("prompt=bcde&tokens=1", "?side=1")
      def readingOf(page: String) = drawn(page)("live")("reading").str
      assertEquals(drawn(second.body)("live"), ujson.Obj("prompt" -> "bcde", "tokens" -> 1, "side" -> 1, "reading" -> readingOf(second.body), "english" -> true, "problem" -> ujson.Null))
      assertEquals(drawn(get("").body), answered)
      assertEquals("""<iframe [^>]*src="([^"]*)"""".r.findAllMatchIn(get("beside").body).map(_.group(1)).toSeq, Seq("/?side=0", "/?side=1"))

      // The model's English is asked for once. It changes nothing of the reading.
      val english = drawn(post("", s"english?side=1&reading=${readingOf(second.body)}").body)
      assertEquals((english("english"), english("live")("english").bool, english("live")("problem")), (ujson.Arr("model"): ujson.Value, false, ujson.Null: ujson.Value))
      assertEquals(english("cells"), drawn(second.body)("cells"))

      def lookedUp(word: String) = ujson.read(get(s"places?reading=${answered("live")("reading").str}&word=" + URLEncoder.encode(word, UTF_8)).body)
      // The likeliest token of each cell stands at place 1 when it is looked up.
      val (layer, position) = (reading.cells.head.layer, reading.cells.head.position)
      val word  = engine.tokenizer.decode(Seq(reading.cells.head.top.head.id))
      val found = lookedUp(word)("found").arr.flatMap(_("places").arr).map(_.arr.map(_.num.toInt).toSeq)
      assertEquals(found.find(_.take(2) == Seq(layer, position)).map(_(2)), Some(1))
      assertEquals(found.length, answered("cells").arr.length * answered("columns").arr.length, "a place for every cell of the page, in the likeliest spelling there")

      // Another window asks on the same side. The first window's places would be those of another text.
      post("prompt=edcb&tokens=1"): Unit
      assert(lookedUp(word)("problem").str.contains("Another window"))

      val tooLong = drawn(post("tokens=2&prompt=" + "rainy" * 200).body)
      assert(tooLong("live")("problem").str.nonEmpty && tooLong("columns").arr.isEmpty)
      assertEquals(Seq("prompt=&tokens=2", "prompt=a&tokens=x", "tokens=2").map(post(_).statusCode), Seq(400, 400, 400))
      assertEquals(get("v1/models").statusCode, 404)
    }
  }

  test("the reply comes piece by piece with what the model leaned towards, and then the page has the whole reading") {
    live { (engine, page) =>
      def asked(path: String, form: String, out: ByteArrayOutputStream = ByteArrayOutputStream()): (Int, String) =
        val exchange = new HttpIngressSuite.Exchange(path, ByteArrayInputStream(form.getBytes(UTF_8)), out):
          override def getRequestMethod: String = if form.isEmpty then "GET" else "POST"
        for (name, value) <- Seq("Host" -> "127.0.0.1:8081", "Origin" -> "http://127.0.0.1:8081") do exchange.requestHeaders.set(name, value)
        page.route(exchange)
        (exchange.status, out.toString(UTF_8))
      def shown(side: Int) = drawn(asked(s"/?side=$side", "")._2)

      asked("/?side=1", "prompt=rainy&tokens=3"): Unit
      val whole = shown(1)
      val (status, said) = asked("/writing?side=0", "prompt=rainy&tokens=3")
      val lines = said.linesIterator.map(ujson.read(_)).toVector
      assertEquals((status, lines.last), (200, ujson.Obj("done" -> true): ujson.Value))
      assertEquals(shown(0)("cells"), whole("cells"), "the same page as without the pieces")

      // The pieces are those of the reply, each with the first word of the layer five sixths of the way up.
      val reading = engine.lens(Prompt.Raw("rainy"), LensCommand.replying(ask, 3)).fold(e => fail(e.message), identity)
      val layers  = reading.cells.map(_.layer).distinct.sorted
      val layer   = layers(layers.length * 5 / 6)
      val visible = (token: Int) => LensCommand.visible(engine.tokenizer.bytes(token))
      val answer  = reading.answer.getOrElse(Nil)
      val pieces  = lines.init.flatMap(_("pieces").arr)
      assertEquals(lines.init.map(_("text").str).mkString, engine.tokenizer.decode(answer.filterNot(engine.tokenizer.isSpecial)))
      assertEquals(pieces.map(_("piece").str), answer.filterNot(engine.tokenizer.isSpecial).map(visible).toVector)
      val leaning = reading.cells.filter(cell => cell.layer == layer && cell.position >= reading.prompt.length - 1).sortBy(_.position)
        .zip(answer).collect { case (cell, token) if !engine.tokenizer.isSpecial(token) => visible(cell.top.head.id) }
      assertEquals(pieces.map(_("leaning").str), leaning.toVector)

      // A window that is closed while the reply comes ends it. The page keeps what it had and takes the next question.
      val closed = new ByteArrayOutputStream:
        override def flush(): Unit = throw IOException("the window was closed")
      intercept[IOException](asked("/writing?side=0", "prompt=edcb&tokens=3", closed))
      assertEquals(shown(0)("live")("prompt").str, "rainy")
      assertEquals(asked("/writing?side=0", "prompt=edcb&tokens=1")._1, 200)
      assertEquals(shown(0)("live")("prompt").str, "edcb")
      assertEquals(asked("/writing?side=0", "prompt=&tokens=1")._1, 400)
    }
  }

  test("a page of another site can neither ask nor read here") {
    live { (_, page) =>
      def status(headers: (String, String)*): Int = at("/", "POST", headers*)
      def at(path: String, method: String, headers: (String, String)*): Int =
        val exchange = new HttpIngressSuite.Exchange(path, ByteArrayInputStream("prompt=rainy&tokens=1".getBytes(UTF_8)), ByteArrayOutputStream()):
          override def getRequestMethod: String = method
        headers.foreach((name, value) => exchange.requestHeaders.set(name, value))
        page.route(exchange)
        exchange.status
      assertEquals(status("Host" -> "127.0.0.1:8081", "Origin" -> "http://127.0.0.1:8081"), 303)
      // A form that does not say where it comes from, and a picture of another site that leads to a look-up.
      assertEquals(status("Host" -> "127.0.0.1:8081"), 403)
      assertEquals(at("/places?word=a", "GET", "Host" -> "127.0.0.1:8081", "Sec-Fetch-Site" -> "cross-site"), 403)
      assertEquals(at("/places?word=a", "GET", "Host" -> "127.0.0.1:8081", "Sec-Fetch-Site" -> "same-origin"), 200)
      assertEquals(at("/", "GET", "Host" -> "127.0.0.1:8081", "Sec-Fetch-Site" -> "cross-site"), 200, "a link to the page is fine")
      assertEquals(status("Host" -> "localhost:9000", "Origin" -> "http://localhost:9000"), 303)
      // A name of the other site that leads to this computer, a form of the other site, and no name at all.
      assertEquals(status("Host" -> "other.example:8081"), 403)
      assertEquals(status("Host" -> "127.0.0.1:8081", "Origin" -> "https://other.example"), 403)
      assertEquals(status("Host" -> "127.0.0.1:8081", "Origin" -> "null"), 403)
      assertEquals(status(), 403)
    }
  }

  test("a page in a file asks nothing of anybody") {
    val page = LensPicture.page(LensPicture("m", "logit lens", None, Map.empty, Map.empty, Nil))
    assert(page.contains("default-src 'none'; style-src") && !page.contains("connect-src"))
    assert(!drawn(page).obj.contains("live"))
  }
