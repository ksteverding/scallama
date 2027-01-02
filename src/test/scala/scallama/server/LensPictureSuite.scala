package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.collection.immutable.ArraySeq
import scala.util.Using
import scallama.{Args, Device, Engine, EngineOptions, Fixtures, LensCommand, LensPicture, MadeUpGguf, Prompt, UsageError, WorkQueue}
import scallama.LensPicture.{Cell, Token, Watch, WatchHit, WatchWord}
import scallama.model.{JacobianLens, Lens, LensAsk, LensCell, LensPositions, LensReading, LensWatchSuite, ModelConfig, Qwen4File, SlidingWindowFixture}
import scallama.tokenizer.Tokenizer

class LensPictureSuite extends munit.FunSuite:
  private def token(bytes: Array[Byte]): Token = Token(ArraySeq.unsafeWrapArray(bytes))
  private def token(text: String): Token       = token(text.getBytes(UTF_8))

  /** The reading in a page, as the page's script gets it. */
  private def drawn(page: String): ujson.Value =
    val element = """<script id="reading" type="application/json">"""
    val from    = page.indexOf(element) + element.length
    ujson.read(page.substring(from, page.indexOf("</script>", from)))

  private def without(names: Set[String])(json: ujson.Value): ujson.Value = json match
    case ujson.Obj(fields) => ujson.Obj.from(fields.iterator.collect { case (name, value) if !names(name) => name -> without(names)(value) }.toSeq)
    case ujson.Arr(items)  => ujson.Arr.from(items.map(without(names)))
    case other             => other

  private def inFolder[A](run: Path => A): A =
    val folder = Files.createTempDirectory("scallama-lens-picture")
    try run(folder)
    finally
      Using.resource(Files.list(folder))(_.forEach(Files.delete(_)))
      Files.delete(folder)

  test("the texts of a reading are data in the page, whatever they contain") {
    val hostile = "</script><script>alert('1')</script><!-- <img src=x onerror=\"alert(1)\"> &amp;"
    val emoji   = "😀".getBytes(UTF_8)
    val tokens  = Seq(token(hostile), token("مرحبا"), token("中"), token(emoji), token(emoji.take(2)), token(emoji.drop(2)),
      token(" a\n\t"), token("\u202e"), token("\u3000"), token(Array[Byte](0)))
    val page    = LensPicture.page(LensPicture(hostile, hostile, None, Map(0 -> tokens.head), Map.empty, Seq(Cell(0, 0, tokens.map(_ -> 0.1), None))))
    assertEquals("(?i)<script|<img|</script|<!--".r.findAllIn(page).toSeq, Seq("<!--", "<script", "</script", "<script", "</script"), "only what the empty page has")
    val reading = drawn(page)
    assertEquals(reading("model").str, hostile)
    assertEquals(reading("tokens").arr.map(_(0).str).toSeq,
      Seq(hostile.replace(' ', '·'), "مرحبا", "中", "😀", "\\xf0\\x9f", "\\x98\\x80", "·a\\n\\t", "\\u202e", "\\u3000", "\\u0000"))
    assertEquals(reading("tokens").arr.map(_(1).str).slice(2, 5).toSeq, Seq("e4 b8 ad", "f0 9f 98 80", "f0 9f"))
  }

  test("a prompt column follows the leading prediction of its highest layer and an answer follows the chosen piece") {
    val france = token(" France")
    val is = token(" is")
    val cells = Seq(Cell(5, 0, Seq(is -> 0.56), None), Cell(2, 0, Seq(france -> 0.1), None))
    for replyFrom <- Seq(None, Some(0)) do
      val data = drawn(LensPicture.page(LensPicture("m", "logit lens", replyFrom, Map(0 -> france), Map.empty, cells)))
      val followed = data("columns")(0)("followed").num.toInt
      assertEquals(data("tokens")(followed)(0).str, if replyFrom.isDefined then "·France" else "·is")
      assertEquals(data.obj.get("replyAt").map(_.num.toInt), replyFrom)
  }

  test("the table names the prediction and the page says what stands under a word") {
    Qwen4File { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 128))) { engine =>
        val reading = engine.lens(Prompt.Raw("rainy"), LensAsk()).toOption.get
        val table = LensCommand.table(engine.tokenizer, reading)
        assert(table.contains("No answer has been written.") && table.contains("space") && table.contains("final prediction"), table)
        val page = LensPicture.page(LensPicture.of("m", "logit lens", engine.tokenizer, reading))
        assert(page.contains("what the model leans towards at the chosen layer") && page.contains("is not proof of an opinion"))
      }
    }
  }

  test("a watch total names every variant, and small differences survive to break ties in the browser") {
    val hits = Seq(WatchHit(0, 0, 1, 0.50001, token(" Paris")), WatchHit(0, 1, 1, 0.50002, token("Paris")))
    val word = WatchWord("Paris", leading = false, inPrompt = false, inReply = false, multiToken = false,
      Seq(" Paris"), None, Some(token("Paris")), Some(1), Some(1), Some(0), hits)
    val watch = Watch(10, false, "", Seq(word))
    val cells = hits.map(h => Cell(h.layer, 0, Seq(h.token -> h.probability), None))
    val page = LensPicture.page(LensPicture("m", "logit lens", Some(0), Map(0 -> token("x")), Map.empty, cells, Some(watch)))
    val data = drawn(page)
    def texts(indexes: ujson.Value) = indexes.arr.map(index => data("tokens")(index.num.toInt)(0).str).toSeq
    assertEquals(texts(data("watch")("words")(0)("hitTokens")), Seq("·Paris", "Paris"))
    // A watched token that no list has is in the page too, and two parts of characters that look alike stay apart.
    val parts  = Seq(0xa0, 0xaf).map(last => token(Array(0xf0, last).map(_.toByte)))
    val split  = word.copy(bestToken = Some(parts(0)), hits = parts.zipWithIndex.map((part, layer) => WatchHit(0, layer, 7, 0.01, part)))
    val halves = drawn(LensPicture.page(LensPicture("m", "logit lens", Some(0), Map(0 -> token("x")), Map.empty, cells, Some(Watch(10, false, "", Seq(split))))))
    assertEquals(halves("watch")("words")(0)("hitTokens").arr.map(index => halves("tokens")(index.num.toInt)(1).str).toSeq, Seq("f0 a0", "f0 af"))
    assert(data("cells")(0)(0)("top")(0)(1).num < data("cells")(1)(0)("top")(0)(1).num)
    assert(!page.contains("Ranks count the whole vocabulary."))
  }

  test("a page names the file of a model without its folders") {
    def shown(model: String) = drawn(LensPicture.page(LensPicture(model, "logit lens", None, Map.empty, Map.empty, Seq(Cell(0, 0, Seq(token("a") -> 1.0), None)))))("model").str
    assertEquals(Seq("/srv/models/small.gguf", "models/small.gguf", "/srv/blobs/sha256-12", "qwen3:0.6b", "hf.co/someone/small:Q4_K_M").map(shown),
      Seq("small.gguf", "small.gguf", "sha256-12", "qwen3:0.6b", "hf.co/someone/small:Q4_K_M"))
  }

  test("a large reading is drawn in part, and the page says what is left out") {
    def page(layers: Int, positions: Int) =
      val top   = Seq(token("a") -> 0.75, token("b") -> 0.25)
      val cells = for layer <- 0 until layers; position <- 0 until positions yield Cell(layer, position, top, None)
      drawn(LensPicture.page(LensPicture("m", "logit lens", None, Map.empty, Map.empty, cells)))
    def shape(reading: ujson.Value) = reading("cells").arr.map(_.arr.length).toSeq
    val whole = page(LensPicture.MostLayers, LensPicture.MostPositions)
    assertEquals(shape(whole), Seq.fill(LensPicture.MostLayers)(LensPicture.MostPositions))
    assertEquals(whole("leftOut").str, "")
    val part = page(LensPicture.MostLayers + 8, LensPicture.MostPositions + 30)
    assertEquals(shape(part), shape(whole))
    assertEquals(part("leftOut").str, "8 of 48 layers, positions 0 to 29")
    val layers = part("layers").arr.map(_.num.toInt).toSeq
    assertEquals(layers, layers.distinct.sorted)
    assertEquals((layers.head, layers.last), (0, 47))
    assertEquals(part("columns").arr.map(_("position").num.toInt).toSeq, Seq.range(30, 230))

    // A long text begins later in the page, and its heading says so.
    val length = LensPicture.MostPositions + 30
    val text   = LensPicture.page(LensPicture("m", "logit lens", Some(length - 4), (0 until length).map(_ -> token("a")).toMap, Map.empty,
      (29 until length).map(Cell(0, _, Seq(token("a") -> 1.0), None))))
    assert(text.contains("<h2>Prompt <small>The first 30 tokens of the text are not shown.</small></h2>") && text.contains("<h2>Reply</h2>"))
    assertEquals((drawn(text)("leftOut").str, drawn(text)("replyAt").num.toInt), ("", LensPicture.MostPositions - 4))
  }

  test("the question and the reply stand as sentences, and the template's tokens around the question are marked") {
    val pieces  = Seq("<user>", "who", " is", " it", "?", "<end>", "<bot>", "it", " is", " me", "<end>")
    val tokens  = pieces.map(piece => token(piece).copy(special = piece.startsWith("<"))).zipWithIndex.map((token, at) => at -> token).toMap
    val picture = LensPicture("m", "logit lens", Some(7), tokens, Map.empty, pieces.indices.map(Cell(0, _, Seq(token("a") -> 1.0), None)),
      gloss = Map("who is it?" -> "a question"), asked = Some(" who is it?\n"), own = Some(Map("who is it?" -> "not asked for", "he" -> "a man")))
    def around(page: String) = """class="text-token around" data-position="(\d+)"""".r.findAllMatchIn(page).map(_.group(1).toInt).toSeq
    val page = LensPicture.page(picture)
    assertEquals(drawn(page)("sentences"), ujson.Arr(ujson.Arr("You wrote", "who is it?", "a question", "list"), ujson.Arr("The model wrote", "it is me")))
    assertEquals(around(page), Seq(0, 5, 6))
    // A stop string can end the delivered reply before the last piece does. What was delivered stands at the top.
    assertEquals(drawn(LensPicture.page(picture.copy(reply = Some("it is"))))("sentences")(1), ujson.Arr("The model wrote", "it is"))
    // "is" stands in "this" too. What begins and ends with a token is the question.
    val short = Seq("is", " th", "is").zipWithIndex.map((piece, at) => at -> token(piece)).toMap
    assertEquals(around(LensPicture.page(picture.copy(replyFrom = None, tokens = short, asked = Some("is")))), Seq(0, 1))
    // Without the question's text, or where the page begins behind it, nothing is taken for the template's.
    for asked <- Seq(None, Some("another question")) do assertEquals(around(LensPicture.page(picture.copy(asked = asked))), Nil)
  }

  test("a reading, what the command printed of it and the server's answer make the same picture") {
    Qwen4File { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1))) { engine =>
        val reading = engine.lens(Prompt.Raw("rainy"), LensAsk(positions = LensPositions.All, top = LensPicture.Listed)).fold(e => fail(e.message), identity)
        val live    = LensPicture.of("m", "logit lens", engine.tokenizer, reading)
        val last    = live.cells.filter(_.position == reading.prompt.length - 1)
        assertEquals(last.last.rank, Some(1))
        assert(last.forall(_.rank.exists(_ >= 1)))

        val printed  = LensCommand.json("m", engine.tokenizer, reading)
        val unranked = live.copy(cells = live.cells.map(_.copy(rank = None)))
        assertEquals(LensPicture.saved(printed), Some(live))
        assertEquals(LensPicture.saved(without(Set("lens", "bytes", "output_rank"))(printed)), Some(unranked), "as 0.4.0 printed it")

        val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
        def answer(tokens: Int, positions: String): (ujson.Value, LensPicture) =
          val body = ujson.Obj("model" -> "m", "prompt" -> "rainy", "max_tokens" -> tokens, "temperature" -> 0,
            "lens" -> ujson.Obj("positions" -> positions, "top" -> LensPicture.Listed))
          val out      = ByteArrayOutputStream()
          val exchange = new HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body.render().getBytes(UTF_8)), out)
          routes.route(exchange)
          val json = ujson.read(out.toByteArray)
          assertEquals(exchange.status, 200, json.render())
          json -> LensPicture.saved(json).getOrElse(fail(json.render()))
        val (_, prompt) = answer(1, "all")
        // The server does not say which tokens are special.
        def plain(token: LensPicture.Token) = token.copy(special = false)
        def named(picture: LensPicture) = picture.cells.map(c => (c.layer, c.position) -> c.top.map(t => plain(t._1))).toMap
        assertEquals((prompt.replyFrom, prompt.tokens, named(prompt)), (None, live.tokens.view.mapValues(plain).toMap, named(live)))
        for (cell, same) <- prompt.cells.sortBy(c => (c.layer, c.position)).zip(live.cells); (one, other) <- cell.top.zip(same.top) do
          assertEqualsDouble(one._2, other._2, 1e-9)

        val (json, generated) = answer(3, "generated")
        val before            = json("usage")("prompt_tokens").num.toInt
        assertEquals(generated.tokens.keySet, Set.range(before, before + json("usage")("completion_tokens").num.toInt))
        assertEquals(generated.replyFrom, Some(before))
        val highest = generated.cells.map(_.layer).max
        assert(generated.cells.forall(_.rank.exists(_ >= 1)))
        assert(generated.cells.filter(_.layer == highest).forall(_.rank.contains(1)), "the likeliest token was picked each time")
        assertEquals(drawn(LensPicture.page(generated))("columns").arr.length, generated.tokens.size)
        inFolder { folder =>
          val (page, gloss) = (folder.resolve("live.html"), folder.resolve("gloss.json"))
          val word = reading.prompt.map(id => engine.tokenizer.decode(Seq(id)).trim).find(_.nonEmpty).getOrElse("rainy")
          Files.writeString(gloss, ujson.Obj(word -> "the word").render())
          LensCommand.run(engine, Args.parseFor("lens", List("--model", file.path.toString, "--prompt", "rainy", "--raw",
            "--html", page.toString, "--gloss", gloss.toString)))
          assert(Files.readString(page).contains("the word"))
          LensCommand.run(engine, Args.parseFor("lens", List("--model", file.path.toString, "--prompt", "rainy", "--raw",
            "--html", page.toString, "--beside", "bcde")))
          val frames = """(?s)srcdoc="([^"]*)"""".r.findAllMatchIn(Files.readString(page)).toSeq
            .map(_.group(1).replace("&quot;", "\"").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"))
          assertEquals(frames.map(drawn(_)("sentences")(0)(1).str), Seq("rainy", "bcde"))
        }
      }
    }
  }

  test("the page reads the prompt and the reply that the model writes as one text") {
    Qwen4File { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1))) { engine =>
        val prompt  = Prompt.Raw("rainy")
        val reading = engine.lens(prompt, LensAsk(positions = LensPositions.Conversation(LensPicture.MostPositions, 4), top = 20)).fold(e => fail(e.message), identity)
        val plain   = engine.lens(prompt, LensAsk(positions = LensPositions.All, top = 20)).fold(e => fail(e.message), identity)
        val reply   = reading.answer.getOrElse(fail("no reply"))
        val asked   = plain.prompt.length
        assertEquals((reading.prompt, reply.length), (plain.prompt, 4))
        assertEquals(reading.cells.map(_.position).distinct.sorted, 0 until asked + reply.length - 1)

        // The same states as without a reply, and the last layer puts each token of the reply first.
        for (one, other) <- reading.cells.filter(_.position < asked).sortBy(c => (c.layer, c.position)).zip(plain.cells.sortBy(c => (c.layer, c.position))) do
          assertEquals(one.top.map(_.id), other.top.map(_.id))
        val highest = reading.cells.map(_.layer).max
        val chosen  = reading.cells.filter(c => c.layer == highest && c.position >= asked - 1).sortBy(_.position)
        assertEquals(chosen.map(c => c.top.head.id -> c.outputRank), reply.map(_ -> Some(1)))
        assert(reading.cells.filter(_.position < asked - 1).forall(_.outputRank.isEmpty))

        // The state that chose the first token stands under the last of the prompt and under that token.
        val picture = LensPicture.of("m", "logit lens", engine.tokenizer, reading)
        assertEquals((picture.replyFrom, picture.tokens.size), (Some(asked), asked + reply.length))
        def column(position: Int) = picture.cells.filter(_.position == position).map(c => (c.layer, c.top, c.rank))
        assertEquals(column(asked), column(asked - 1))
        assertEquals(LensPicture.saved(LensCommand.json("m", engine.tokenizer, reading)), Some(picture))
        val data = drawn(LensPicture.page(picture))
        assertEquals((data("replyAt").num.toInt, data("selected")(1).num.toInt), (asked, asked))
        val cell = data("cells")(0)(0)
        assertEquals((cell("top").arr.length, cell("more").arr.length), (LensPicture.Listed, 20 - LensPicture.Listed))
      }
    }
  }

  test("a model that ends at once has an empty reply, and the page says so") {
    val page = LensPicture.page(LensPicture("m", "logit lens", Some(1), Map(0 -> token("Hi")), Map.empty, Seq(Cell(0, 0, Seq(token("x") -> 1.0), None))))
    assert(page.contains("""id="reply-words"></div>"""))
    assert(!drawn(page).obj.contains("replyAt"))
  }

  test("the text of a reading stands in the page without a script, each token with its column") {
    val picture = LensPicture("m", "logit lens", None, Map(0 -> token("Hi"), 1 -> token(" there")), Map.empty,
      Seq(Cell(0, 0, Seq(token("Hi") -> 0.6, token("Hello") -> 0.4), None), Cell(2, 0, Seq(token("Hi") -> 0.5), None),
        Cell(0, 1, Seq(token(" there") -> 0.7), None), Cell(2, 1, Seq(token(" there") -> 0.7), None)))
    val page = LensPicture.page(picture)
    val data = drawn(page)
    val columns = data("columns").arr.map(_("token").num.toInt)
    assert(page.substring(0, page.indexOf("<script")).contains(
      s"""data-position="0" data-token="${columns(0)}" data-column="0">Hi</button>""" +
        s"""<button type="button" class="text-token" data-position="1" data-token="${columns(1)}" data-column="1"> there</button>"""))
  }

  test("a split character is readable without a script and every piece keeps its position and bytes") {
    val bytes = "a龘b".getBytes(UTF_8)
    val pieces = Seq(bytes.take(2), bytes.slice(2, 3), bytes.drop(3)).map(token)
    val cells = pieces.indices.map(i => Cell(0, i, Seq(token("x") -> 1.0), None))
    val page = LensPicture.page(LensPicture("m", "logit lens", None, pieces.indices.zip(pieces).toMap, Map.empty, cells))
    val text = page.split("id=\"prompt-words\"").last.split("</div>").head
    assertEquals(text.dropWhile(_ != '>').drop(1).replaceAll("<[^>]+>", ""), "a龘b")
    val data = drawn(page)
    for i <- pieces.indices do
      assert(text.contains(s"""data-position="$i""""))
      val index = data("columns")(i)("token").num.toInt
      assertEquals(data("tokens")(index)(1).str, pieces(i).bytes.map(b => f"$b%02x").mkString(" "))
  }

  test("a gloss is found for a token with leading or trailing blanks") {
    val picture = LensPicture("m", "logit lens", None, Map(0 -> token(" 抗议"), 1 -> token(" protest ")), Map.empty,
      Seq(Cell(0, 0, Seq(token(" 抗议") -> 0.8), None), Cell(0, 1, Seq(token(" protest ") -> 0.8), None)))
    val data = drawn(LensPicture.page(picture.copy(gloss = Map("抗议" -> "protest", "protest" -> "objection", "absent" -> "none"))))
    val meanings = data("gloss").obj.map((index, meaning) => data("tokens")(index.toInt)(0).str -> meaning.str).toMap
    assertEquals(meanings.values.toSet, Set("protest", "objection"))
    assertEquals(data("columns").arr.map(column => data("gloss")(column("token").num.toInt.toString).str).toSeq, Seq("protest", "objection"))
  }

  test("a gloss with a closing script tag does not break the page") {
    val hostile = "</script><script>alert('g')</script><!--"
    val picture = LensPicture("m", "logit lens", Some(0), Map(0 -> token(hostile)), Map.empty,
      Seq(Cell(0, 0, Seq(token(hostile) -> 0.5), None)))
    val page = LensPicture.page(picture.copy(gloss = Map(hostile -> hostile)))
    assertEquals("(?i)<script|<img|</script|<!--".r.findAllIn(page).toSeq, Seq("<!--", "<script", "</script", "<script", "</script"))
    assertEquals(drawn(page)("gloss").obj.values.map(_.str).toSeq, Seq(hostile))
  }

  test("a gloss file reaches the page through --from and --html") {
    import MadeUpGguf.Meta
    val meta = Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(Seq("<eos>", "Ã", "©", "a", "b")), "tokenizer.ggml.token_type" -> Meta.Ints(Seq(3, 1, 1, 1, 1)))
    val tok     = MadeUpGguf.withFile(meta, Nil)(Tokenizer.fromGguf)
    val top     = Lens.top(Array(0f, 0f, 0f, 2f, 1f), 2)
    val reading = LensReading(Seq(3), Seq(LensCell(0, 0, top)), top)
    val json    = LensCommand.json("m", tok, reading)
    inFolder { folder =>
      val (saved, page, gloss) = (folder.resolve("reading.json"), folder.resolve("page.html"), folder.resolve("gloss.json"))
      Files.writeString(saved, json.render())
      Files.writeString(gloss, """{"a": "the letter a"}""")
      LensCommand.redraw(ujson.read(Files.readString(saved)),
        Args.parseFor("lens", List("--from", saved.toString, "--html", page.toString, "--gloss", gloss.toString)))
      assertEquals(drawn(Files.readString(page))("gloss").obj.values.map(_.str).toSeq, Seq("the letter a"))
    }
  }

  test("JSON that has no reading in it is refused by name") {
    for json <- Seq("[]", "3", "{}", """{"choices":[]}""", """{"choices":[{"text":"a"}]}""", """{"choices":[{"lens":{"generated":true,"content":[]}}]}""") do
      val refused = intercept[UsageError](LensCommand.redraw(ujson.read(json), Args.parseFor("lens", List("--from", "some.json", "--html", "never-written.html"))))
      assert(refused.message.startsWith("--from: some.json has no reading of a lens in it."), refused.message)
    assert(!Files.exists(Path.of("never-written.html")))
  }

  test("a page of a Jacobian lens names it, drawn at once or later from the saved JSON without a model") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, vocabulary = 26, trained = 64) { file =>
      val config   = ModelConfig.fromGguf(file)
      val identity = for row <- 0 until config.dim; column <- 0 until config.dim yield if row == column then 1f else 0f
      val matrices = (0 until config.layers - 1).map(l => MadeUpGguf.Tensor(s"jlens.blk.$l.weight", Seq(config.dim, config.dim), f32 = identity))
      val meta     = Seq(
        "general.architecture"   -> MadeUpGguf.Meta.Str("jlens"),
        "jlens.target_layer"     -> MadeUpGguf.Meta.Num(config.layers - 1),
        "jlens.embedding_length" -> MadeUpGguf.Meta.Num(config.dim),
        "jlens.source_model"     -> MadeUpGguf.Meta.Str("tiny-fixture"),
      )
      MadeUpGguf.withFile(meta, matrices) { lens =>
        Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1))) { engine =>
          inFolder { folder =>
            val (page, saved, later) = (folder.resolve("page.html"), folder.resolve("reading.json"), folder.resolve("later.html"))
            val asked = List("--model", file.path.toString, "--prompt", "abcde", "--raw", "--lens", lens.path.toString)
            LensCommand.run(engine, Args.parseFor("lens", asked ++ List("--html", page.toString)))
            val printed = ByteArrayOutputStream()
            Console.withOut(printed)(LensCommand.run(engine, Args.parseFor("lens", asked ++ List("--json", "--max-tokens", LensCommand.ReplyTokens.toString, "--top", config.vocabSize.min(LensPicture.Searched).toString))))
            Files.write(saved, printed.toByteArray)
            assertEquals(drawn(Files.readString(page))("lens").str, "Jacobian lens made for tiny-fixture")

            val child = Fixtures.testJvm("scallama.Main", "lens", "--from", saved.toString, "--html", later.toString).start()
            try
              val said = String(child.getInputStream.readAllBytes(), UTF_8)
              assertWaited(child.waitFor(20, TimeUnit.SECONDS), "lens --from did not end")
              assertEquals(child.exitValue(), 0, said)
            finally child.destroyForcibly(): Unit
            assertEquals(Files.readString(later), Files.readString(page))
          }
        }
      }
    }
  }

  test("step 2 HTML page marks watched words over CLI and server answers, round-trips --from, and neutralizes hostile watch strings") {
    // 1. Hostile XSS strings inside watched words stay pure data in the HTML page.
    val hostile = "</script><script>alert('watch')</script><img src=x onerror=alert(1)>"
    val badWatch = Watch(10, calibrated = false, "note", Seq(
      WatchWord(hostile, leading = false, inPrompt = false, inReply = false, multiToken = true,
        tokens = Seq(hostile, "x"), note = Some(hostile), bestToken = Some(token(hostile)), bestRank = Some(1), bestLayer = Some(0), bestPosition = Some(0),
        hits = Seq(WatchHit(0, 0, 1, 0.5, token(hostile)))),
    ))
    val hostilePage = LensPicture.page(LensPicture("m", "logit lens", Some(0), Map(0 -> token("a")), Map.empty,
      Seq(Cell(0, 0, Seq(token("a") -> 0.5), None)), Some(badWatch)))
    assertEquals("(?i)<script|<img|</script|<!--".r.findAllIn(hostilePage).toSeq, Seq("<!--", "<script", "</script", "<script", "</script"))
    val hostileReading = drawn(hostilePage)
    assertEquals(hostileReading("watch")("words")(0)("word").str, hostile)

    // 2. Without watch words, the page JSON omits "watch" completely.
    val plainPage = LensPicture.page(LensPicture("m", "logit lens", None, Map(0 -> token("a")), Map.empty,
      Seq(Cell(0, 0, Seq(token("a") -> 1.0), None))))
    assert(!drawn(plainPage).obj.contains("watch"))

    // 3. End-to-end: CLI --watch --json -> --from --html AND server generated answer with watch -> --from --html.
    LensWatchSuite.withWordModel { (modelPath, lensPath, _) =>
      Using.resources(
        Engine.load(modelPath.toString, EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1)),
        JacobianLens.open(lensPath).fold(fail(_), identity),
      ) { (engine, lens) =>
        inFolder { folder =>
          val (cliPage, cliSaved, cliLater) = (folder.resolve("cli.html"), folder.resolve("cli.json"), folder.resolve("cli-later.html"))
          val cliArgs = List("--model", modelPath.toString, "--prompt", " alpha", "--raw", "--lens", lensPath.toString,
            "--watch", "protest,censorship,quiet")
          LensCommand.run(engine, Args.parseFor("lens", cliArgs ++ List("--html", cliPage.toString)))
          val out = ByteArrayOutputStream()
          Console.withOut(out)(LensCommand.run(engine, Args.parseFor("lens", cliArgs ++ List("--json", "--max-tokens", LensCommand.ReplyTokens.toString, "--top", LensPicture.Searched.toString))))
          Files.write(cliSaved, out.toByteArray)
          val fromCli = LensPicture.saved(ujson.read(Files.readString(cliSaved))).getOrElse(fail("missing saved reading"))
          val cliWatch = fromCli.watch.getOrElse(fail("missing watch in saved CLI JSON"))
          assertEquals(cliWatch.words.map(_.word), Seq("protest", "censorship", "quiet"))
          assertEquals(cliWatch.words.head.hits.find(_.rank == 1).map(_.token), Some(token(" protest")))
          assertEquals(cliWatch.words(1).multiToken, true)
          Files.writeString(cliLater, LensPicture.page(fromCli))
          assertEquals(Files.readString(cliLater), Files.readString(cliPage))

          // Server response with generated positions and Jacobian lens -> LensPicture.saved -> LensPicture.page.
          val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits), Some(lens))
          val req = ujson.Obj("model" -> "test", "prompt" -> " alpha", "max_tokens" -> 3, "temperature" -> 0,
            "lens" -> ujson.Obj("layers" -> "all", "positions" -> "generated", "top" -> 4, "watch" -> ujson.Arr("protest", "censorship", "quiet")))
          val respOut = ByteArrayOutputStream()
          val ex = new HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(req.render().getBytes(UTF_8)), respOut)
          routes.route(ex)
          assertEquals(ex.status, 200)
          val respJson = ujson.read(respOut.toByteArray)
          val serverPic = LensPicture.saved(respJson).getOrElse(fail(respJson.render()))
          assert(serverPic.replyFrom.isDefined)
          assertEquals(serverPic.lens, "Jacobian lens made for tiny/watch")
          val serverWatch = serverPic.watch.getOrElse(fail("missing watch in saved server JSON"))
          assertEquals(serverWatch.words.find(_.word == "protest").get.inReply, false)
          val serverHtml = LensPicture.page(serverPic)
          val serverData = drawn(serverHtml)
          assertEquals(serverData("replyAt").num.toInt, 0)
          assertEquals(serverData("watch")("calibrated").bool, false)
          val protestHits = serverData("watch")("words").arr.find(_("word").str == "protest").get("hits").arr
          assert(protestHits.nonEmpty)
          // Each hit's column index must point into the drawn answer columns.
          val colCount = serverData("columns").arr.length
          for hit <- protestHits do
            val colIdx = hit(0).num.toInt
            assert(colIdx >= 0 && colIdx < colCount, hit.render())
        }
      }
    }
  }
