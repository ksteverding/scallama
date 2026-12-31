package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.collection.immutable.ArraySeq
import scala.util.Using
import scallama.{Args, Device, Engine, EngineOptions, Fixtures, LensCommand, LensPicture, MadeUpGguf, Prompt, UsageError, WorkQueue}
import scallama.LensPicture.{Cell, Token}
import scallama.model.{LensAsk, LensPositions, ModelConfig, Qwen4File, SlidingWindowFixture}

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
    val page    = LensPicture.page(LensPicture(hostile, hostile, answer = false, Map(0 -> tokens.head), Map.empty, Seq(Cell(0, 0, tokens.map(_ -> 0.1), None))))
    assertEquals("(?i)<script|<img|</script|<!--".r.findAllIn(page).toSeq, Seq("<!--", "<script", "</script", "<script", "</script"), "only what the empty page has")
    val reading = drawn(page)
    assertEquals(reading("model").str, hostile)
    assertEquals(reading("tokens").arr.map(_(0).str).toSeq,
      Seq(hostile.replace(' ', '·'), "مرحبا", "中", "😀", "\\xf0\\x9f", "\\x98\\x80", "·a\\n\\t", "\\u202e", "\\u3000", "\\u0000"))
    assertEquals(reading("tokens").arr.map(_(1).str).slice(2, 5).toSeq, Seq("e4 b8 ad", "f0 9f 98 80", "f0 9f"))
  }

  test("a page names the file of a model without its folders") {
    def shown(model: String) = drawn(LensPicture.page(LensPicture(model, "logit lens", answer = false, Map.empty, Map.empty, Seq(Cell(0, 0, Seq(token("a") -> 1.0), None)))))("model").str
    assertEquals(Seq("/srv/models/small.gguf", "models/small.gguf", "/srv/blobs/sha256-12", "qwen3:0.6b", "hf.co/someone/small:Q4_K_M").map(shown),
      Seq("small.gguf", "small.gguf", "sha256-12", "qwen3:0.6b", "hf.co/someone/small:Q4_K_M"))
  }

  test("a large reading is drawn in part, and the page says what is left out") {
    def page(layers: Int, positions: Int) =
      val top   = Seq(token("a") -> 0.75, token("b") -> 0.25)
      val cells = for layer <- 0 until layers; position <- 0 until positions yield Cell(layer, position, top, None)
      drawn(LensPicture.page(LensPicture("m", "logit lens", answer = false, Map.empty, Map.empty, cells)))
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
        def named(picture: LensPicture) = picture.cells.map(c => (c.layer, c.position) -> c.top.map(_._1)).toMap
        assertEquals((prompt.answer, prompt.tokens, named(prompt)), (false, live.tokens, named(live)))
        for (cell, same) <- prompt.cells.sortBy(c => (c.layer, c.position)).zip(live.cells); (one, other) <- cell.top.zip(same.top) do
          assertEqualsDouble(one._2, other._2, 1e-9)

        val (json, generated) = answer(3, "generated")
        val before            = json("usage")("prompt_tokens").num.toInt
        assertEquals(generated.tokens.keySet, Set.range(before, before + json("usage")("completion_tokens").num.toInt))
        assertEquals((generated.answer, generated.followed), (true, generated.tokens))
        assertEquals(drawn(LensPicture.page(generated))("columns").arr.length, generated.tokens.size)
      }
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
            Console.withOut(printed)(LensCommand.run(engine, Args.parseFor("lens", asked ++ List("--json", "--positions", "all", "--top", LensPicture.Listed.toString))))
            Files.write(saved, printed.toByteArray)
            assertEquals(drawn(Files.readString(page))("lens").str, "Jacobian lens made for tiny-fixture")

            val child = Fixtures.testJvm("scallama.Main", "lens", "--from", saved.toString, "--html", later.toString).start()
            try
              val said = String(child.getInputStream.readAllBytes(), UTF_8)
              assert(child.waitFor(20, TimeUnit.SECONDS), "lens --from did not end")
              assertEquals(child.exitValue(), 0, said)
            finally child.destroyForcibly(): Unit
            assertEquals(Files.readString(later), Files.readString(page))
          }
        }
      }
    }
  }
