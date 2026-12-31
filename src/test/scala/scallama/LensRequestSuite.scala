package scallama

import java.nio.file.{Files, StandardCopyOption}
import scallama.model.{Input, LensAsk, LensLayers, LensPositions, Qwen4File, Reading, SlidingWindowFixture, SourceId}
import scallama.sampling.{JsonGrammar, SamplingParams}
import scallama.tokenizer.{Message, Role}
import scala.util.Using

class LensRequestSuite extends munit.FunSuite:
  test("the lens reads a recurrent prompt from the start and leaves its slot usable") {
    Lfm2MoeFixture().withFile { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = Lfm2MoeFixture.Context, parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        val top = Lfm2MoeFixture.Vocabulary
        def scores(text: String) = engine.nextTokenLogProbs(Prompt.Raw(text), top).fold(e => fail(e.message), identity)
        val expected = scores("rainy")
        val prefix = scores("rain")
        val reading = engine.lens(Prompt.Raw("rainy"), LensAsk(top = top)).fold(e => fail(e.message), identity)
        assertEquals(reading.cells.map(_.layer), (0 until Lfm2MoeFixture.Layers).toSeq)
        assertEquals(reading.cells.last.top, reading.output)
        assertEquals(reading.output.map(t => t.id -> t.probability), expected.map((id, logP) => id -> Math.exp(logP)))
        assertEquals(scores("rain"), prefix)
      }
    }
  }

  test("the lens refuses a prompt that has a row which is not a token") {
    Qwen4File { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        val row = Input.row(SourceId(0, Reading.Together), 0)
        val result = LensRequests.plan(engine, Array(row), LensAsk())
        assert(result.left.exists {
          case Rejection.InvalidInput(message) => message.contains("text only")
          case _                               => false
        }, result)
      }
    }
  }

  test("the lens reads two intermediate Qwen4 layers at one position and keeps the full prompt's prediction") {
    Qwen4File { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        def read(ask: LensAsk) = engine.lens(Prompt.Raw("rainy"), ask).fold(e => fail(e.message), identity)
        val selected = read(LensAsk(Some(LensLayers(1, 2)), LensPositions.Selected(Seq(2))))
        val all = read(LensAsk(positions = LensPositions.All))
        val expected = all.cells.filter(c => c.position == 2 && (1 to 2).contains(c.layer))
        assertEquals(selected.cells.map(_.layer), Seq(1, 2))
        assertEquals(selected, all.copy(cells = expected))
        assertEquals(selected.output, all.cells.last.top)
      }
    }
  }

  test("the lens reads two intermediate NemoChonk layers at one position and keeps its slot usable") {
    val tokens = Using.resource(scala.io.Source.fromResource("nemochonk/reference.txt"))(_.getLines().next().split(" ").tail.map(_.toInt))
    val text = tokens.tail.map(id => (id + 30).toChar).mkString
    val copy = Files.createTempFile("nemochonk-lens", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)
      Using.resource(Engine.load(copy.toString, options)) { engine =>
        val top = 5
        def scores(input: String) = engine.nextTokenLogProbs(Prompt.Raw(input), top).fold(e => fail(e.message), identity)
        def read(ask: LensAsk) = engine.lens(Prompt.Raw(text), ask).fold(e => fail(e.message), identity)
        val expectedScores = scores(text)
        val selected = read(LensAsk(Some(LensLayers(1, 2)), LensPositions.Selected(Seq(2)), top = top))
        val all = read(LensAsk(positions = LensPositions.All, top = top))
        val expected = all.cells.filter(c => c.position == 2 && (1 to 2).contains(c.layer))
        assertEquals(selected.cells.map(_.layer), Seq(1, 2))
        assertEquals(selected, all.copy(cells = expected))
        assertEquals(selected.output, all.cells.last.top)
        assertEquals(selected.output.map(t => t.id -> t.probability), expectedScores.map((id, logP) => id -> Math.exp(logP)))
        assertEquals(scores(text), expectedScores)
      }
    finally Files.deleteIfExists(copy): Unit
  }

  private def nemoChonk[A](context: Int)(run: Engine => A): A =
    val copy = Files.createTempFile("nemochonk-lens", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(Engine.load(copy.toString, EngineOptions(device = Device.Cpu, contextSize = context, parallel = 1)))(run)
    finally Files.deleteIfExists(copy): Unit

  private def complete(engine: Engine, request: CompletionRequest): CompletionResult =
    engine.complete(request)().fold(e => fail(e.message), identity)

  test("the lens of a JSON answer reads the prompt that the template made for this answer") {
    nemoChonk(context = 512) { engine =>
      val chat    = Prompt.Chat(Seq(Message(Role.User, Message.plain("HI"))))
      val grammar = JsonGrammar.compile(ujson.Obj("type" -> "string", "enum" -> ujson.Arr("A"))).fold(e => fail(e.toString), identity)
      val result  = complete(engine, CompletionRequest(chat, SamplingParams.Greedy, maxTokens = 8, grammar = Some(grammar), lens = Some(LensAsk())))
      val plain   = engine.lens(chat, LensAsk()).fold(e => fail(e.message), identity)
      assertEquals(result.lens.map(_.prompt.length), Some(result.promptTokens))
      assertNotEquals(result.lens.map(_.prompt), Some(plain.prompt), "this template states the schema in the prompt")
    }
  }

  private def sliding[A](context: Int)(run: Engine => A): A =
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = 26, trained = context) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = context, parallel = 1)))(run)
    }

  test("what a lens leaves in its slot is found only by requests with the same cache salt") {
    sliding(context = 128) { engine =>
      val request = CompletionRequest(Prompt.Raw("abcdefgh".repeat(8)), SamplingParams.Greedy, maxTokens = 1)
      def cached(salt: String, before: String): Int =
        complete(engine, request.copy(cacheSalt = before, lens = Some(LensAsk()))): Unit
        complete(engine, request.copy(cacheSalt = salt)).cachedTokens
      assertEquals(cached("b", before = "a"), 0)
      assertEquals(cached("", before = "a"), 0)
      assert(cached("a", before = "a") > 0)
    }
  }

  test("of a long answer the lens reads the first tokens, as many as its projections have room for") {
    sliding(context = 4352) { engine =>
      val last = engine.config.layers - 1
      def read(prompt: Int, answer: Int): Int =
        val ask     = LensAsk(Some(LensLayers(last, last)), LensPositions.Generated)
        val request = CompletionRequest(Prompt.Raw("a".repeat(prompt)), SamplingParams.Greedy, maxTokens = answer, pastEnd = true, logProbs = Some(0), lens = Some(ask))
        val result  = complete(engine, request)
        assertEquals((result.promptTokens, result.completionTokens), (prompt, answer))
        val chosen  = result.logProbs.map(_.token)
        val reading = result.lens.getOrElse(fail("no reading"))
        val shown   = reading.answer.getOrElse(fail("a reading of the prompt"))
        assertEquals(shown, chosen.take(shown.length))
        assertEquals(reading.cells.map(cell => cell.position -> cell.top.head.id), shown.zipWithIndex.map((token, i) => prompt - 1 + i -> token))
        shown.length
      assertEquals(read(prompt = 5, answer = 20), 20)
      // The last layer takes one projection for each position.
      assertEquals(read(prompt = 5, answer = 300), LensRequests.MostProjections)
      // This prompt is longer than one pass and fills the context together with the answer.
      assertEquals(read(prompt = engine.slotContext - 100, answer = 100), 100)
    }
  }
