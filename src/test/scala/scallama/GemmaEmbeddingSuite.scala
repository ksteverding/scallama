package scallama

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import java.util.Base64
import scala.concurrent.duration.*
import scala.util.{Failure, Success, Try, Using}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{Input, ModelConfig, ModelStore, SlidingWindowFixture, Transformer}

class GemmaEmbeddingSuite extends MadeUpStore:
  override val munitTimeout = 30.minutes
  private val model = "embeddinggemma-2:740m"
  private val filename = model.replace(':', '-') + ".json"

  test("G12-002 whole-text states keep their token order across batches and a partial final batch") {
    import SlidingWindowFixture.{batch, independentStates, modelFile, tokens}
    val inputs = Input.tokens(tokens(2 * batch + 1, 2))
    val width = 5
    modelFile(23, family = "gemma-embedding2", noncausal = true, projection = Some(width)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        def states(maxBatch: Int) =
          Transformer(cpu, file, maxBatch = maxBatch).newSession(inputs.length).states(inputs, projected = true)
        val expected = states(inputs.length)
        assertEquals(expected.length, inputs.length * width)
        assertEquals(expected.grouped(width).map(_.toList).toSet.size, inputs.length)
        for (route, actual) <- Seq("session" -> states(batch), "independent" -> independentStates(cpu, file, inputs, projected = true)) do
          assertEquals(actual.length, expected.length)
          for row <- inputs.indices do
            val start = row * width
            val error = Fixtures.relativeError(actual.slice(start, start + width), expected.slice(start, start + width))
            assert(error < 1e-5, s"$route row $row relative error $error")
      }
    }
  }

  test("G12-008 projecting Gemma states respects the declared input basis") {
    def read(model: Transformer): Array[Float] =
      model.newSession(16).states(Input.tokens(Array(2, 4, 7)), projected = true)
    Using.resource(CpuBackend()) { cpu =>
      val expected = SlidingWindowFixture.modelFile(23, family = "gemma-embedding2", noncausal = true, projection = Some(5)) { file =>
        read(Transformer(cpu, file, maxBatch = 4))
      }
      SlidingWindowFixture.modelFile(23, family = "gemma-embedding2", noncausal = true, projection = Some(5), turned = Some("output.weight")) { file =>
        Try(Transformer(cpu, file, maxBatch = 4)) match
          case Success(model) =>
            val error = Fixtures.relativeError(read(model), expected)
            assert(error < 1e-5, s"projected row relative error $error")
          case Failure(_: IllegalArgumentException) => () // A loader may refuse an unsupported basis.
          case Failure(error) => throw error
      }
    }
  }

  test("G12-011 a pooled decoder refuses a matrix wider than its declared projection") {
    SlidingWindowFixture.modelFile(23, family = "qwen3", everywhere = true, pooling = Some(1), projection = Some(5), declaredProjection = Some(3)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        intercept[IllegalArgumentException](Transformer(cpu, file, maxBatch = 4))
      }
    }
  }

  test("G12-014 verification refuses a bidirectional append before changing history") {
    SlidingWindowFixture.modelFile(23, family = "gemma-embedding2", noncausal = true, projection = Some(5)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val session = Transformer(cpu, file, maxBatch = 4).newSession(16)
        val prompt = Input.tokens(Array(2, 4))
        session.eval(prompt)
        intercept[IllegalArgumentException](session.evalEach(Array(7)))
        assertEquals(session.position, prompt.length)
        assertEquals(session.commonPrefix(prompt), prompt.length)
      }
    }
  }

  test("G12-024 rejecting an oversized bidirectional eval leaves the session empty") {
    SlidingWindowFixture.modelFile(23, family = "gemma-embedding2", noncausal = true, projection = Some(5)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val session = Transformer(cpu, file, maxBatch = 1, longPasses = Some(false)).newSession(16)
        intercept[IllegalArgumentException](session.eval(Input.tokens(Array(2, 4))))
        assertEquals(session.position, 0)
      }
    }
  }

  store.test("an LFM3 checkpoint with noncausal attention is refused before loading its weights") { dir =>
    for declaration <- Seq[Meta](false, Array(true, false)) do
      val file = Files.write(dir.resolve("lfm3.gguf"), gguf("general.architecture" -> "lfm3", "lfm3.attention.causal" -> declaration))
      val error = intercept[IllegalArgumentException](Using.resource(GgufFile.open(file))(ModelConfig.fromGguf))
      assert(error.getMessage.contains("LFM3 with attention.causal=false"))
  }

  test("Gemma local and global layers match the runner across the window and the query batch boundary") {
    val path = ModelStore.resolve(model).toOption
    val card = sys.env.get("SCALLAMA_ENCODER_CUDA").contains("1")
    if card then assert(path.isDefined, s"missing $model for CUDA parity")
    assume(path.nonEmpty, s"$model is absent")
    def json(path: Path) = ujson.read(Files.readString(path))
    val fixture = json(Path.of("tools/measure/fixtures/encoders", filename))
    assertEquals(path.get.getFileName.toString, fixture("gguf").str.replace(':', '-'))
    val ref = Path.of(sys.env.getOrElse("SCALLAMA_ENCODER_REFERENCE", "target/encoder-reference"), filename)
    val live = Option.when(Files.isRegularFile(ref))(json(ref))
    if card || sys.env.contains("SCALLAMA_ENCODER_REFERENCE") then assert(live.isDefined, s"missing capture $ref")
    live.foreach(f => assertEquals(f("tag").str, model))
    val texts = fixture("inputs").obj.toVector
    val limit = texts.map(_._2("ids").arr.size).max
    assert(limit > 1024)

    def compare(result: Array[Float], expected: Seq[Double], label: String): Unit =
      assertEquals(result.length, expected.size)
      val norm = math.sqrt(result.iterator.map(x => x.toDouble * x).sum)
      val cosine = result.iterator.zip(expected).map((a, b) => a * b).sum / (norm * math.sqrt(expected.map(x => x * x).sum))
      assertEqualsDouble(norm, 1, 1e-5)
      assert(cosine >= 0.999, s"$label cosine $cosine")
      println(f"$label cosine $cosine%.8f")

    def check(device: Device): Vector[Array[Float]] = Using.resource(Engine.load(model, EngineOptions(device = device, contextSize = limit))) { engine =>
      assertEquals(engine.slotContext, limit)
      assertEquals(engine.config.trainedContext, 262144)
      assertEquals(engine.config.attention.map(_.window).toVector, Vector.fill(4)(Vector.fill(5)(1024) :+ Int.MaxValue).flatten)
      if device == Device.Cuda then assert(engine.backendName.startsWith("cuda:"), engine.backendName)
      val passage = fixture("inputs")("across-window")("text").str
      assert(engine.embed(passage + " extra").left.exists(_.code == "context_length_exceeded"))
      texts.map { (key, row) =>
        val text = row("text").str
        val tokenizer = engine.tokenizer
        val ids = tokenizer.bos.toVector ++ tokenizer.encode(text) ++ tokenizer.closing
        assertEquals(ids, row("ids").arr.toVector.map(_.num.toInt))
        val result = engine.embed(text).fold(r => fail(r.message), identity)
        assertEquals(result.tokens, ids.size)
        val bytes = ByteBuffer.wrap(Base64.getDecoder.decode(row("f32le").str)).order(ByteOrder.LITTLE_ENDIAN)
        compare(result.vector, Vector.fill(bytes.remaining / 4)(bytes.getFloat().toDouble), s"$model $device $key bundled runner")
        live.foreach { capture =>
          val record = capture("inputs")(key)
          assertEquals(record("text").str, text)
          assertEquals(record("tokens").num.toInt, ids.size)
          compare(result.vector, record("vector").arr.toVector.map(_.num), s"$model $device $key Ollama HTTP")
        }
        result.vector
      }
    }
    val cpu = check(Device.Cpu)
    Using.resource(Engine.load(model, EngineOptions(device = Device.Cpu, contextAsFits = true))) { engine =>
      assertEquals(engine.slotContext, engine.config.trainedContext)
    }
    if card then
      assert(Fixtures.hasCuda, "SCALLAMA_ENCODER_CUDA=1 requires CUDA")
      check(Device.Cuda).lazyZip(cpu).foreach((gpu, host) => compare(gpu, host.toVector.map(_.toDouble), s"$model CPU/CUDA"))
  }
