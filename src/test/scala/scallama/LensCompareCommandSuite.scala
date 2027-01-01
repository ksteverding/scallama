package scallama

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.model.{LensAsk, LensLayers, MarkedPassSuite, Qwen4File, SlidingWindowFixture}

class LensCompareCommandSuite extends munit.FunSuite:
  test("lens compares two readings of a prompt on the processor") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, vocabulary = 26) { file =>
      val child = Fixtures.testJvm("scallama.Main", "lens", "--model", file.path.toString,
        "--backend", "cpu", "--raw", "--prompt", "bcde", "--compare", "cpu").start()
      val output = new String(child.getInputStream.readAllBytes(), UTF_8)
      assertEquals(child.waitFor(), 0, output)
      assert(output.contains("No sudden increase in the difference between these runs crossed the limit."), output)
      assert(output.contains("Both runs could still be wrong."), output)
      assert(output.contains("Compared 20 cells in layers 0-4 at positions 0-3"), output)
      assert(output.contains("top ten overlap 10/10"), output)
      assert(output.contains("ranks 1 / 1"), output)
    }
  }

  private def args(file: Path, other: String, more: String*): Args =
    Args.parseFor("lens", List("--model", file.toString, "--backend", "cpu", "--raw", "--prompt", "bcde", "--compare", other) ++ more)

  private def compare(opts: Args): String =
    val written = new java.io.ByteArrayOutputStream
    Console.withOut(written)(LensCompare.run(opts)((name, options) => Engine.load(name, options)))
    written.toString(UTF_8)

  test("a second file of the same model can have quantized matrices") {
    Qwen4File { file =>
      MarkedPassSuite.packed(file) { packed =>
        val output = compare(args(file.path, packed.path.toString))
        assert(output.contains("Compared 16 cells in layers 0-3 at positions 0-3"), output)
        assert(output.contains("No sudden increase in the difference between these runs crossed the limit."), output)
        assert(output.linesIterator.exists(line => line.contains("relative RMS") && line.contains("(stream") && !line.contains("relative RMS 0.000 (stream")), output)
      }
    }
  }

  test("the first engine closes before the other is loaded, even across arithmetic modes") {
    Qwen4File { file =>
      val opened = scala.collection.mutable.ArrayBuffer.empty[Engine]
      val opts = Args.parseFor("lens", List("--model", file.path.toString, "--raw", "--prompt", "abc", "--compare", "exact", "--backend", "cuda"))
      LensCompare.run(opts) { (name, options) =>
        assert(opened.forall(_.state == EngineState.Closed))
        assertEquals(options.device, Device.Cuda)
        assertEquals(options.exact, opened.nonEmpty)
        val engine = Engine.load(name, options.copy(device = Device.Cpu, exact = false))
        opened += engine
        engine
      }
      assertEquals(opened.map(_.state).toList, List(EngineState.Closed, EngineState.Closed))
    }
  }

  test("without a card the exact comparison explains why choosing the processor alone cannot help") {
    Qwen4File { file =>
      for backend <- Seq("auto", "cpu") do
        val opts = Args.parseFor("lens", List("--model", file.path.toString, "--raw", "--prompt", "abc", "--compare", "exact", "--backend", backend))
        val error = intercept[UsageError] {
          LensCompare.run(opts) { (name, options) =>
            if options.device == Device.Cpu then Engine.load(name, options)
            else throw cuda.CudaError.driver("cuInit", "CUDA_ERROR_NO_DEVICE", 100)
          }
        }
        for part <- Seq("CUDA_ERROR_NO_DEVICE", "--backend cpu", "--compare exact") do
          assert(error.message.contains(part), error.message)
    }
  }

  test("different vocabularies and prompt IDs cannot be compared even with equal vocabulary sizes") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, vocabulary = 26) { file =>
      for (token, bos, why) <- Seq(("!", None, "vocabularies"), ("a", Some(2), "prompt token IDs")) do
        SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, vocabulary = 26, firstToken = token, bos = bos) { other =>
          val error = intercept[UsageError](compare(args(file.path, other.path.toString)))
          assert(error.message.contains(why), error.message)
        }
    }
  }

  test("the CLI compares only saved cells and never infers residuals, ten tokens or missing ranks") {
    Qwen4File { file =>
      val old = Files.createTempFile("reading", ".json")
      val page = Files.createTempFile("reading", ".html")
      try
        val json = Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) { engine =>
          val ask = LensAsk(layers = Some(LensLayers.Every(2)), top = 5)
          val words = engine.lens(Prompt.Raw("bcde"), ask).fold(r => fail(r.message), identity)
          LensCommand.json("old", engine.tokenizer, words)
        }
        json.obj.remove("lens"): Unit
        for layer <- json("layers").arr do layer("positions")(0).obj.remove("output_rank"): Unit
        val cell = json("layers")(0)("positions")(0)
        val top = cell("top").arr
        top.remove(0): Unit
        Files.writeString(old, json.render())
        val output = compare(args(file.path, old.toString))
        assert(output.contains("Words only. Saved JSON has no residual states."), output)
        assert(output.contains("First different top token at layer 0, position 3."), output)
        assert(output.contains("Compared 2 cells in layers 0, 2 at positions 3."), output)
        assert(output.contains("top ten overlap – (3/4 listed)"), output)
        assert(output.contains("ranks 1 / –"), output)
        // The JSON counts the overlap as the table does.
        val first = ujson.read(compare(args(file.path, old.toString, "--json")))("cells")(0)
        assertEquals((first("shared").num.toInt, first("compared").num.toInt), (3, 4))
        compare(args(file.path, old.toString, "--html", page.toString))
        val html = Files.readString(page)
        assert(html.contains("First different top token at layer 0, position 3."))
        assert(html.contains("\"changed\":true"))
        assert(!html.contains(old.toString))
        intercept[UsageError](compare(args(file.path, old.toString, "--layers", "1")))
        intercept[UsageError](compare(args(file.path, old.toString, "--html", old.toString)))
        json("prompt")(0) = json("prompt")(1)
        Files.writeString(old, json.render())
        assert(intercept[UsageError](compare(args(file.path, old.toString))).message.contains("prompt token IDs"))
      finally
        Files.delete(old)
        Files.delete(page)
    }
  }

  test("compare rejects output and lens modes it cannot honour before loading a model") {
    for extra <- Seq(List("--lens", "file"), List("--top", "5"), List("--max-tokens", "5", "--json"), List("--mask-punctuation"), List("--from", "a", "--html", "b")) do
      intercept[UsageError](Args.parseFor("lens", List("--compare", "cpu") ++ extra))
    intercept[UsageError](Args.parseFor("lens", List("--compare", "exact", "--exact")))
    intercept[UsageError](Args.parseFor("lens", List("--compare")))
    assertEquals(Args.parseFor("lens", List("--backend", "cpu", "--compare", "exact", "--gpu", "1")).get(CliOption.Gpu), Some("1"))
  }

  test("an HTML comparison cannot overwrite an auxiliary GGUF file") {
    Qwen4File { file =>
      val other = Files.createTempFile("table", ".gguf")
      try
        Files.writeString(other, "GGUF")
        intercept[UsageError](compare(args(file.path, "cpu", "--html", other.toString)))
        assertEquals(Files.readString(other), "GGUF")
      finally Files.delete(other)
    }
  }

  test("the same lens refusal applies to a comparison") {
    SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true, vocabulary = 26, noncausal = true) { file =>
      val error = intercept[UsageError](compare(args(file.path, "cpu")))
      assert(error.message.contains("not causal"), error.message)
    }
  }
