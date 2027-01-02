package scallama.server

import scallama.assertWaited
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.AtomicBoolean
import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.{CompletionRequest, Device, Engine, EngineOptions, OutputHandover, Prompt}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{LensAsk, LensPositions, SlidingWindowFixture}
import scallama.sampling.SamplingParams

class StreamLensSuite extends munit.FunSuite:
  private val path = "/v1/completions"
  private val options = EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 3)
  private val ask = LensAsk(positions = LensPositions.Generated, top = 3, watch = Seq("beta"))

  private def stream(engine: Engine, request: CompletionRequest) =
    val ring = OutputHandover(128, 1L << 20, () => fail("unexpected backlog"))
    ring.reading(_ => ())(engine.complete(request)()).fold(e => fail(e.message), identity)

  test("a seeded stream reads each input once and ranks the tokens a plain request picked") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, vocabulary = 26, trained = 128) { file =>
      val options = this.options.copy(parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        val request = CompletionRequest(Prompt.Raw("rainy"), SamplingParams(seed = Some(19L)), maxTokens = 8, pastEnd = true, logProbs = Some(3))
        val plain = stream(engine, request)
        val read = request.copy(lens = Some(ask), cacheSalt = "lens")
        val commands = ArrayBuffer.empty[String]
        engine.submitHook.set(event => { commands += event; () })
        val result = stream(engine, read)
        def ids(r: scallama.CompletionResult) = r.logProbs.map(_.token)
        assertEquals(ids(result), ids(plain))
        assertEquals(result.lens.flatMap(_.answer), Some(ids(plain)))
        assertEquals(result.draftedTokens, 0)
        assertEquals(commands.count(_ == "after"), 1)
        val again = stream(engine, read)
        assertEquals(ids(again), ids(plain))
        assert(again.cachedTokens < again.promptTokens)
        assertEquals(again.lens, result.lens)
        val replay = engine.complete(read.copy(cacheSalt = "replay"))().toOption.get.lens.get
        val cells = result.lens.get.cells
        assertEquals(cells.size, replay.cells.size)
        for (left, right) <- cells.zip(replay.cells) do
          assertEquals(left.copy(top = Nil), right.copy(top = Nil))
          assertEquals(left.top.map(_.id), right.top.map(_.id))
          for (a, b) <- left.top.zip(right.top) do assertEqualsDouble(a.logProb, b.logProb, 1e-5)
      }
    }
  }

  private def watched(n: Int) = ujson.Obj("prompt" -> " alpha", "stream" -> true, "max_tokens" -> n, "temperature" -> 0,
    "lens" -> ujson.Obj("positions" -> "generated", "watch" -> ujson.Arr("beta"), "top" -> 2))

  private def choices(raw: String) = raw.linesIterator.filter(_.startsWith("data: ")).map(_.stripPrefix("data: "))
    .filterNot(_ == "[DONE]").map(line => ujson.read(line)("choices")(0)).toVector

  for broken <- Seq(false, true) do
    test(s"a lens steps alone beside a joint pass, even if a tap fails (failure=$broken)") {
      SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, trained = 128, constantOutput = true, eos = 16) { file =>
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val armed = AtomicBoolean(broken)
        val widths = ArrayBuffer.empty[Int]
        val cpu = new CpuBackend:
          override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
            widths += sequences
            entered.countDown()
            require(release.await(10, TimeUnit.SECONDS))
          override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
            if dst.length == SlidingWindowFixture.dim && armed.compareAndSet(true, false) then throw IllegalStateException("tap failed")
            super.read(src, offset, dst)
        Using.resource(new Engine("test", GgufFile.open(file.path), _ => None, None, options, makeBackend = Some(() => cpu))) { engine =>
          val plain = CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, maxTokens = 6)
          val first = CompletableFuture.supplyAsync(() => stream(engine, plain))
          assertWaited(entered.await(10, TimeUnit.SECONDS))
          val queued = CountDownLatch(2)
          engine.submitHook.set(event => if event == "after" then queued.countDown())
          val second = CompletableFuture.supplyAsync(() => stream(engine, plain.copy(prompt = Prompt.Raw("c"))))
          val lens = CompletableFuture.supplyAsync(() => HttpIngressSuite.post(engine, path, watched(4))._2.toString(UTF_8))
          try assertWaited(queued.await(10, TimeUnit.SECONDS)) finally release.countDown()
          for job <- Seq(first, second) do assertEquals(job.get(10, TimeUnit.SECONDS).text, "a" * 6)
          val raw = lens.get(10, TimeUnit.SECONDS)
          if broken then assert(raw.contains("\"error\"") && !raw.contains("[DONE]"), raw)
          else assertEquals(choices(raw).map(_("text").str).mkString, "aaaa")
          assert(widths.contains(2) && !widths.contains(3), widths)
          assertEquals(stream(engine, plain).text, "a" * 6)
        }
      }
    }

  test("prompt lookup still drafts for a plain stream, never for generated readings") {
    SlidingWindowFixture.modelFile(43, everywhere = true, assistant = true, trained = 128, constantOutput = true, eos = 16) { file =>
      Using.resource(Engine.load(file.path.toString, options.copy(parallel = 1, adapting = false))) { engine =>
        val request = CompletionRequest(Prompt.Raw("a" * 12), SamplingParams.Greedy, maxTokens = 20)
        val plain = stream(engine, request)
        val read = stream(engine, request.copy(lens = Some(ask), cacheSalt = "lens"))
        assert(plain.draftedTokens > 0)
        assertEquals(read.draftedTokens, 0)
        assertEquals(read.text, plain.text)
        assertEquals(read.lens.flatMap(_.answer), Some(Seq.fill(20)(0)))
      }
    }
  }
