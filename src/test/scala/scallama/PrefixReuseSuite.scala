package scallama

import scallama.Fixtures.ok
import scallama.backend.KvPages
import scallama.sampling.SamplingParams
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import scala.util.Using

class PrefixReuseSuite extends CardSuite:
  test("cold readers share pages, diverge independently, and survive a disconnected reader") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val model = "qwen3:0.6b"
    val options = EngineOptions(contextSize = 512, parallel = 2, exact = true)
    val prefix = "Red green blue. " * 26
    val requests = Seq("Name a color.", "Name a fruit.").map { suffix =>
      CompletionRequest(Prompt.Raw(prefix + suffix), SamplingParams.Greedy, maxTokens = 8, pastEnd = true)
    }
    val expected = Using.resource(Engine.load(model, options.copy(prefixSharing = Some(false)))) { engine =>
      requests.map(engine.complete(_)().ok.text)
    }
    Using.resource(Engine.load(model, options)) { engine =>
      assert(engine.prefixSharing)
      Using.resource(Executors.newFixedThreadPool(2)) { pool =>
        val start = CountDownLatch(1)
        val runs = requests.map(r => pool.submit(() => {
          start.await()
          engine.complete(r)().ok
        }))
        start.countDown()
        val results = runs.map(_.get(60, TimeUnit.SECONDS))
        assertEquals(results.map(_.text), expected)
        assert(results.exists(_.cachedTokens >= KvPages.BlockSize), results)
        assertEquals(results.map(_.cachedTokens).min, 0)
        assertEquals(engine.metrics.occupancy.slotsCreated, 2)
        val broken = pool.submit(() => engine.complete(requests.head)(_ => throw java.io.IOException("disconnected")))
        val healthy = pool.submit(() => engine.complete(requests.last)().ok)
        assertEquals(healthy.get(60, TimeUnit.SECONDS).text, expected.last)
        assertWaited(intercept[java.util.concurrent.ExecutionException](broken.get(60, TimeUnit.SECONDS)).getCause.isInstanceOf[java.io.IOException])
        assertEquals(engine.complete(requests.head)().ok.text, expected.head)
      }
    }
  }
