package scallama

import scallama.Fixtures.ok
import scallama.backend.KvPages
import scallama.sampling.SamplingParams
import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import scala.util.Using

/** With shared pages, pages and history are reused only between requests of the same
  * `cache_salt`: one client must not be able to time another client's cached prompt.
  */
class CacheSaltSuite extends munit.FunSuite:
  private val model   = "qwen3:0.6b"
  private val options = EngineOptions(contextSize = 512, parallel = 2, exact = true)
  private val prompt  = "Red green blue. " * 26
  private def request(salt: String) =
    CompletionRequest(Prompt.Raw(prompt), SamplingParams.Greedy, maxTokens = 8, pastEnd = true, cacheSalt = salt)

  /** Two completions started at once on one engine, in the order of `salts`. */
  private def together(engine: Engine, salts: Seq[String]): Seq[CompletionResult] =
    Using.resource(Executors.newFixedThreadPool(2)) { pool =>
      val start = CountDownLatch(1)
      val runs = salts.map(s => pool.submit(() => { start.await(); engine.complete(request(s))().ok }))
      start.countDown()
      runs.map(_.get(60, TimeUnit.SECONDS))
    }

  test("the same cache_salt shares the other request's pages") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    val expected = Using.resource(Engine.load(model, options.copy(prefixSharing = Some(false)))) { engine =>
      Seq(request("a"), request("a")).map(engine.complete(_)().ok.text)
    }
    Using.resource(Engine.load(model, options)) { engine =>
      assert(engine.prefixSharing)
      val results = together(engine, Seq("a", "a"))
      assertEquals(results.map(_.text), expected)
      assertEquals(results.map(_.cachedTokens).min, 0)
      assert(results.exists(_.cachedTokens >= KvPages.BlockSize), results)
    }
  }

  test("a different cache_salt shares nothing") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(Engine.load(model, options)) { engine =>
      assert(engine.prefixSharing)
      val results = together(engine, Seq("a", "b"))
      assertEquals(results.map(_.cachedTokens), Seq(0, 0))
    }
  }
