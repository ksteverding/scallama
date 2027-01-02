package scallama.server

import scallama.assertWaited
import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, CountDownLatch, Executors, TimeUnit}
import scala.util.Using
import scallama.{Command, Device, Engine, EngineOptions, Rejection, WorkQueue}
import scallama.backend.CpuBackend
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.SlidingWindowFixture

class PassShortageSuite extends munit.FunSuite:
  for shortage <- Seq(true, false) do
    test(s"both HTTP requests see the failure of their shared pass and a single request still runs, out of memory = $shortage") {
      SlidingWindowFixture.modelFile(71, everywhere = true, assistant = true, constantOutput = true) { file =>
        val cpu = new CpuBackend():
          override private[scallama] def attentionBatch(sequences: Seq[Sequence]): AttentionBatch =
            if sequences.size == 2 then throw CudaError("shared attention failed", outOfMemory = shortage)
            super.attentionBatch(sequences)
        val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 2)
        Using.resources(new Engine("test", GgufFile.open(file.path), _ => None, None, options, Some(() => cpu)),
            Executors.newVirtualThreadPerTaskExecutor()) { (engine, threads) =>
          val limits = engine.servingLimits.copy(queuedCommands = 2, postPermits = 2)
          val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
          def post(prompt: String) =
            val body = ujson.Obj("prompt" -> prompt, "max_tokens" -> 1).render().getBytes(UTF_8)
            val out  = ByteArrayOutputStream()
            val ex   = new HttpIngressSuite.Exchange("/v1/completions", ByteArrayInputStream(body), out)
            routes.route(ex)
            (ex.status, ujson.read(out.toByteArray))

          // Hold the worker between passes until both requests are in its inbox.
          val began = CountDownLatch(1)
          val queued = CountDownLatch(2)
          val reply = CompletableFuture[Either[Rejection, Unit]]()
          val pause = Command.BetweenPasses(() => {
            began.countDown()
            require(queued.await(10, TimeUnit.SECONDS))
          }, reply)
          val paused = threads.submit(() => engine.submit(pause, reply))
          assertWaited(began.await(10, TimeUnit.SECONDS))
          engine.submitHook.set { case "after" => queued.countDown(); case _ => () }
          val requests = Seq("bbbb", "cccc").map(prompt => threads.submit(() => post(prompt)))
          assertWaited(paused.get(10, TimeUnit.SECONDS).isRight)
          val failures = requests.map(_.get(10, TimeUnit.SECONDS))
          assertEquals(post("dddd")._1, 200)
          failures.foreach { (status, body) =>
            assertEquals(body("error")("message").str, "shared attention failed")
            assertEquals(status, if shortage then 503 else 500)
            assertEquals(body("error")("code").str, if shortage then "out_of_memory" else "internal_error")
          }
        }
      }
    }

  test("a processor state allocation refusal has the same HTTP status as a card allocation refusal") {
    val error = new RuntimeException("state") with scallama.backend.MemoryFault:
      val outOfMemory = true
      val terminal = false
    assertEquals(HttpError.failure(error), HttpError.of(Rejection.OutOfMemory("state")))
    error.addSuppressed(IllegalStateException("release"))
    assertEquals(HttpError.failure(error).status, 500)
  }
