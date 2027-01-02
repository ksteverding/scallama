package scallama.cuda

import scallama.assertWaited
import scallama.CardSuite
import java.lang.foreign.Arena
import java.nio.file.Files
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.backend.{EarlyLaunches, KvCacheType, KvLayout, MemorySize, Span}
import java.util.concurrent.atomic.AtomicInteger

/** What a pass given to the card ahead saves of a model's memory comes back only where it was saved (`Driver.withForesight`). */
class ForeseenGuardCudaSuite extends CardSuite:
  // The first use of a card compiles its kernels.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  test("a pass that ends before the card was given anything takes nothing back, and one that missed takes back what it saved") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    DeviceBudget().withBackend { gpu =>
      val (driver, arena, copy) = (gpu.setup.driver, gpu.arena, gpu.setup.kernels.copyFloats)
      val n = 256
      val Seq(from, to, kept) = Seq.fill(3)(arena.alloc(n * 4L))
      val (saved, restored) = (AtomicInteger(), AtomicInteger())
      driver.upload(from, Array.fill(n)(7f), n)
      /** A pass of `launches` copies; what it saves and takes back is counted. */
      def step(p: Int, launches: Int): Unit =
        driver.withForesight("step", Seq(p), () => (), Seq.empty, () => { saved.incrementAndGet(): Unit }, () => { restored.incrementAndGet(): Unit }) {
          (0 until launches).foreach(i => copy.launch(1, 1, 256)(from, if i == 0 then to else kept, n.toLong))
        }
      (0 to 3).foreach(step(_, launches = 1))
      assert(saved.get > 0, "no pass was given ahead")
      assertEquals(restored.get, 0)
      val before = saved.get
      step(4, launches = 0)
      assertEquals((saved.get, restored.get), (before, 0), "a pass without a launch took back a memory it had not saved")
      (10 to 13).foreach(step(_, launches = 1))
      val again = saved.get
      step(14, launches = 2)
      assertEquals((saved.get, restored.get), (again + 1, 1), "the pass that missed")
      Seq(from, to, kept).foreach(arena.release)
    }
  }

  test("where a pass that missed cannot take back what it saved, that error is thrown and the pass does not run again") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    DeviceBudget().withBackend { gpu =>
      val (driver, arena, copy) = (gpu.setup.driver, gpu.arena, gpu.setup.kernels.copyFloats)
      val n = 256
      val Seq(from, other, to) = Seq.fill(3)(arena.alloc(n * 4L))
      Seq(from, other).foreach(driver.upload(_, Array.fill(n)(7f), n))
      val lost = IllegalStateException("what was saved is lost")
      val runs = AtomicInteger()
      /** A pass that copies `source` and then reads back what the rest of it depends on. */
      def step(p: Int, source: DevPtr): Unit =
        driver.withForesight("step", Seq(p), () => (), Seq.empty, () => (), () => throw lost) {
          runs.incrementAndGet(): Unit
          copy.launch(1, 1, 256)(source, to, n.toLong)
          driver.decides()
        }
      (0 to 3).foreach(step(_, from))
      assertEquals(runs.get, 4)
      assert(intercept[IllegalStateException](step(4, other)) eq lost)
      assertEquals(runs.get, 5)
      Seq(from, other, to).foreach(arena.release)
    }
  }

  test("a direct step can use the room for the rollback copy on the card") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    ForeseenGuardProbe.tight()
  }

  test("a rollback copy that does not fit takes no room from experts or conversations") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend(exact = true)) { gpu =>
      val state = gpu.memory(1, MemorySize(0, 256))
      val cache = gpu.kvCache(KvLayout.dense(16, Seq(32)))
      val (experts, conversations) = (AtomicInteger(), AtomicInteger())
      gpu.arena.onShortage(() => { experts.incrementAndGet(); false })
      gpu.onKvShortage(() => { conversations.incrementAndGet(); false })
      budget.leave(512)
      for step <- 0 to 3 do
        gpu.expertPass(true)(gpu.launchEarly("step", Seq(cache -> step), () => (), Seq(state))(gpu.scale(CudaBackend.DevBuf(state.inputs, Some(256L)), 2f, 256)))
      assertEquals((experts.get, conversations.get), (0, 0))
      budget.lift()
    }
  }

  test("a step that needs the copy's space for attention advances the state just once") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    ForeseenGuardProbe.growing(checkState = true)
  }

  test("a direct step can use the room for the rollback copy and a predicted step still saves it") {
    val root = Files.createTempDirectory("foreseen-guard")
    try
      RecordingDriver.install(root)
      val probe = scallama.Fixtures.testJvm("scallama.cuda.ForeseenGuardProbe")
      val env = probe.environment()
      env.keySet().removeIf(key => key.startsWith("SCALLAMA_") || key.startsWith("RECORDING_"))
      env.put("CUDA_VISIBLE_DEVICES", "")
      env.put("CUDA_HOME", root.toString)
      env.put("SCALLAMA_CACHE_DIR", "")
      env.put("SCALLAMA_TEST_CUDA_FAILURE", "decode")
      val trace = root.resolve("trace")
      val child = probe.redirectOutput(trace.toFile).start()
      try assertWaited(child.waitFor(60, TimeUnit.SECONDS), "the recording JVM did not finish")
      finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
      val lines = Files.readAllLines(trace).asScala.toList
      assertEquals(child.exitValue(), 0, lines.takeRight(100).mkString("\n"))
      val (original, rest) = lines.span(_ != "growing")
      val (growing, later) = rest.span(_ != "missed")
      val (missed, failed) = later.span(_ != "failed handoff")
      for pass <- Seq(original, growing, missed, failed) do
        assertEquals(pass.filter(s => s.startsWith("copy") || s == "replay"), List("copy-async 1024", "replay", "copy 1024"))
        val running = pass.dropWhile(_ != "copy-async 1024").takeWhile(_ != "copy 1024")
        assert(!running.contains("free"))
        assert(running.contains("wait context"))
      for pass <- Seq(growing, missed) do
        assertEquals(pass.dropWhile(_ != "copy 1024").take(7), List("copy 1024", "launch scale 1x1x1",
          "wait context", "free", "alloc 2048", "launch attention_once_g1_e4 2x1x1", "launch attention_merge 1x1x1"))
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))
  }

object ForeseenGuardProbe:
  def growing(checkState: Boolean, moved: Boolean = false): Unit =
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend(attentionBy = Some("rows"), kvCacheType = KvCacheType.Native, powerThrottled = Some(false))) { gpu =>
      val state = gpu.memory(1, MemorySize(0, 256))
      val inputs = CudaBackend.DevBuf(state.inputs, Some(256L))
      gpu.write(inputs, Array.fill(256)(1f), 256)
      val cache = gpu.kvCache(KvLayout.dense(128, Seq(128)))
      val zero = gpu.alloc(64 * 128)
      val out = gpu.alloc(128)
      gpu.write(zero, new Array[Float](64 * 128), 64 * 128)
      gpu.kvStore(cache, 0, Span(0, 64, 0), zero, zero)
      // At 64 positions attention needs two slices. Their sums fit in 2048 bytes
      // only if the graph has given back the 1024 bytes it saved.
      budget.leave(2048)
      val callbacks = AtomicInteger()
      val reclaimed = AtomicInteger()
      gpu.onKvShortage(() => { reclaimed.incrementAndGet(); false })
      for pos <- 60 to 63 do gpu.expertPass(true) {
        gpu.launchEarly("step", Seq(cache -> pos), () => { callbacks.incrementAndGet(): Unit }, Seq(state)) {
          gpu.scale(inputs, 2f, 256)
          // The test budget refuses before Driver.alloc can report the memory change.
          if moved && pos == 63 then gpu.setup.driver.moved()
          gpu.attention(zero, cache, 0, Span(0, 1, pos), 1, 1, 128, 1f, Int.MaxValue, out)
        }
      }
      require(callbacks.get == 4)
      require(reclaimed.get == 0, "asked for a conversation before giving back the copy")
      require(gpu.foreseenPasses.contains(EarlyLaunches(1L, 1L)), s"expected one retry, got ${gpu.foreseenPasses}")
      if checkState then require(gpu.readArray(inputs, 0, 256).forall(_ == 16f))
      budget.lift()
    }

  def tight(): Unit =
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend(exact = true)) { gpu =>
      val cache = gpu.kvCache(KvLayout.windowed(8, Vector(64), Vector(Int.MaxValue))(_ => 1))
      val state = gpu.memory(1, MemorySize(0, 256))
      val work = gpu.arena.scratch(replace = true)
      budget.leave(1024)
      gpu.expertPass(true)(gpu.launchEarly("step", Seq(cache -> 0), () => (), Seq(state))(work(1024))): Unit
      budget.lift()
    }

  def main(args: Array[String]): Unit =
    Using.resource(Arena.ofConfined()) { arena =>
      require(Libraries.load(arena, "libcuda.so.1", "libcuda.so").find("recordingDriver").isPresent)
    }
    val budget = DeviceBudget()
    budget.withBackend(CudaBackend(exact = true)) { gpu =>
      val state = gpu.memory(1, MemorySize(0, 256))
      val cache = gpu.kvCache(KvLayout.dense(16, Seq(32)))
      val buffer = CudaBackend.DevBuf(state.inputs, Some(256L))
      val work = gpu.arena.scratch(replace = true)
      val driver = gpu.setup.driver
      budget.leave(1024)
      for step <- 0 to 7 do
        def meanwhile(): Unit = if step == 3 then
          // While the graph runs, even a shortage must leave its copy alone.
          val refused =
            try { work(1024); false }
            catch case error: CudaError if error.outOfMemory => true
          require(refused, "the running graph lost its rollback copy")
        gpu.expertPass(true) {
          gpu.launchEarly("step", Seq(cache -> step), meanwhile, Seq(state)) {
            // The second prediction needs work before launch, so it must be cancelled.
            if step == 7 then
              require(!driver.submittingDirectly)
              work(1024): Unit
              require(driver.submittingDirectly)
            gpu.scale(buffer, 2f, 256)
            if step == 3 then
              gpu.scale(buffer, 2f, 256)
              // The first prediction missed. Only its direct retry reaches the allocation.
              driver.decides()
              work(1024): Unit
          }
        }
        if step == 3 then work.discard()
      require(gpu.foreseenPasses.contains(EarlyLaunches(1L, 1L)), s"expected a miss on step four only, got ${gpu.foreseenPasses}")
      budget.lift()
    }
    tight()
    println("growing")
    growing(checkState = false)
    println("missed")
    growing(checkState = false, moved = true)
    println("failed handoff")
    DeviceBudget().withBackend(CudaBackend(exact = true)) { gpu =>
      val state = gpu.memory(1, MemorySize(0, 256))
      val cache = gpu.kvCache(KvLayout.dense(16, Seq(32)))
      val buffer = CudaBackend.DevBuf(state.inputs, Some(256L))
      val failure = CudaError("handoff failed", outOfMemory = true)
      def step(pos: Int): Unit =
        gpu.launchEarly("step", Seq(cache -> pos), () => if pos == 3 then throw failure, Seq(state)) {
          gpu.scale(buffer, 2f, 256)
        }
      (0 to 2).foreach(step)
      require(scala.util.Try(step(3)).failed.toOption.exists(_ eq failure), "lost the handoff failure")
    }
