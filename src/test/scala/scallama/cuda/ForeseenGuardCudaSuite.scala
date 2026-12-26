package scallama.cuda

import java.util.concurrent.atomic.AtomicInteger

/** What a pass given to the card ahead saves of a model's memory comes back only where it was saved (`Driver.foreseen`). */
class ForeseenGuardCudaSuite extends munit.FunSuite:
  // The first use of a card compiles its kernels.
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")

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
        driver.foreseen("step", Seq(p), () => (), Seq.empty, () => { saved.incrementAndGet(): Unit }, () => { restored.incrementAndGet(): Unit }) {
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
