package scallama.cuda

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, MadeUpGguf, Qwen35MoeFixture}
import scallama.backend.{Activation, ExpertLoad, Footprint}
import scallama.gguf.GgmlType
import scallama.model.{Input, SessionCache, Transformer}

/** CUDA required. A backend with a small allowance, whose experts have slots in the memory that
  * its conversations and operands come to need.
  */
class ExpertLendingCudaSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  /** How many experts have a slot now. */
  private def slots(gpu: CudaBackend, slot: Long): Long = gpu.expertCache.get.cachedBytes / slot

  /** Places the experts beside a pool of `slots` of them and a stage, and takes all of the workspace but `left` bytes. */
  private def serve(gpu: CudaBackend, budget: DeviceBudget, slot: Long, stage: Long, slots: Int, left: Option[Long]): Unit =
    // The operands of the trials go first, as before any placement at load.
    gpu.arena.settle()
    budget.leave(Footprint.ScratchReserve + stage + slots * slot)
    val choice = gpu.prefetchAtLoad(0L)
    assert(choice.exists { case ExpertLoad.Fill(_) | ExpertLoad.NoRoom(_) => false; case _ => true }, clues(choice))
    gpu.servingReady()
    // What came to the card at the start is counted, in lent slots too.
    gpu.expertCache.filter(_.loaded > 0).foreach(use => assert(use.uploadedBytes >= use.loaded * slot, clues(use)))
    left.foreach(bytes => gpu.arena.state(gpu.arena.freeForKv - bytes))

  for (name, exact, way) <- Seq(("the engine's choice", false, None), ("every miss uploaded", false, Some("upload")), ("exact products", true, None)) do test(s"a layer that is given to the card while its operands take memory from the experts still gives its result, by $name") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val (count, used, dim, rows) = (8, 2, 256, 64)
    Using.resource(Arena.ofShared()) { memory =>
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, memory)
      val (gate, up, down) = (matrix(GgmlType.Q4_K, 31), matrix(GgmlType.Q4_K, 32), matrix(GgmlType.Q6_K, 33))
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
      val input = Fixtures.randomVector(rows * dim, 5, 0.1f)
      for row <- 0 until rows; k <- 0 until used do input(row * dim + (row + 3 * k) % count) = 2f - k
      def run(short: Boolean): (Seq[Float], Long, Long) =
        val budget = DeviceBudget()
        budget.withBackend(CudaBackend(exact = exact, expertsBy = way)) { gpu =>
          val set = gpu.experts(gate, up, down, used)
          // A second layer, which no pass reads: with it the experts are more than the stage has room for.
          gpu.experts(gate, up, down, used): Unit
          val weights = gpu.weight(router)
          val x = gpu.alloc(rows * dim)
          // Exact products stage one expert at a time, the others a whole layer.
          serve(gpu, budget, set.slotBytes, (if exact then 1 else count) * set.slotBytes, slots = 4, left = Option.when(short)(12 * (set.slotBytes + 256) + 4096))
          val before = slots(gpu, set.slotBytes)
          gpu.write(x, input, input.length)
          gpu.expertPass(false)(gpu.expertFfn(x, rows, weights, set, used, Activation.Silu, x))
          val out = new Array[Float](input.length)
          gpu.read(x, 0, out)
          // The device chose, from every expert of the pool or, once some had left, from those that are here;
          // a layer that began again is counted once.
          if way.isEmpty && !exact && gpu.setup.mixtures.eligible(set) then assertEquals(gpu.expertCache.get.chosen, rows.toLong * used)
          // Memory for one more expert is worth something where rows missed one. By their counts the
          // experts that went are those of the layer no row reads, and they are worth nothing.
          if short then assert(gpu.lendingWorth(set.slotBytes).exists(w => w.perByte > 0 && w.savedPerRow > 0 == (exact || way.nonEmpty)), clues(gpu.lendingWorth(set.slotBytes)))
          (out.toSeq, before, slots(gpu, set.slotBytes))
        }
      val (expected, all, still) = run(short = false)
      assertEquals((all, still), (2L * count, 2L * count))
      val (found, before, after) = run(short = true)
      assertEquals(before, 2L * count)
      assert(after < 2 * count, clues(after))
      val error = Fixtures.relativeError(found.toArray, expected.toArray)
      assert(error < 0.02, clues(error, after))
    }
  }

  // Slots of the pool's own, or none, beside a stage that is there at load, comes with the workspace or never does.
  for (slots, cap) <- Seq((0, false), (0, true), (4, false), (4, true)); stage <- Seq("at load", "later", "never") do
    test(s"every row is served by a pool of $slots slots${if cap then " under a cap" else ""} with a stage $stage") {
      assume(Fixtures.hasCuda, "requires CUDA")
      val (count, used, dim) = (8, 2, 256)
      Using.resource(Arena.ofShared()) { memory =>
        def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, memory)
        val (gate, up, down) = (matrix(GgmlType.Q4_K, 31), matrix(GgmlType.Q4_K, 32), matrix(GgmlType.Q6_K, 33))
        val slot = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count
        val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
        val batches = Seq(1, 4, 1, 64, 1, 4)
        def run(whole: Boolean): Seq[Array[Float]] =
          val budget = DeviceBudget()
          budget.withBackend(CudaBackend(expertCacheBytes = Option.when(cap && !whole)(slots * slot))) { gpu =>
            val sets = Seq.fill(2)(gpu.experts(gate, up, down, used))
            val weights = gpu.weight(router)
            val (x, out) = (gpu.alloc(64 * dim), gpu.alloc(64 * dim))
            if whole then gpu.prefetch(0L)
            else
              gpu.arena.settle()
              budget.leave(Footprint.ScratchReserve + slots * slot + (if stage == "at load" then count * slot else 0L))
              gpu.prefetch(0L)
              gpu.servingReady()
              // A conversation that needs more than is free takes the stage's place. It is gone again, but the stage
              // comes back only after more passes than these.
              if stage == "never" then
                if !(cap && slots == 0) then gpu.arena.release(gpu.arena.state(gpu.arena.freeForKv + count * slot / 2))
                gpu.setup.expertStore.placement(sets(0)) match
                  case Some(pool: gpu.setup.expertStore.Hybrid) => assertEquals(pool.tier.staging, 0L)
                  case other => fail(s"no partial pool but $other")
            for (n, i) <- batches.zipWithIndex yield
              val input = Fixtures.randomVector(n * dim, 5 + i, 0.1f)
              for row <- 0 until n; k <- 0 until used do input(row * dim + (row + i + 3 * k) % count) = 2f - k
              gpu.write(x, input, input.length)
              gpu.expertPass(n == 1)(sets.foreach(set => gpu.expertFfn(x, n, weights, set, used, Activation.Silu, out)))
              val result = new Array[Float](n * dim)
              gpu.read(out, 0, result)
              result
          }
        for ((found, expected), i) <- run(whole = false).zip(run(whole = true)).zipWithIndex do
          val error = Fixtures.relativeError(found, expected)
          assert(error < 0.05, clues(i, batches(i), error))
      }
    }
  test("a step given to the card ahead writes nothing to where an operand was before it moved within the workspace") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val budget = DeviceBudget()
    budget.withBackend { gpu =>
      val (driver, arena, kernels) = (gpu.setup.driver, gpu.arena, gpu.setup.kernels)
      val n = 4096
      val (x, y) = (arena.alloc(n * 4L), arena.alloc(n * 4L))
      arena.reserveExperts(64L << 20)
      val operands = Seq.fill(2)(arena.scratch())
      // A long prompt makes them wide.
      arena.pass(operands.foreach(_(4L << 20): Unit))
      val out = new Array[Float](n)
      def step(p: Int): Unit =
        driver.withForesight("step", Seq(p), () => ()) {
          arena.pass {
            driver.upload(x, Array.fill(n)(p.toFloat), n)
            val last = operands.foldLeft(x) { (from, operand) =>
              val to = operand(n * 4L)
              kernels.copyFloats.launch(Kernels.blocks(n, 256), 1, 256)(from, to, n.toLong)
              to
            }
            kernels.copyFloats.launch(Kernels.blocks(n, 256), 1, 256)(last, y, n.toLong)
            driver.download(y, out)
          }
        }
        assertEquals(out.toSet, Set(p.toFloat))
      (0 until DeviceMemory.Late).foreach(step)
      val before = driver.foreseenPasses
      assert(before.launched >= DeviceMemory.Late - 4 && before.repeated == 0, clues(before))
      arena.trim()
      assertEquals(operands.map(_.capacity), Seq.fill(2)(n * 4L))
      // Another sequence's rows come into what the operands left.
      val rows = new Array[Float]((10 << 20) / 4)
      val at = arena.state(rows.length * 4L)
      driver.upload(at, Array.fill(rows.length)(-1f), rows.length)
      step(DeviceMemory.Late)
      driver.download(at, rows)
      assertEquals(rows.count(_ != -1f), 0)
      // The steps after it are given ahead again, from where the operands are now.
      (1 to 8).foreach(i => step(DeviceMemory.Late + i))
      val after = driver.foreseenPasses
      assert(after.launched >= before.launched + 4 && after.repeated == 0, clues(before, after))
      driver.download(at, rows)
      assertEquals(rows.count(_ != -1f), 0)
      Seq(at, x, y).foreach(arena.release)
    }
  }

  for inside <- Seq(false, true) do test(s"a step given ahead is run again where an operand takes experts away ${if inside then "within a layer" else "between two layers"}") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // As many rows as go without a product of cuBLAS, which no step given ahead has.
    val (count, used, dim, rows) = (8, 2, 256, 4)
    Using.resource(Arena.ofShared()) { memory =>
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, memory)
      val (gate, up, down) = (matrix(GgmlType.Q4_K, 31), matrix(GgmlType.Q4_K, 32), matrix(GgmlType.Q6_K, 33))
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
      val input = Fixtures.randomVector(rows * dim, 5, 0.1f)
      for row <- 0 until rows; k <- 0 until used do input(row * dim + (row + 3 * k) % count) = 2f - k
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val sets = Seq.fill(2)(gpu.experts(gate, up, down, used))
        val weights = gpu.weight(router)
        val (x, outs) = (gpu.alloc(rows * dim), Seq.fill(2)(gpu.alloc(rows * dim)))
        val slot = sets.head.slotBytes
        serve(gpu, budget, slot, count * slot, slots = 4, left = Some(12 * (slot + 256) + (4L << 20)))
        val (driver, arena) = (gpu.setup.driver, gpu.arena)
        val late = arena.scratch()
        val expertStore = gpu.setup.expertStore
        /** Both layers on the same rows; `grow` runs before the second, or while its operands are being taken. */
        def step(p: Int)(grow: => Unit): Seq[Seq[Float]] =
          val found = outs.map(_ => new Array[Float](rows * dim))
          driver.withForesight("step", Seq(p), () => ()) {
            arena.pass {
              driver.upload(x.ptr, input, input.length)
              gpu.expertFfn(x, rows, weights, sets(0), used, Activation.Silu, outs(0))
              if inside then
                ExpertLending.settled {
                  expertStore.table(sets(1)): Unit
                  grow
                }
              else grow
              gpu.expertFfn(x, rows, weights, sets(1), used, Activation.Silu, outs(1))
              outs.zip(found).foreach((from, to) => gpu.read(from, 0, to))
            }
          }
          found.map(_.toSeq)
        assert(expertStore.whole)
        val expected = (0 until 10).map(p => step(p)(())).last
        val before = driver.foreseenPasses
        assert(before.launched > 0 && before.repeated == 0, clues(before))
        // All that is free, and more than half of the lent slots.
        val uses = gpu.expertCache.get.splitUses
        val found = step(10)(late(arena.freeForKv - 5 * (slot + 256)): Unit)
        assert(!expertStore.whole)
        assertEquals(driver.foreseenPasses.repeated, 1L)
        // The first layer once and then both. In the walk that was stopped nothing was chosen for the second:
        // the device had not written its scores.
        assertEquals(gpu.expertCache.get.splitUses - uses, 3L * rows * used)
        for (a, b) <- found.zip(expected) do
          val error = Fixtures.relativeError(a.toArray, b.toArray)
          // Some experts are the processor's now, which rounds otherwise; what no launch wrote would be far off.
          assert(error < 0.05, clues(error))
      }
    }
  }

  test("sequences that grow at once, and a long prompt, take the memory that experts had and answer as with room for all") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val prompt = Array.tabulate(900)(i => (i * 7 + i / 5) % Qwen35MoeFixture.Vocabulary)
    Qwen35MoeFixture().withFile { file =>
      /** The last logits of three sequences that go on in turn and of a fourth with a long prompt, the slots before and
        * after, and what the workspace gave out.
        */
      def run(left: Option[Long]): (Seq[Array[Float]], Long, Long, Long) =
        val budget = DeviceBudget()
        budget.withBackend { gpu =>
          val model = Transformer(gpu, file, maxBatch = 64)
          // Loaded before the placement is planned, as they are with the others for a model the engine opens.
          val _ = gpu.setup.kernels.recurrent
          val sets = gpu.setup.expertStore.fresh
          val slot = sets.head.slotBytes
          serve(gpu, budget, slot, sets.head.count * slot, slots = 2, left)
          val before = slots(gpu, slot)
          val free = gpu.arena.freeForKv
          def session() = model.newSession(1024, paged = false, first = 32, cuts = false, pages = false)
          val short = Vector.fill(3)(session())
          val growing = for step <- 0 until 10; (s, i) <- short.zipWithIndex yield s.eval(Input.tokens(prompt.slice(step * 30 + i, step * 30 + 30 + i))).clone()
          // Single tokens too: with every expert here such a pass is routed on the device and given to it ahead.
          val steps = for i <- 0 until 4; s <- short yield s.eval(Input.tokens(Array(prompt(500 + i)))).clone()
          if left.isEmpty then assert(gpu.expertCache.get.chosen >= steps.size * Qwen35MoeFixture.Layers * Qwen35MoeFixture.Used, clues(gpu.expertCache))
          val long = session()
          val last = prompt.grouped(64).map(part => long.eval(Input.tokens(part)).clone()).toVector.last
          val after = slots(gpu, slot)
          ((growing ++ steps).takeRight(6) :+ last, before, after, free - gpu.arena.freeForKv)
        }
      val (expected, all, still, needed) = run(None)
      assertEquals((all, still), (32L, 32L))
      val (found, before, after, _) = run(Some(needed * 2))
      assert(before > 2 && after < before, clues(before, after, needed))
      for (a, b) <- found.zip(expected) do
        val error = Fixtures.relativeError(a, b)
        assert(error < 0.05, clues(error, before, after, needed))
    }
  }

  test("beside a partial or fully lent pool, slots start at 512 positions, grow once for a long prompt, trim back, and agree with 4,096") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val fixture = Qwen35MoeFixture()
    val wide = fixture.metadata.map {
      case ("qwen35moe.context_length", _) => "qwen35moe.context_length" -> MadeUpGguf.Meta.Num(8192)
      case other => other
    }
    val prompt = Array.tabulate(1500)(i => (i * 7 + i / 5) % Qwen35MoeFixture.Vocabulary)
    MadeUpGguf.withFile(wide, fixture.tensors) { file =>
      // Without lent memory (all experts resident), a slot starts at 4,096 positions.
      val expected = Using.resource(CudaBackend()) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 64)
        val choice = gpu.prefetchAtLoad(0L)
        assert(choice.exists { case ExpertLoad.Fill(_) => true; case _ => false }, clues(choice))
        gpu.servingReady()
        assert(!gpu.expertsBorrow)
        val session = model.newSession(8192)
        try
          assertEquals(session.reservedPositions, SessionCache.First)
          session.eval(Input.tokens(prompt)).clone()
        finally session.release()
      }
      // With a partial pool (2 own slots) and a fully lent pool (0 own slots), slots start at 512,
      // stay at 512 for short prompts, grow once for a 1,500-token prompt, trim back to 512, and match.
      for own <- Seq(2, 0) do
        val budget = DeviceBudget()
        budget.withBackend { gpu =>
          val model = Transformer(gpu, file, maxBatch = 64)
          val _ = gpu.setup.kernels.recurrent
          val sets = gpu.setup.expertStore.fresh
          val slot = sets.head.slotBytes
          gpu.arena.settle()
          budget.leave(Footprint.ScratchReserve + sets.head.count * slot + own * slot)
          val choice = gpu.prefetchAtLoad(0L)
          assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(own, choice))
          gpu.servingReady()
          assert(gpu.expertsBorrow, clues(own))
          val line = gpu.servingLine(choice.get.line(8192))
          val onCard = slots(gpu, slot)
          assert(line.contains(s"$onCard of 32 on the card"), clues(own, onCard, line))
          val short = model.newSession(8192)
          val long = model.newSession(8192)
          try
            assertEquals(short.reservedPositions, SessionCache.Small, clues(own))
            assertEquals(long.reservedPositions, SessionCache.Small, clues(own))
            short.eval(Input.tokens(prompt.take(100))): Unit
            assertEquals(short.reservedPositions, SessionCache.Small, clues(own))
            val found = long.eval(Input.tokens(prompt)).clone()
            assertEquals(long.reservedPositions, 2048, clues(own))
            assertEquals(long.truncate(0), 0)
            assertEquals(long.reservedPositions, SessionCache.Small, clues(own))
            val error = Fixtures.relativeError(found, expected)
            assert(error < 0.05, clues(own, error))
          finally
            short.release()
            long.release()
        }
      // Under a zero expert-cache cap nothing is lent, so slots keep the 4,096-position first size.
      Using.resource(CudaBackend(expertCacheBytes = Some(0L))) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 64)
        gpu.prefetchAtLoad(0L): Unit
        gpu.servingReady()
        assert(!gpu.expertsBorrow)
        val session = model.newSession(8192)
        try assertEquals(session.reservedPositions, SessionCache.First)
        finally session.release()
      }
    }
  }

  test("conversations growing beside lent experts use bounded steps and unlent room before evicting experts") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val fixture = Qwen35MoeFixture()
    val wide = fixture.metadata.map {
      case ("qwen35moe.context_length", _) => "qwen35moe.context_length" -> MadeUpGguf.Meta.Num(16384)
      case other => other
    }
    val prompt = Array.tabulate(4500)(i => (i * 7 + i / 5) % Qwen35MoeFixture.Vocabulary)
    MadeUpGguf.withFile(wide, fixture.tensors) { file =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val model = Transformer(gpu, file, maxBatch = 256)
        val _ = gpu.setup.kernels.recurrent
        val sets = gpu.setup.expertStore.fresh
        val slot = sets.head.slotBytes
        serve(gpu, budget, slot, sets.head.count * slot, slots = 0, left = None)
        assertEquals(slots(gpu, slot), 32L)
        val sixKBytes = gpu.kvCacheBytes(SessionCache.layout(model.config, 256, 256)(6144))
        // Leave enough unlent workspace for four 6,144-position caches and operands, but not four 8,192 caches.
        val reserve = gpu.arena.unlentRoom - 4 * sixKBytes - (16L << 20)
        val pin = Option.when(reserve > 0)(gpu.arena.state(reserve))
        val sessions = Vector.fill(4)(model.newSession(16384))
        try
          sessions.foreach { s =>
            s.eval(Input.tokens(prompt)): Unit
            assertEquals(s.reservedPositions, 6144)
          }
          assertEquals(slots(gpu, slot), 32L, "bounded growth and unlent preference evicted lent experts")
        finally
          sessions.foreach(_.release())
          pin.foreach(gpu.arena.release)
      }
    }
  }
