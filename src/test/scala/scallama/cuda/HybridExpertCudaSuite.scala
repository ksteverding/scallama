package scallama.cuda

import java.lang.foreign.Arena
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures}
import scallama.backend.{Activation, ExpertCacheUse, ExpertLoad, Footprint, HostMemory, Routes}
import scallama.cpu.ExpertSplit
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Architecture, DenseRequest, Input, ModelStore, SlidingWindowFixture, Transformer}
import scallama.tokenizer.Tokenizer

/** CUDA required. The full-model comparison also needs a cached Qwen3 MoE that fits on
  * the card. Both arms use the same tokens, in independent, sequential backend lifetimes.
  */
class HybridExpertCudaSuite extends CardSuite:
  override val cardLimit = 15.minutes

  test("a partial pool handles hot, cold and split rows, including aliased output and residual addition") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val dim = 256
      val count = 4
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, arena)
      val gate = matrix(GgmlType.Q4_K, 91)
      val up = matrix(GgmlType.Q4_K, 92)
      val down = matrix(GgmlType.Q6_K, 93)
      val bytes = (gate.data.byteSize() + up.data.byteSize() + down.data.byteSize()) / count
      val scores = Vector(Vector(3f, 2f, 0f, 0f), Vector(0f, 0f, 3f, 2f), Vector(3f, 0f, 2f, 0f))
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i =>
        if i % dim < scores.size then scores(i % dim)(i / dim) else 0f))
      val gain = Fixtures.f32Tensor("gain", 1, dim, Array.fill(dim)(1f))
      val inputs = scores.indices.map { row =>
        val x = Fixtures.randomVector(dim, 115 + row, 0.1f)
        scores.indices.foreach(i => x(i) = if i == row then 1f else 0f)
        x
      }
      val batches = inputs.map(Seq(_)) ++ Seq(inputs, Seq.fill(2)(inputs(0)), Seq.fill(2)(inputs(1)), Seq.fill(11)(inputs).flatten)
      val elements = batches.map(_.size).max * dim
      def run(exact: Boolean, way: Option[String], slots: Option[Int], target: Option[DenseRequest] = None) =
        Using.resource(CudaBackend(exact = exact, expertsBy = way, expertCacheBytes = slots.map(_ * bytes), dense = target)) { gpu =>
          val set = gpu.experts(gate, up, down, used = 2)
          val w = gpu.weight(router)
          val norm = gpu.weight(gain)
          val x = gpu.alloc(elements)
          val via = gpu.alloc(elements)
          gpu.prefetch(0L)
          val results = for batch <- batches; residual <- Seq(false, true) yield
            val n = batch.size
            gpu.write(x, batch.flatten.toArray, n * dim)
            if residual then gpu.expertBlock(x, norm, n, dim, 1e-6f, via)(w, set, 2, Activation.Silu)
            else gpu.expertFfn(x, n, w, set, 2, Activation.Silu, x)
            val out = new Array[Float](n * dim)
            gpu.read(x, 0, out)
            out
          if slots.isDefined then
            val use = gpu.expertCache.get
            if exact then
              assertEquals(use.cpuUses, 0L)
              assert(use.streamedUses > 0)
            else if way.exists(Set("cpu", "float", "q8")) then
              val each = 2L * batches.map(_.size).sum
              assertEquals(use.cpuUses, each)
              assertEquals(use.residentUses, each)
              assertEquals(use.staged, 0L)
          results
        }
      def bits(values: Array[Float]) = values.map(java.lang.Float.floatToRawIntBits).toList
      val exact = run(true, None, None)
      for slots <- Seq(0, 1, 2) do
        val partial = run(true, None, Some(slots))
        for (actual, expected) <- partial.zip(exact) do
          assertEquals(bits(actual), bits(expected))
        for row <- inputs.indices; residual <- 0 to 1 do
          val batch = partial(2 * inputs.size + residual)
          val solo = partial(2 * row + residual)
          assertEquals(bits(batch.slice(row * dim, (row + 1) * dim)), bits(solo))
      // The first row selects exactly the two striped residents. Compare its plain and
      // residual products bit for bit to the host-routed upload path on the same cap.
      val upload = run(false, Some("upload"), Some(2))
      val automatic = run(false, None, Some(2))
      assertEquals(automatic.take(2).map(bits), upload.take(2).map(bits))
      val all = run(false, Some("upload"), None)
      for way <- Seq("float", "q8") do
        val mixed = run(false, Some(way), Some(2))
        for (actual, expected) <- mixed.zip(all) do assert(Fixtures.relativeError(actual, expected) < 0.05, clues(way))
      // With wide inputs, the scattered rows on the card are twice as
      // long in bytes. Force host placement but let the engine choose the
      // arithmetic for the missing Qwen4 experts.
      SlidingWindowFixture.modelFile(1, everywhere = true) { file =>
        val target = Some(WideRows.request(Architecture.Qwen4, file))
        val reference = run(false, Some("upload"), None, target)
        val mixed = run(false, Some("cpu"), Some(2), target)
        for (actual, expected) <- mixed.zip(reference) do
          val gap = Fixtures.relativeError(actual, expected)
          assert(gap < 0.001, clues(gap))
      }
    }
  }

  test("where the card's products and the processor's both fail, the card's failure is thrown with the other in it") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, dim) = (4, 256)
      def matrix(seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), GgmlType.Q8_0, seed, arena)
      val (gate, up, down) = (matrix(91), matrix(92), matrix(93))
      Using.resource(CudaBackend(expertCacheBytes = Some(2 * 3 * gate.data.byteSize() / count))) { gpu =>
        val set = gpu.experts(gate, up, down, used = 2)
        gpu.prefetch(0L)
        val store = gpu.setup.expertStore
        val tier = store.placement(set) match
          case Some(pool: store.Hybrid) => pool.tier
          case other => fail(s"no partial pool but $other")
        val (here, away) = (0 until count).partition(tier.address(set, _).isDefined)
        val split = ExpertSplit(Routes(Array(here.head, away.head), Array(0.5f, 0.5f)), 1, here.contains)
        val none = Array.emptyFloatArray // no row for the processor to read
        intercept[java.util.concurrent.CompletionException](tier.alongside(set, split, none, Activation.Silu)(()))
        val moved = intercept[ExpertLending.Moved](tier.alongside(set, split, none, Activation.Silu)(throw ExpertLending.Moved()))
        assertEquals(moved.getSuppressed.length, 1)
      }
    }
  }

  test("after the uploads were timed anew, a pass still finds the experts it stages, not those of the timing") {
    assume(Fixtures.hasCuda, "requires CUDA")
    // The file only says how much the model reads from it.
    SlidingWindowFixture.modelFile(1, everywhere = true)(file => Using.resource(Arena.ofShared()) { arena =>
      val (count, dim) = (4, 256)
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, arena)
      val layers = Seq(91, 95).map(seed => (matrix(GgmlType.Q4_K, seed), matrix(GgmlType.Q4_K, seed + 1), matrix(GgmlType.Q6_K, seed + 2)))
      val slot = (layers(0)(0).data.byteSize() + layers(0)(1).data.byteSize() + layers(0)(2).data.byteSize()) / count
      Using.resource(CudaBackend(expertCacheBytes = Some(4 * slot), expertFiles = Seq(file))) { gpu =>
        val sets = layers.map((gate, up, down) => gpu.experts(gate, up, down, used = 2))
        gpu.prefetch(0L)
        gpu.servingReady()
        val store = gpu.setup.expertStore
        def staged(set: DevExperts): Seq[Boolean] = store.placement(set) match
          case Some(pool: store.Hybrid) =>
            val lacking = (0 until count).filter(pool.tier.address(set, _).isEmpty)
            assert(lacking.size == 2 && pool.tier.staging > 0, clues(lacking, pool.tier.staging))
            pool.addresses(set, lacking, ahead = false).toSeq.map { (e, at) =>
              val bytes = set.gate.data.byteSize() / count
              val found = arena.allocate(bytes)
              gpu.setup.driver.download(at, found)
              found.mismatch(set.gate.data.asSlice(e * bytes, bytes)) == -1
            }
          case other => fail(s"no partial pool but $other")
        sets.foreach(set => assertEquals(staged(set), Seq(true, true)))
        val direct = sets.map(_.direct.map(_.data.byteSize()).sum)
        val read = PinnedExperts.Read(FileBytes(file.byteSize), FileBytes(sets.map(_.storedBytes).sum), FileBytes(gpu.expertCache.fold(0L)(_.cachedBytes)))
        val hostRoom = HostMemory.besidesCache.zip(HostMemory.total).exists { (available, total) =>
          direct.foldLeft(Option(0L)) { (freed, bytes) =>
            freed.filter(n => PinnedExperts.spare(bytes, read.after(n), Some(available), Some(total))).map(_ + bytes)
          }.isDefined
        }
        assume(!gpu.setup.driver.integrated, "requires a card with its own memory")
        assume(hostRoom, "requires a host with memory to pin")
        val limit = System.nanoTime() + 10_000_000_000L
        while !sets.forall(_.isPinned) && System.nanoTime() < limit do Thread.sleep(5)
        assert(sets.forall(_.isPinned), "the partial pool's experts were not pinned")
        // The thread says that it has ended a moment after the last layer. One of these passes hears it first.
        for pass <- 0 until 20 do
          assertEquals(gpu.expertPass(false)(staged(sets(1))), Seq(true, true), clues(pass))
          Thread.sleep(10)
      }
    })
  }

  test("a prompt has the next layer's experts come early, and a decode pass has the link bring some of its misses") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (count, dim, rows) = (16, 256, 64)
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("expert", IArray(count, dim, dim), t, seed, arena)
      val layers = Seq(91, 95).map(seed => (matrix(GgmlType.Q4_K, seed), matrix(GgmlType.Q4_K, seed + 1), matrix(GgmlType.Q6_K, seed + 2)))
      val slot = (layers(0)(0).data.byteSize() + layers(0)(1).data.byteSize() + layers(0)(2).data.byteSize()) / count
      val router = Fixtures.f32Tensor("router", count, dim, Array.tabulate(count * dim)(i => if i / dim == i % dim then 1f else 0f))
      class Pass(gpu: CudaBackend):
        val sets = layers.map((gate, up, down) => gpu.experts(gate, up, down, used = 2))
        val w = gpu.weight(router)
        val (x, out) = (gpu.alloc(rows * dim), gpu.alloc(rows * dim))
        val loaded = gpu.prefetchAtLoad(0L)
        // Row r chooses experts r and r + 1, counted round.
        def write(chosen: Seq[Int]): Unit =
          val input = Fixtures.randomVector(chosen.size * dim, 5, 0.1f)
          for (e, r) <- chosen.zipWithIndex; k <- 0 until 2 do input(r * dim + (e + k) % count) = 2f - k
          // Give groups of 32 and 256 the same peak outside the router's first 16 columns.
          for i <- 31 until input.length by 32 do input(i) = if i / 32 % 2 == 0 then 2f else -2f
          gpu.write(x, input, input.length)
        def layer(i: Int, n: Int): Array[Float] =
          val result = Array.fill(n * dim)(Float.NaN)
          gpu.write(out, result, result.length)
          gpu.expertFfn(x, n, w, sets(i), 2, Activation.Silu, out)
          gpu.read(out, 0, result)
          result
      val all = layers.size * count * slot
      val expected = Using.resource(CudaBackend(expertCacheBytes = Some(all))) { gpu =>
        val resident = Pass(gpu)
        assertEquals(resident.loaded, Some(ExpertLoad.Fill(all)))
        val batches = (0 until rows) +: (0 until count).map(Seq(_))
        batches.map { chosen =>
          resident.write(chosen)
          chosen -> layers.indices.map(i => resident.layer(i, chosen.size))
        }.toMap
      }
      // At load the backend times one upload. Where that came out slow, the processor keeps every miss
      // of a decode pass, and the time of the link is not corrected. A fresh backend measures again.
      def bothSeen(): Option[ExpertCacheUse] = Using.resource(CudaBackend(expertCacheBytes = Some(8 * slot))) { gpu =>
        val partial = Pass(gpu)
        def pass(chosen: Seq[Int]): Unit =
          partial.write(chosen)
          gpu.expertPass(chosen.size == 1) {
            for i <- layers.indices do
              def check(): Unit =
                val result = partial.layer(i, chosen.size)
                val error = Fixtures.relativeError(result, expected(chosen)(i))
                assert(result.forall(_.isFinite) && error < 0.05, clues(chosen, i, error))
              val before = gpu.expertCache.get
              check()
              val after = gpu.expertCache.get
              val arrived = after.shared - before.shared
              if arrived > 0 then
                // Use the newly filled slots again before another layer can take them.
                check()
                val hits = gpu.expertCache.get.residentUses - after.residentUses
                assertEquals(hits, after.residentUses - before.residentUses + arrived, clues(chosen, i))
          }
        def until(done: => Boolean)(run: Int => Unit): Unit =
          val limit = System.nanoTime() + 4_000_000_000L
          Iterator.from(0).takeWhile(_ => !done && System.nanoTime() < limit).foreach(run)
        // How many come depends on how fast the card and the link are, and that some do on neither.
        until(gpu.expertCache.get.early > 0)(_ => pass(0 until rows))
        until(gpu.expertCache.get.shared > 0)(i => pass(Seq(i * 5 % count)))
        gpu.expertCache
      }
      val tries = LazyList.continually(bothSeen()).take(5)
      assert(tries.exists(_.exists(use => use.early > 0 && use.shared > 0)), clues(tries.toList))
    }
  }

  test("cached Qwen3 MoE prompt and decode logits with full and thinned expert pools") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val names = sys.env.get("SCALLAMA_TEST_MOE").fold(Seq("qwen3:30b-a3b", "qwen3:30b"))(Seq(_))
    val path = names.flatMap(ModelStore.resolve(_).toOption).headOption
    assume(path.isDefined, s"requires a cached MoE from ${names.mkString(", ")}")
    Using.resource(GgufFile.open(path.get)) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      val prompt = tokenizer.encode("A small copper pot")
      val expertBytes = file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(_.data.byteSize()).sum
      assert(expertBytes > 0)
      def logits(exact: Boolean, partial: Boolean, continuation: Seq[Int]) =
        val way = Option.unless(partial)("upload")
        Using.resource(CudaBackend(exact = exact, expertsBy = way, expertCacheBytes = Option.when(partial)(expertBytes / 8))) { gpu =>
          assume(gpu.deviceMemory.exists(_.free > file.byteSize + Footprint.ScratchReserve), "needs room for the all-card reference")
          val model = Transformer(gpu, file, maxBatch = 8)
          val session = model.newSession(128)
          val choice = gpu.prefetchAtLoad(0L)
          if partial then assert(choice.exists { case ExpertLoad.Hybrid(_) => true; case _ => false }, clues(choice))
          else assertEquals(choice, Some(ExpertLoad.Fill(expertBytes)))
          val promptLogits = session.eval(Input.tokens(prompt)).clone()
          val rows = (0 until 4).foldLeft(Vector(promptLogits)) { (before, step) =>
            val token = continuation.lift(step).getOrElse(scallama.argMax(before.last))
            before :+ session.eval(Array(Input.token(token))).clone()
          }
          if partial then
            val use = gpu.expertCache.get
            if exact then assert(use.cpuUses == 0 && use.streamedUses > 0, clues(use))
            else assert(use.residentUses > 0 && use.cpuUses + use.streamedUses > 0, clues(use))
          rows
        }
      for exact <- Seq(true, false) do
        val expected = logits(exact, partial = false, Seq.empty)
        val greedy = expected.map(scallama.argMax)
        val actual = logits(exact, partial = true, greedy)
        if exact then actual.zip(expected).foreach { (a, b) =>
          assertEquals(a.map(java.lang.Float.floatToRawIntBits).toSeq, b.map(java.lang.Float.floatToRawIntBits).toSeq)
        }
        val errors = actual.zip(expected).map(Fixtures.relativeError)
        assert(actual.map(scallama.argMax) == greedy || errors.forall(_ < 1e-5), clues(exact, greedy, errors))
    }
  }

  test("serving a partial expert pool arms the allocation check before its first pass") {
    assume(Fixtures.hasCuda, "requires CUDA")
    assume(sys.env.get("SCALLAMA_TEST_DENSE_ADMISSION").contains("1"), "requires strict split checks")
    val t = ExpertFixture.quantized("weights", IArray(4, 32, 32), GgmlType.Q8_0, 1)
    for exact <- Seq(false, true) do
      val gpu = CudaBackend(exact = exact, expertCacheBytes = Some(t.data.byteSize()))
      try
        gpu.experts(t, t, t, 1)
        gpu.prefetch(0L)
        gpu.servingReady()
        val error = intercept[IllegalStateException] {
          gpu.expertPass(true) {
            if exact then gpu.setup.driver.temporary(alloc => alloc(1L))
            else gpu.arena.alloc(1L)
          }
        }
        assert(error.getMessage.contains("1 device bytes after readiness"), error.getMessage)
      finally
        if gpu.admissionFailure.isDefined then intercept[IllegalStateException](gpu.close()): Unit
        else gpu.close()
  }
