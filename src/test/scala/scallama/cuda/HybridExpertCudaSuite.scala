package scallama.cuda

import java.lang.foreign.Arena
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.{Activation, ExpertLoad}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Architecture, DenseRequest, Input, ModelStore, SlidingWindowFixture, Transformer}
import scallama.tokenizer.Tokenizer

/** CUDA required. The full-model comparison also needs a cached Qwen3 MoE that fits on
  * the card. Both arms use the same tokens, in independent, sequential backend lifetimes.
  */
class HybridExpertCudaSuite extends munit.FunSuite:
  override val munitTimeout = 15.minutes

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
          assume(gpu.deviceMemory.exists(_.free > file.byteSize + ExpertCache.ScratchReserve), "needs room for the all-card reference")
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
