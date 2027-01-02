package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.collection.mutable
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, dot, ExpertFixture, Fixtures, MadeUpGguf, SoftCard}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, Backend, CpuBackend}
import scallama.gguf.{Dequant, GgmlType, GgufFile, Recode, TensorInfo}
import scallama.model.{Architecture, DenseRequest, ModelConfig}

/** Gemma 4 26B's experts on the card: gate and up in one Q4_K tensor, the down matrices in
  * Q5_1, which the card's kernels do not read, each with a factor of what it puts out. The card
  * writes every expert's down matrix anew as Q8_0 with its factor in it
  * (`DownRewrite`) and is held to the processor, which reads them as stored.
  */
class FusedExpertsCudaSuite extends CardSuite:
  // The first backend on a card compiles its kernels.
  override val cardLimit = 15.minutes
  private val (dim, hidden, count, used) = (256, 64, 16, 4)
  private val gateUp  = ExpertFixture.quantized("gate_up", IArray(count, 2 * hidden, dim), GgmlType.Q4_K, 31)
  private val down    = centred(ExpertFixture.quantized("down", IArray(count, dim, hidden), GgmlType.Q5_1, 32))
  private val factors = IArray.tabulate(count)(e => 0.5f + e / 16f)
  private val router  = Fixtures.f32Tensor("router", count, dim, Fixtures.randomVector(count * dim, 33, 0.05f))

  /** Values around zero, as a trained model's are, rather than all of one sign. */
  private def centred(t: TensorInfo): TensorInfo =
    val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    for block <- 0L until t.data.byteSize() / t.tpe.blockBytes do
      val at = block * t.tpe.blockBytes
      t.data.set(half, at + 2, java.lang.Float.floatToFloat16(-15.5f * java.lang.Float.float16ToFloat(t.data.get(half, at))))
    t

  private def scaled(factors: Option[IArray[Float]])(b: Backend): b.Experts = b.fusedExperts(gateUp, down, used, factors)

  /** What `b` puts out, and the bytes of its expert pool and of one slot where it has a pool. */
  private def run(b: Backend, rows: Int)(experts: (b: Backend) => b.Experts): (Array[Float], Option[(Long, Long)]) =
    val set = experts(b)
    b.prefetch(0L)
    val (x, out) = (b.alloc(rows * dim), b.alloc(rows * dim))
    b.write(x, Fixtures.randomVector(rows * dim, 34 + rows), rows * dim)
    b.expertFfn(x, rows, b.weight(router), set, used, Activation.Gelu, out)
    val result = new Array[Float](rows * dim)
    b.read(out, 0, result)
    val pool = (b, set) match
      case (cuda: CudaBackend, experts: DevExperts) => cuda.expertCache.map(_.cachedBytes -> experts.slotBytes)
      case _                                        => None
    (result, pool)

  for (rows, slots) <- Seq((1, None), (5, None), (64, None), (5, Some(6))) do
    test(s"the card's mix of fused Q4_K and rewritten Q5_1 experts with factors is the processor's: $rows rows, ${slots.fold("all experts")(s => s"$s slots")}") {
      assume(Fixtures.hasCuda, "no CUDA device")
      // An expert's slot is its gate and up rows, one part of the fused tensor, and its down matrix as Q8_0.
      val bytes = slots.map(_ * (gateUp.data.byteSize() + GgmlType.Q8_0.byteSize(down.elems)) / count)
      val (expected, _) = Using.resource(CpuBackend())(run(_, rows)(scaled(Some(factors))))
      val (got, pool) = Using.resource(CudaBackend(expertCacheBytes = bytes))(run(_, rows)(scaled(Some(factors))))
      val (unscaled, _) = Using.resource(CpuBackend())(run(_, rows)(scaled(None)))
      for n <- slots; (cached, slot) <- pool do assertEquals(cached, n * slot, s"a pool of $n slots of $slot bytes")
      assert(slots.isEmpty || pool.isDefined, "the card made no pool")
      assert(Fixtures.relativeError(got, expected) < 2e-2, clues(Fixtures.relativeError(got, expected)))
      assert(Fixtures.relativeError(unscaled, expected) > 0.1, "the factors make no difference here: the test tells nothing")
    }

  // Q8_0 holds the numbers of a Q5_0 block as they are, so exact products differ by the order of their sums alone.
  for (exact, most) <- Seq(true -> 1e-5, false -> 2e-2); slots <- Seq(None, Some(6)) do
    test(s"separate experts with Q5_0 down matrices give the processor's mix (exact=$exact, ${slots.fold("all experts")(s => s"$s slots")})") {
      assume(Fixtures.hasCuda, "no CUDA device")
      val Seq(gate, up) = Seq("gate", "up").zipWithIndex.map((name, i) => ExpertFixture.quantized(name, IArray(count, hidden, dim), GgmlType.Q4_K, 51 + i)).runtimeChecked
      val out           = ExpertFixture.quantized("down", IArray(count, dim, hidden), GgmlType.Q5_0, 53)
      val bytes         = slots.map(_ * (gate.data.byteSize() + up.data.byteSize() + GgmlType.Q8_0.byteSize(out.elems)) / count)
      def separate(b: Backend): b.Experts = b.experts(gate, up, out, used)
      for rows <- Seq(1, 5, 64) do
        val (expected, _) = Using.resource(CpuBackend())(run(_, rows)(separate))
        val (got, pool)   = Using.resource(CudaBackend(exact = exact, expertCacheBytes = bytes))(run(_, rows)(separate))
        for n <- slots; (cached, slot) <- pool do assertEquals(cached, n * slot, s"a pool of $n slots of $slot bytes")
        assert(Fixtures.relativeError(got, expected) < most, clues(rows, Fixtures.relativeError(got, expected)))
    }

  for slots <- Seq(0, 2) do
    test(s"exact products read an expert before the next one is written to its slot: $slots slots kept") {
      assume(Fixtures.hasCuda, "no CUDA device")
      // Many rows for each expert: its products take far longer than the way of the next one to the card.
      // The software card does one thing after the other, so a few say there what many would.
      val (rows, wide, inner) = (if SoftCard.present then 256 else 16384, 512, 256)
      val both    = ExpertFixture.quantized("wide_gate_up", IArray(count, 2 * inner, wide), GgmlType.Q4_K, 36)
      val back    = centred(ExpertFixture.quantized("wide_down", IArray(count, wide, inner), GgmlType.Q5_1, 37))
      val choices = Fixtures.f32Tensor("wide_router", count, wide, Fixtures.randomVector(count * wide, 38, 0.05f))
      val input   = Fixtures.randomVector(rows * wide, 35)
      def mixes(times: Int, cap: Option[Long]): Seq[Array[Float]] = Using.resource(CudaBackend(exact = true, expertCacheBytes = cap)) { gpu =>
        val set = gpu.fusedExperts(both, back, used, Some(factors))
        gpu.prefetch(0L)
        val (x, out, weights) = (gpu.alloc(rows * wide), gpu.alloc(rows * wide), gpu.weight(choices))
        gpu.write(x, input, rows * wide)
        val results = Seq.fill(times) {
          gpu.expertFfn(x, rows, weights, set, used, Activation.Gelu, out)
          val result = new Array[Float](rows * wide)
          gpu.read(out, 0, result)
          result
        }
        for _ <- cap; use <- gpu.expertCache do assert(use.staged + use.loaded > count, clues(use))
        results
      }
      val whole = mixes(1, None).head
      val slot = (both.data.byteSize() + GgmlType.Q8_0.byteSize(back.elems)) / count
      for (mix, i) <- mixes(4, Some(slots * slot)).zipWithIndex do
        assert(Fixtures.relativeError(mix, whole) < 1e-5, clues(i, Fixtures.relativeError(mix, whole)))
    }

  private def gemma4MoeFile(gateUpType: GgmlType, downType: GgmlType, scaledDown: Boolean, denseType: GgmlType = GgmlType.Q4_K)(use: GgufFile => Unit): Unit =
    val meta = MadeUpGguf.decoderMetadata("gemma4", dim, 1).filterNot(_._1.endsWith(".feed_forward_length")) ++ Seq(
      "gemma4.feed_forward_length" -> Meta.Num(hidden),
      "gemma4.attention.head_count_kv" -> Meta.Num(1),
      "gemma4.attention.key_length" -> Meta.Num(64),
      "gemma4.attention.value_length" -> Meta.Num(64),
      "gemma4.attention.sliding_window" -> Meta.Num(4),
      "gemma4.attention.sliding_window_pattern" -> Meta.Ints(Seq(1)),
      "gemma4.expert_count" -> Meta.Num(count),
      "gemma4.expert_used_count" -> Meta.Num(used),
      "gemma4.expert_feed_forward_length" -> Meta.Num(hidden),
    )
    def raw(t: TensorInfo) = Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toSeq)
    val embd = Tensor("token_embd.weight", Seq(8, dim), f32 = Seq.fill(8 * dim)(0.1f))
    val norm = Tensor("blk.0.attn_norm.weight", Seq(dim), f32 = Seq.fill(dim)(1f))
    val gu = ExpertFixture.quantized("blk.0.ffn_gate_up_exps.weight", IArray(count, 2 * hidden, dim), gateUpType, 41)
    val dn = ExpertFixture.quantized("blk.0.ffn_down_exps.weight", IArray(count, dim, hidden), downType, 42)
    val w0 = ExpertFixture.quantized("blk.0.attn_q.weight", IArray(dim, dim), denseType, 43)
    val extra = Option.when(scaledDown)(Tensor("blk.0.ffn_down_exps.scale", Seq(count), f32 = Seq.fill(count)(1f)))
    MadeUpGguf.withFile(meta, Seq(embd, norm, raw(w0), raw(gu), raw(dn)) ++ extra)(use)

  test("DenseEntries turns wideExperts on for Gemma 4 MoE with Q4_K/Q5_K fused experts and rewritten Q5_1 or Q8_0 down") {
    def wide(file: GgufFile, draft: Option[GgufFile] = None): Boolean =
      val req = DenseRequest(file, ModelConfig.fromGguf(file), 64, 128, 1, draft = draft)
      DenseEntries(req, packed = false, None, gather = false, None).wideExperts
    // Gemma 4 26B layer mixes: Q4_K or Q5_K fused gate+up, Q5_1 or Q8_0 down with per-expert scales, Q5_K/Q4_K dense.
    gemma4MoeFile(GgmlType.Q4_K, GgmlType.Q5_1, scaledDown = true)(f => assert(wide(f)))
    gemma4MoeFile(GgmlType.Q5_K, GgmlType.Q5_1, scaledDown = true, denseType = GgmlType.Q5_K)(f => assert(wide(f)))
    gemma4MoeFile(GgmlType.Q5_K, GgmlType.Q8_0, scaledDown = true)(f => assert(wide(f)))
    gemma4MoeFile(GgmlType.Q8_0, GgmlType.Q8_0, scaledDown = false)(f => assert(wide(f)))
    // Separate draft or unsupported formats keep 8-bit inputs.
    gemma4MoeFile(GgmlType.Q4_K, GgmlType.Q5_1, scaledDown = true)(f => assert(!wide(f, draft = Some(f))))
    gemma4MoeFile(GgmlType.Q5_1, GgmlType.Q5_1, scaledDown = true)(f => assert(!wide(f)))
    gemma4MoeFile(GgmlType.Q4_K, GgmlType.Q5_1, scaledDown = true, denseType = GgmlType.Q3_K)(f => assert(!wide(f)))
  }

  test("Gemma 4 MoE selects 16-bit Q5_K and Q8_0 expert readers automatically across decode and grouped batches") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val hasTensor = Using.resource(Driver())(_.hasIntegerTensorCores)
    val gateUp5 = ExpertFixture.quantized("gate_up_q5", IArray(count, 2 * hidden, dim), GgmlType.Q5_K, 45)
    val downQ8  = ExpertFixture.quantized("down_q8", IArray(count, dim, hidden), GgmlType.Q8_0, 46)
    // Also check a width >= 512 for down so ExpertTiles exercises share=2 on Q8_0 grouped tiles.
    val (bigDim, bigHidden) = (256, 512)
    val bigGateUp5 = ExpertFixture.quantized("big_gu_q5", IArray(count, 2 * bigHidden, bigDim), GgmlType.Q5_K, 47)
    val bigDown51  = centred(ExpertFixture.quantized("big_dn_q51", IArray(count, bigDim, bigHidden), GgmlType.Q5_1, 48))
    val bigRouter  = Fixtures.f32Tensor("big_router", count, bigDim, Fixtures.randomVector(count * bigDim, 49, 0.05f))

    gemma4MoeFile(GgmlType.Q5_K, GgmlType.Q5_1, scaledDown = true) { file =>
      val req = DenseRequest(file, ModelConfig.fromGguf(file), 256, 256, 1)
      Using.resource(CudaBackend(dense = Some(req))) { gpu =>
        assert(gpu.setup.kernels.wideExperts, "expected wideExperts on for Gemma 4 MoE")
        assert(gpu.setup.kernels.wideInputs, "expected wideInputs on for Gemma 4 MoE")
        assert(gpu.describe.exists(_.contains("16-bit inputs")), clues(gpu.describe))

        def checkSet(gu: TensorInfo, dn: TensorInfo, rtr: TensorInfo, d: Int, sc: Option[IArray[Float]], rows: Int, expectedKernels: Seq[String]): Unit =
          def runOn(b: Backend) =
            val set = b.fusedExperts(gu, dn, used, sc)
            b.prefetch(0L)
            val (x, out) = (b.alloc(rows * d), b.alloc(rows * d))
            b.write(x, Fixtures.randomVector(rows * d, 50 + rows), rows * d)
            b.expertFfn(x, rows, b.weight(rtr), set, used, Activation.Gelu, out)
            val res = new Array[Float](rows * d)
            b.read(out, 0, res)
            res
          val expected = Using.resource(CpuBackend())(runOn)
          val beforeChosen = gpu.expertCache.fold(0L)(_.chosen)
          val counts = mutable.Map.empty[String, Int]
          val got = EncoderCounters.counting(counts)(runOn(gpu))
          val deltaChosen = gpu.expertCache.fold(0L)(_.chosen) - beforeChosen
          assertEquals(deltaChosen, rows.toLong * used, clues(gu.tpe, dn.tpe, dn.cols, rows, counts))
          for name <- expectedKernels do
            assert(counts.getOrElse(name, 0) > 0, clues(rows, name, counts))
          val tol = if dn.tpe == GgmlType.Q5_1 then 2e-2 else 1e-3
          val err = Fixtures.relativeError(got, expected)
          assert(err < tol, clues(gu.tpe, dn.tpe, rows, err, counts))

        // Decode single row -> routed 16-bit kernels; few rows -> grouped row 16-bit kernels.
        checkSet(gateUp5, downQ8, router, dim, None, 1, Seq("matmul_q5_k_i16_routed", "matmul_q8_0_i16_routed"))
        checkSet(gateUp5, downQ8, router, dim, None, 4, Seq("matmul_q5_k_i16_grouped", "matmul_q8_0_i16_grouped"))
        checkSet(gateUp5, down, router, dim, Some(factors), 4, Seq("matmul_q5_k_i16_grouped", "matmul_q8_0_i16_grouped"))

        if hasTensor then
          // Resident grouped batches hitting t1 (avg <= 8), t2 (avg <= 16), and t4 (avg > 16) for both Q5_K and Q8_0.
          checkSet(gateUp5, downQ8, router, dim, None, 24, Seq("few_q5_k_i16_grouped", "few_q8_0_i16_grouped"))
          checkSet(gateUp5, downQ8, router, dim, None, 56, Seq("few_q5_k_i16_grouped_t2", "few_q8_0_i16_grouped_t2"))
          checkSet(gateUp5, downQ8, router, dim, None, 128, Seq("few_q5_k_i16_grouped_t4", "few_q8_0_i16_grouped_t4"))
          // Rewritten Q5_1 down with hidden = 512 (share = 2 on Q8_0 grouped tiles) and fused Q4_K + Q5_1 (hidden = 64, non-256 multiple).
          checkSet(bigGateUp5, bigDown51, bigRouter, bigDim, Some(factors), 24, Seq("few_q5_k_i16_grouped", "few_q8_0_i16_grouped"))
          checkSet(gateUp, down, router, dim, Some(factors), 64, Seq("few_q4_k_i16_grouped_t2", "few_q8_0_i16_grouped_t2"))

        // Width 704 (Gemma 4 26B's actual expert hidden width, not a multiple of 256, share = 2) through grouped experts.
        val (dim704, hidden704) = (256, 704)
        val gu5_704 = ExpertFixture.quantized("gu_q5_704", IArray(count, 2 * hidden704, dim704), GgmlType.Q5_K, 71)
        val gu4_704 = ExpertFixture.quantized("gu_q4_704", IArray(count, 2 * hidden704, dim704), GgmlType.Q4_K, 72)
        val dnQ8_704 = ExpertFixture.quantized("dn_q8_704", IArray(count, dim704, hidden704), GgmlType.Q8_0, 73)
        val dn51_704 = centred(ExpertFixture.quantized("dn_q51_704", IArray(count, dim704, hidden704), GgmlType.Q5_1, 74))
        checkSet(gu5_704, dnQ8_704, router, dim704, None, 1, Seq("matmul_q5_k_i16_routed", "matmul_q8_0_i16_routed"))
        checkSet(gu5_704, dnQ8_704, router, dim704, None, 4, Seq("matmul_q5_k_i16_grouped", "matmul_q8_0_i16_grouped"))
        if hasTensor then
          checkSet(gu5_704, dnQ8_704, router, dim704, None, 24, Seq("few_q5_k_i16_grouped", "few_q8_0_i16_grouped"))
          checkSet(gu5_704, dnQ8_704, router, dim704, None, 56, Seq("few_q5_k_i16_grouped_t2", "few_q8_0_i16_grouped_t2"))
          checkSet(gu5_704, dnQ8_704, router, dim704, None, 128, Seq("few_q5_k_i16_grouped_t4", "few_q8_0_i16_grouped_t4"))
          checkSet(gu4_704, dn51_704, router, dim704, Some(factors), 64, Seq("few_q4_k_i16_grouped_t2", "few_q8_0_i16_grouped_t2"))
      }
      // Partial expert pool (host-grouped path) with wideExperts on.
      val partialBytes = 6L * (gateUp5.data.byteSize() + GgmlType.Q8_0.byteSize(down.elems)) / count
      Using.resource(CudaBackend(expertCacheBytes = Some(partialBytes), dense = Some(req))) { gpu =>
        assert(gpu.setup.kernels.wideExperts)
        def runPartial(b: Backend) =
          val set = b.fusedExperts(gateUp5, down, used, Some(factors))
          b.prefetch(0L)
          val (x, out) = (b.alloc(24 * dim), b.alloc(24 * dim))
          b.write(x, Fixtures.randomVector(24 * dim, 88), 24 * dim)
          b.expertFfn(x, 24, b.weight(router), set, used, Activation.Gelu, out)
          val res = new Array[Float](24 * dim)
          b.read(out, 0, res)
          res
        val expected = Using.resource(CpuBackend())(runPartial)
        val counts = mutable.Map.empty[String, Int]
        val got = EncoderCounters.counting(counts)(runPartial(gpu))
        if hasTensor then
          assert(counts.keysIterator.exists(_.startsWith("few_q5_k_i16_grouped")), clues(counts))
          assert(counts.keysIterator.exists(_.startsWith("few_q8_0_i16_grouped")), clues(counts))
        assert(Fixtures.relativeError(got, expected) < 2e-2, clues(Fixtures.relativeError(got, expected)))
      }
    }
  }

  test("rewritten Q5_1 down preserves small hidden signals beside a spike that 8-bit inputs zero out") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val hasTensor = Using.resource(Driver())(_.hasIntegerTensorCores)
    val leShort = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    val leInt = ValueLayout.JAVA_INT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    // Build fused Q5_K gate+up so activated hidden column 0 of each 32-group is ~100 (spike)
    // and columns 1..31 are ~0.29 (signal): 8-bit quantization rounds 0.29 / (100/127) = 0.36 to 0,
    // while 16-bit preserves ~94 / 32767.
    val guSpike = ExpertFixture.quantized("gu_spike", IArray(count, 2 * hidden, dim), GgmlType.Q5_K, 91)
    val guSeg = guSpike.data
    val blockBytes = GgmlType.Q5_K.blockBytes.toLong
    val spikeHalf = java.lang.Float.floatToFloat16(1f / 256f)
    val signalHalf = java.lang.Float.floatToFloat16(1f / 4096f)
    for e <- 0 until count; r <- 0 until 2 * hidden do
      val at = (e.toLong * 2 * hidden + r) * blockBytes
      guSeg.set(leShort, at, if (r % hidden) % 32 == 0 then spikeHalf else signalHalf)
      guSeg.set(leShort, at + 2, 0.toShort)
      for j <- 0 until 4 do guSeg.set(ValueLayout.JAVA_BYTE, at + 4 + j, 1.toByte)
      for j <- 4 until 8 do guSeg.set(ValueLayout.JAVA_BYTE, at + 4 + j, 0.toByte)
      for j <- 8 until 12 do guSeg.set(ValueLayout.JAVA_BYTE, at + 4 + j, 1.toByte)
      for j <- 0 until 32 do guSeg.set(ValueLayout.JAVA_BYTE, at + 16 + j, 0.toByte)
      for j <- 0 until 128 do guSeg.set(ValueLayout.JAVA_BYTE, at + 48 + j, 0xaa.toByte)
    // Build Q5_1 down with d = 1/16, m = -1 and q[0] = 16 -> exact weight 0 on the spike column,
    // nonzero weights on columns 1..31. DownRewrite preserves the exact zero in column 0.
    val dnSpike = ExpertFixture.quantized("dn_spike", IArray(count, dim, hidden), GgmlType.Q5_1, 92)
    val dnSeg = dnSpike.data
    val q51Bytes = GgmlType.Q5_1.blockBytes.toLong
    val dHalf = java.lang.Float.floatToFloat16(1f / 16f)
    val mHalf = java.lang.Float.floatToFloat16(-1f)
    for b <- 0L until dnSeg.byteSize() / q51Bytes do
      val at = b * q51Bytes
      dnSeg.set(leShort, at, dHalf)
      dnSeg.set(leShort, at + 2, mHalf)
      dnSeg.set(leInt, at + 4, dnSeg.get(leInt, at + 4) | 1)
      dnSeg.set(ValueLayout.JAVA_BYTE, at + 8, (dnSeg.get(ValueLayout.JAVA_BYTE, at + 8) & 0xf0).toByte)

    def runOn(b: Backend, rows: Int): Array[Float] =
      val set = b.fusedExperts(guSpike, dnSpike, used, Some(factors))
      b.prefetch(0L)
      val (x, out) = (b.alloc(rows * dim), b.alloc(rows * dim))
      val in = Array.tabulate(rows * dim)(i => 1f + 0.002f * ((i / dim * 7 + i % dim) % 5))
      b.write(x, in, in.length)
      b.expertFfn(x, rows, b.weight(router), set, used, Activation.Gelu, out)
      val res = new Array[Float](rows * dim)
      b.read(out, 0, res)
      res

    gemma4MoeFile(GgmlType.Q5_K, GgmlType.Q5_1, scaledDown = true) { file =>
      val req = DenseRequest(file, ModelConfig.fromGguf(file), 256, 256, 1)
      Using.resources(CudaBackend(dense = Some(req)), CudaBackend(gemmMinBatch = Int.MaxValue)) { (wideGpu, narrowGpu) =>
        assert(wideGpu.setup.kernels.wideExperts && !narrowGpu.setup.kernels.wideInputs)
        val cases = Seq(1 -> ("matmul_q8_0_i16_routed", "matmul_q8_0_i8_routed"), 4 -> ("matmul_q8_0_i16_grouped", "matmul_q8_0_i8_grouped")) ++
          Option.when(hasTensor)(Seq(
            24 -> ("few_q8_0_i16_grouped", "matmul_q8_0_i8_routed"),
            64 -> ("few_q8_0_i16_grouped_t2", "matmul_q8_0_i8_routed"),
            128 -> ("few_q8_0_i16_grouped_t4", "matmul_q8_0_i8_grouped"),
          )).getOrElse(Nil)
        for (rows, (downKernel16, downKernel8)) <- cases do
          val expected = Using.resource(CpuBackend())(runOn(_, rows))
          val counts16 = mutable.Map.empty[String, Int]
          val got16 = EncoderCounters.counting(counts16)(runOn(wideGpu, rows))
          val counts8 = mutable.Map.empty[String, Int]
          val got8 = EncoderCounters.counting(counts8)(runOn(narrowGpu, rows))
          assert(counts16.getOrElse(downKernel16, 0) > 0, clues(rows, downKernel16, counts16))
          assert(counts8.getOrElse(downKernel8, 0) > 0, clues(rows, downKernel8, counts8))
          val err16 = Fixtures.relativeError(got16, expected)
          val err8 = Fixtures.relativeError(got8, expected)
          assert(err16 < 1e-2, clues(rows, downKernel16, err16))
          assert(err8 > 0.5, clues(rows, "8-bit must miss the spike-masked signal", err8))
      }
    }
  }

  test("wide Q8_0 expert down kernels handle matrices starting at 2 mod 4 (DevExperts.alignOf Q8_0 = 2)") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val hasTensor = Using.resource(Driver())(_.hasIntegerTensorCores)
    WideRows.withDevice(Architecture.Gemma4) { gpu =>
      val driver = gpu.setup.driver
      val kernels = gpu.setup.kernels
      val memory = gpu.setup.arena
      assert(kernels.wideExperts && kernels.extendedWide)
      Using.resource(Arena.ofConfined()) { host =>
        val rows = 19
        val experts = 2
        for cols <- Seq(704, 96) do
          val matrices = Array.tabulate(experts)(e => ExpertFixture.quantized(s"dn_${cols}_$e", IArray(rows, cols), GgmlType.Q8_0, 120 + cols + e, host))
          val decoded = matrices.map(Dequant.all)
          val bytesEach = matrices.head.data.byteSize()
          val stride = Math.ceilDiv(bytesEach + 2L, 4L) * 4L // base addresses 0 mod 4; offset=2L makes down 2 mod 4
          val raw = memory.alloc(experts * stride + 4L)
          assertEquals(raw.address & 3L, 0L)
          val groups = cols / 32
          val share = if cols >= 512 then 2 else 1

          def uploadAt(offset: Long): Array[Long] =
            Array.tabulate(experts) { e =>
              val base = raw + e * stride
              val dst = base + offset
              assertEquals(dst.address & 3L, offset & 3L)
              driver.upload(dst, matrices(e).data)
              base.address
            }

          def quantizeInputs(nPerExpert: Int): (Array[Float], DevPtr, DevPtr, DevPtr) =
            val total = experts * nPerExpert
            val inputs = Array.tabulate(total * cols) { i =>
              val code = if i % 32 == 0 then 127 else (i * 19 + i / cols * 7) % 251 - 125
              Math.scalb(code.toFloat, i / 32 % 4 - 5)
            }
            val x = memory.alloc(inputs.length * 4L)
            driver.upload(x, inputs, inputs.length)
            val xq = memory.alloc(inputs.length.toLong * 2L)
            val xd = memory.alloc(total.toLong * groups * 4L)
            val xs = memory.alloc(total.toLong * groups * 4L)
            kernels.quantize.launch(Kernels.blocks(groups, Kernels.RowsPerBlock), total, Kernels.RowsPerBlock * Kernels.Warp)(x, xq, xd, xs, cols)
            (inputs, xq, xd, xs)

          def expectedOf(inputs: Array[Float], nPerExpert: Int): Array[Float] =
            Array.tabulate(experts * nPerExpert * rows) { i =>
              val slot = i / rows
              val e = slot / nPerExpert
              dot(inputs, slot * cols, decoded(e), i % rows * cols, cols).toFloat
            }

          def makeGroups(bases: Array[Long], nPerExpert: Int): DevPtr =
            import GroupedSlots.Group
            val buf = memory.alloc(experts * Group.Bytes)
            val longs = new Array[Long](experts * Group.Words)
            for e <- bases.indices do Group.write(longs, e, bases(e), e * nPerExpert, nPerExpert)
            driver.upload(buf, longs)
            buf

          val q8Exp = kernels.integer(GgmlType.Q8_0).experts.get
          // Routed (n = 1 per expert)
          locally {
            val (inputs, xq, xd, xs) = quantizeInputs(1)
            val expected = expectedOf(inputs, 1)
            val out = memory.alloc(expected.length * 4L)
            def run(offset: Long): Array[Float] =
              val bases = uploadAt(offset)
              val baseBuf = memory.alloc(experts * 8L)
              driver.upload(baseBuf, bases)
              driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
              val outer = Kernels.blocks(rows, Kernels.RowsPerBlock)
              q8Exp.routed.launch(outer, experts, Kernels.RowsPerBlock * Kernels.Warp)(
                baseBuf, offset, offset, xq, xd, xs, out, out, rows, cols, 1, outer)
              val got = new Array[Float](expected.length)
              driver.download(out, got)
              got
            val at0 = run(0L)
            val at2 = run(2L)
            assertEquals(at2.toSeq, at0.toSeq, clues("routed", cols))
            assert(Fixtures.relativeError(at2, expected) < 2e-4, clues("routed", cols, Fixtures.relativeError(at2, expected)))
          }
          // Grouped row kernel (n = 4 per expert)
          locally {
            val (inputs, xq, xd, xs) = quantizeInputs(4)
            val expected = expectedOf(inputs, 4)
            val out = memory.alloc(expected.length * 4L)
            def run(offset: Long): Array[Float] =
              val grp = makeGroups(uploadAt(offset), 4)
              driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
              val outer = Kernels.blocks(rows, Kernels.RowsPerBlock)
              q8Exp.grouped.launch(outer, experts, Kernels.RowsPerBlock * Kernels.Warp)(
                grp, offset, offset, xq, xd, xs, out, out, rows, cols, outer)
              val got = new Array[Float](expected.length)
              driver.download(out, got)
              got
            val at0 = run(0L)
            val at2 = run(2L)
            assertEquals(at2.toSeq, at0.toSeq, clues("grouped", cols))
            assert(Fixtures.relativeError(at2, expected) < 2e-4, clues("grouped", cols, Fixtures.relativeError(at2, expected)))
          }
          // Grouped tensor-core tiles (t1, t2, t4)
          if hasTensor then
            for (nPerExpert, suffix) <- Seq(5 -> "", 13 -> "_t2", 29 -> "_t4") do
              val (inputs, xq, xd, xs) = quantizeInputs(nPerExpert)
              val expected = expectedOf(inputs, nPerExpert)
              val out = memory.alloc(expected.length * 4L)
              val tile = kernels.fewGrouped(GgmlType.Q8_0).forRows(nPerExpert)
              assertEquals(tile.name, s"few_q8_0_i16_grouped$suffix")
              val inner = Kernels.blocks(rows, (Kernels.RowsPerBlock / share) * 16)
              def run(offset: Long): Array[Float] =
                val grp = makeGroups(uploadAt(offset), nPerExpert)
                driver.upload(out, Array.fill(expected.length)(Float.NaN), expected.length)
                tile.launch(inner, experts, 256)(grp, offset, offset, xq, xd, xs, out, out, rows, cols, inner, share)
                val got = new Array[Float](expected.length)
                driver.download(out, got)
                got
              val at0 = run(0L)
              val at2 = run(2L)
              assertEquals(at2.toSeq, at0.toSeq, clues(tile.name, cols, nPerExpert))
              assert(Fixtures.relativeError(at2, expected) < 2e-4, clues(tile.name, cols, nPerExpert, Fixtures.relativeError(at2, expected)))
      }
    }
  }

  test("the card refuses a fused gate and up tensor of an odd row count, and one in MXFP4") {
    val odd = TensorInfo("odd", IArray(2, 3, 32), GgmlType.Q8_0, java.lang.foreign.Arena.ofAuto().allocate(GgmlType.Q8_0.byteSize(2L * 3 * 32)))
    val oddDown = TensorInfo("down", IArray(2, 32, 1), GgmlType.F32, java.lang.foreign.Arena.ofAuto().allocate(4L * 64))
    val error = intercept[IllegalArgumentException](DevExperts(0, odd, odd, oddDown, 1, fused = true))
    assert(error.getMessage.contains("as many up rows as gate rows"), error.getMessage)
    val packed = TensorInfo("mxfp4", IArray(2, 4, 32), GgmlType.MXFP4, java.lang.foreign.Arena.ofAuto().allocate(GgmlType.MXFP4.byteSize(2L * 4 * 32)))
    val packedDown = TensorInfo("down", IArray(2, 32, 2), GgmlType.F32, java.lang.foreign.Arena.ofAuto().allocate(4L * 128))
    val refused = intercept[IllegalArgumentException](DevExperts(0, packed, packed, packedDown, 1, fused = true))
    assert(refused.getMessage.contains("MXFP4 are not read on the card"), refused.getMessage)
  }

  /** A backend's own way for `set` to the card and back: the down matrices in slots that `bring` filled. */
  private def written(gpu: CudaBackend, set: DevExperts, experts: Seq[Int])(bring: Seq[ExpertUploads.Item] => Unit): Seq[MemorySegment] =
    val slots = gpu.setup.arena.alloc(set.slotBytes * experts.size)
    val items = experts.zipWithIndex.map((e, i) => ExpertUploads.Item(set, e, slots + i * set.slotBytes))
    try
      bring(items)
      items.map(item => read(gpu, item.to + set.downAt, set.downBytes))
    finally gpu.setup.arena.release(slots)

  private def read(gpu: CudaBackend, at: DevPtr, bytes: Long): MemorySegment = Using.resource(Arena.ofConfined()) { arena =>
    val native = arena.allocate(bytes)
    gpu.setup.driver.download(at, native)
    MemorySegment.ofArray(native.toArray(ValueLayout.JAVA_BYTE))
  }

  /** Expert `e`'s matrix as the processor writes it anew. */
  private def reference(stored: TensorInfo, e: Int, factor: Float): MemorySegment =
    // Formats of whole levels times one scale for 32 weights keep their levels.
    if stored.tpe == GgmlType.Q8_0 || Dequant.Leveled(stored.tpe) then leveled(stored, e, factor) else rounded(stored, e, factor)

  private def rounded(stored: TensorInfo, e: Int, factor: Float): MemorySegment =
    val values = new Array[Float](Math.toIntExact(stored.elems / stored.shape(0)))
    Dequant.range(stored, e.toLong * values.length, values.length, values, 0)
    val bytes = MemorySegment.ofArray(new Array[Byte](GgmlType.Q8_0.byteSize(values.length).toInt))
    Recode.eightBit(values, factor, bytes)
    bytes

  private def leveled(stored: TensorInfo, e: Int, factor: Float): MemorySegment = Using.resource(Arena.ofConfined()) { arena =>
    val half  = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    val all   = Recode(stored, _ == GgmlType.Q8_0, arena).data
    val each  = all.byteSize() / stored.shape(0)
    val bytes = MemorySegment.ofArray(all.asSlice(e * each, each).toArray(ValueLayout.JAVA_BYTE))
    for block <- 0L until each by GgmlType.Q8_0.blockBytes do
      bytes.set(half, block, java.lang.Float.floatToFloat16(java.lang.Float.float16ToFloat(bytes.get(half, block)) * factor))
    bytes
  }

  // 288 x 288 weights are 2,592 blocks of 32, a thread each: ten blocks of 256 threads and a short one.
  private val wide = 288
  private def fused(gpu: CudaBackend, stored: TensorInfo, scales: IArray[Float]): DevExperts =
    val gateUp = ExpertFixture.quantized("gate_up", IArray(scales.length, 2 * stored.shape(2), stored.shape(1)), GgmlType.Q8_0, 29)
    gpu.setup.expertStore.registerFused(gateUp, stored, 1, Some(scales))

  test("every accepted format's down matrix is written to the bytes of the processor's reference") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val scales = IArray(1f, -2f, 0.8f, 1e-3f)
    Using.resource(CudaBackend()) { gpu =>
      for tpe <- DownRewrite.Stored ++ DownRewrite.Hosted do
        val stored = ExpertFixture.quantized("down", IArray(scales.length, wide, wide), tpe, 30 + tpe.id)
        val matrix = if Set(GgmlType.Q4_1, GgmlType.Q5_1)(tpe) then centred(stored) else stored
        if tpe == GgmlType.F32 then
          // Values that are no number, first and later in a block, and one beyond float16's range.
          for (at, value) <- Seq(0L -> Float.NaN, 37L -> Float.NaN, 70L -> Float.PositiveInfinity, 100L -> 1e9f, 128L -> 1e-9f, 165L -> -0f) do
            matrix.data.set(ValueLayout.JAVA_FLOAT_UNALIGNED, 4 * at, value)
        val set = fused(gpu, matrix, scales)
        for (got, e) <- written(gpu, set, scales.indices)(gpu.setup.expertStore.deliver).zipWithIndex do
          assertEquals(got.mismatch(reference(matrix, e, scales(e))), -1L, clues(tpe, e))
    }
  }

  test("a scaled Q8_0 down matrix keeps signed levels and rounds only its block scales") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val q8 = GgmlType.Q8_0
    val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    val scales = Seq(0.5f, -1f, 1f, 1f, 65504f, 1f)
    val factors = IArray(-2f, 1.00048828125f, 1.00146484375f, Math.scalb(1f, -25), 1f, 0f)
    // Opposite ties round to even. Underflow rounds to zero. The upper endpoint is still representable.
    val expected = Seq(-1f, -1f, 1.001953125f, 0f, 65504f, 0f)
    val t = ExpertFixture.quantized("down", IArray(scales.size, 32, 32), q8, 9)
    val bytes = t.data.byteSize() / scales.size
    val wanted = scales.indices.map { e =>
      val stored = t.data.asSlice(e * bytes, bytes)
      for b <- 0L until bytes by q8.blockBytes.toLong do
        stored.set(half, b, java.lang.Float.floatToFloat16(scales(e)))
        stored.set(ValueLayout.JAVA_BYTE, b + 2, Byte.MinValue)
        stored.set(ValueLayout.JAVA_BYTE, b + 3, 37.toByte)
      val want = MemorySegment.ofArray(stored.toArray(ValueLayout.JAVA_BYTE))
      for b <- 0L until bytes by q8.blockBytes.toLong do want.set(half, b, java.lang.Float.floatToFloat16(expected(e)))
      want
    }
    Using.resource(CudaBackend()) { gpu =>
      for (got, e) <- written(gpu, fused(gpu, t, factors), scales.indices)(gpu.setup.expertStore.deliver).zipWithIndex do
        assertEquals(got.mismatch(wanted(e)), -1L, clues(e))
    }
  }

  test("Q8_0 down requantizes a block when twice its scale is outside the finite half range") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val q8 = GgmlType.Q8_0
    val scales = Seq(65504f, -65504f, Float.NaN, Float.PositiveInfinity)
    val t = ExpertFixture.quantized("down", IArray(scales.size, 32, 32), q8, 19)
    val at = q8.blockBytes.toLong
    val each = t.data.byteSize() / scales.size
    for (scale, e) <- scales.zipWithIndex do
      val block = t.data.asSlice(e * each + at, at)
      block.fill(0.toByte)
      block.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN), 0, java.lang.Float.floatToFloat16(scale))
      // The product overflows, but with small levels the block can still have a valid scale.
      block.set(ValueLayout.JAVA_BYTE, 2, (-31).toByte)
      block.set(ValueLayout.JAVA_BYTE, 3, 12.toByte)
    Using.resource(CudaBackend()) { gpu =>
      for (got, e) <- written(gpu, fused(gpu, t, IArray.fill(scales.size)(2f)), scales.indices)(gpu.setup.expertStore.deliver).zipWithIndex do
        assertEquals(got.asSlice(at, at).mismatch(rounded(t, e, 2f).asSlice(at, at)), -1L, clues(scales(e)))
    }
  }

  test("an expert's down matrix is written whichever way it comes to its slot") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val scales = IArray(1f, -2f, 0.8f, 0.75f)
    val stored = centred(ExpertFixture.quantized("down", IArray(scales.length, wide, wide), GgmlType.Q5_1, 30))
    val wanted = scales.indices.map(e => reference(stored, e, scales(e)))
    def right(got: Seq[MemorySegment], how: String) =
      for (matrix, e) <- got.zipWithIndex do assertEquals(matrix.mismatch(wanted(e)), -1L, clues(how, e))
    Using.resource(CudaBackend()) { gpu =>
      val set   = fused(gpu, stored, scales)
      val store = gpu.setup.expertStore
      right(written(gpu, set, scales.indices)(_.foreach(item => store.admit(set, item.expert, item.to))), "alone")
      Using.resource(ExpertTransfer(gpu.setup.driver, set.slotBytes, store.rewriter)) { transfer =>
        // Grants of a background copy end anywhere: within a matrix, or just before the end.
        def promoted(items: Seq[ExpertUploads.Item], grant: Long): Unit =
          for item <- items; at <- 0L until set.slotBytes by grant do
            transfer.copy(set, item.expert, item.to, at, grant.min(set.slotBytes - at))
        for grant <- Seq(set.slotBytes, set.downAt + 77L, set.slotBytes - 1L) do
          right(written(gpu, set, scales.indices)(promoted(_, grant)), s"in grants of $grant")
      }
      val pinned = mutable.ArrayBuffer.empty[MemorySegment]
      try
        set.pin { data =>
          pinned += gpu.setup.driver.allocPinned(data.byteSize()).copyFrom(data)
          pinned.last
        }
        assert(set.pieces(0).isDefined)
        right(written(gpu, set, scales.indices)(store.deliver), "straight from pinned memory")
      finally pinned.foreach(gpu.setup.driver.freePinned)
    }
  }

  test("two streams write down matrices at once without touching each other's") {
    assume(Fixtures.hasCuda, "no CUDA device")
    // As large as Gemma 4 26B's, so that the card is at one while the other comes.
    val stored = centred(ExpertFixture.quantized("down", IArray(2, 2048, 1024), GgmlType.Q5_1, 36))
    val scales = IArray(0.5f, 2f)
    val wanted = scales.indices.map(e => reference(stored, e, scales(e)))
    Using.resource(CudaBackend()) { gpu =>
      val set  = fused(gpu, stored, scales)
      val slot = gpu.setup.arena.alloc(set.slotBytes)
      val over = java.util.concurrent.atomic.AtomicBoolean(false)
      Using.resource(ExpertTransfer(gpu.setup.driver, set.slotBytes, gpu.setup.expertStore.rewriter)) { transfer =>
        transfer.prepare(set, 1, 0L, set.slotBytes)
        val background = Thread.ofPlatform().start { () =>
          while !over.get() do
            transfer.upload(slot, set.slotBytes)
            transfer.arrived(set, 1, slot)
        }
        try for i <- 0 until 100 do
          assertEquals(written(gpu, set, Seq(0))(gpu.setup.expertStore.deliver).head.mismatch(wanted(0)), -1L, clues(i))
        finally
          over.set(true)
          background.join()
      }
      assertEquals(read(gpu, slot + set.downAt, set.downBytes).mismatch(wanted(1)), -1L)
    }
  }

  test("the trial of grouped batches multiplies matrices that the card has written anew") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val scales = IArray.tabulate(8)(e => 0.5f + e / 8f)
    val stored = centred(ExpertFixture.quantized("down", IArray(scales.length, wide, wide), GgmlType.Q5_1, 34))
    Using.resource(CudaBackend()) { gpu =>
      val setup  = gpu.setup
      val set    = fused(gpu, stored, scales)
      val seen   = mutable.Map.empty[Int, Long]
      val trials = ExpertBatchTrials(setup.driver, setup.arena, Trials(setup.driver, setup.kernels, None), None, throttled = false)
      trials.calibrate(Seq(set), scallama.backend.MeasureMode.AsKept, _ => false, setup.expertStore.deliver) { (sample, _) =>
        for (e, at) <- sample.places if !seen.contains(e) do
          seen(e) = read(gpu, at + set.downAt, set.downBytes).mismatch(reference(stored, e, scales(e)))
      }
      assert(seen.nonEmpty && seen.values.forall(_ == -1L), clues(seen))
    }
  }

  test("experts are pinned from the load on, once the trials have ended and before the slots are filled") {
    assume(Fixtures.hasCuda, "no CUDA device")
    // The start of a pool: what is brought, and when the pinning may begin.
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        // Where all experts have a place, misses are prepared too: a conversation may borrow places later.
        for held <- Seq(3, count) do
          val set   = DevExperts(0, gateUp, gateUp, ExpertFixture.quantized("down", down.shape, GgmlType.Q8_0, 35), used, fused = true)
          val tier  = ExpertTier(Vector(set), held, memory, None)
          val steps = mutable.ArrayBuffer.empty[Seq[DevPtr]]
          var before = 0
          val rewriter = DownRewriter(driver, memory, fail("nothing is written anew"))
          Using.resource(HybridExperts(driver, rewriter, Seq(tier), None, () => 0L, None, None, memory.alloc(8L * count))) { hybrid =>
            hybrid.prepare(false, items => steps += items.map(_.to), _ => ()) { before = steps.size }
          }
          assert(before > 0, clues(held, "no upload was timed before"))
          assertEquals(steps.drop(before).toSeq, Seq(Seq.tabulate(held)(tier.at)))
      finally memory.release()
    }
    // A backend that is not asked to serve yet pins them all the same.
    val room = scallama.backend.HostMemory.besidesCache.zip(scallama.backend.HostMemory.total)
    assume(room.exists((now, all) => now > all / 8 + (1L << 30)), "the host has no memory to spare")
    gemma4MoeFile(GgmlType.Q4_K, GgmlType.Q5_1, scaledDown = true) { file =>
      val slots = Some(6L * (gateUp.data.byteSize() + GgmlType.Q8_0.byteSize(down.elems)) / count)
      Using.resource(CudaBackend(expertCacheBytes = slots, expertFiles = Seq(file))) { gpu =>
        val set = gpu.fusedExperts(gateUp, down, used, Some(factors))
        gpu.prefetch(0L)
        val limit = 20.seconds.fromNow
        while !set.isPinned && limit.hasTimeLeft() do Thread.sleep(1)
        assert(set.isPinned)
      }
    }
  }

  test("the table of where a layer's experts are is written again once they have other places") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      try
        val set  = DevExperts(0, gateUp, gateUp, ExpertFixture.quantized("down", down.shape, GgmlType.Q8_0, 35), used, fused = true)
        val tier = ExpertTier(Vector(set), count, memory, None)
        val rewriter = DownRewriter(driver, memory, fail("nothing is written anew"))
        Using.resource(HybridExperts(driver, rewriter, Seq(tier), None, () => 0L, None, None, memory.alloc(8L * count))) { hybrid =>
          def written =
            val halves = new Array[Int](2 * count)
            driver.download(hybrid.table(set).get, halves)
            halves.toSeq.grouped(2).map(two => (two(0) & 0xffffffffL) | two(1).toLong << 32).toSeq
          def places = (0 until count).map(tier.find(set, _).get.address)
          tier.heat.fill(0 until count)(_ => ())
          assertEquals(written, places)
          // As when a conversation borrows two slots and gives them back: each expert comes to the other's place.
          tier.heat.retire(Set(0, 1))((_, _) => ())
          assertEquals(hybrid.table(set), None)
          Seq(1, 0).foreach(tier.heat.widen)
          tier.heat.fill(0 until count)(_ => ())
          assertEquals(tier.find(set, 0), Some(tier.at(1)))
          assertEquals(written, places)
        }
      finally memory.release()
    }
  }

  test("a backend that begins to serve pins its file's experts, and counts those on the card as read no more") {
    assume(Fixtures.hasCuda, "no CUDA device")
    import scallama.backend.HostMemory
    assume(HostMemory.besidesCache.zip(HostMemory.total).exists((now, all) => now > all / 8 + (1L << 30)), "the host has no memory to spare")
    gemma4MoeFile(GgmlType.Q4_K, GgmlType.Q5_1, scaledDown = true) { file =>
      val cap = 6L * (gateUp.data.byteSize() + GgmlType.Q8_0.byteSize(down.elems)) / count
      Using.resource(CudaBackend(expertCacheBytes = Some(cap), expertFiles = Seq(file))) { gpu =>
        val store = gpu.setup.expertStore
        val set   = gpu.fusedExperts(file.tensor("blk.0.ffn_gate_up_exps.weight"), file.tensor("blk.0.ffn_down_exps.weight"), used, Some(factors))
        gpu.prefetch(0L)
        assert(store.prepareServing())
        // Where the driver locks a file's pages, it waits for this.
        val limit = 20.seconds.fromNow
        while HostMemory.read.isEmpty && limit.hasTimeLeft() do Thread.sleep(1)
        assert(set.isPinned && HostMemory.read.isDefined)
        // What would be read of the file if none were pinned: all but what the card holds.
        store.pinning.get().get.host.reading(Some(0L))
        assertEquals(HostMemory.read, Some(file.byteSize - cap))
      }
    }
  }

  test("a layer of every format that 0.2.0 wrote anew is still taken") {
    // F8_E4M3 is newer, and the reader takes it for the n-gram table alone.
    for tpe <- GgmlType.values if tpe != GgmlType.F8_E4M3 do
      val down = ExpertFixture.quantized("down", IArray(2, 256, 256), tpe, 300 + tpe.id)
      val rewritten = DownRewrite(down, Some(IArray(1f, 1f)))
      assertEquals(rewritten.tensor.tpe, GgmlType.Q8_0, clues(tpe))
      assertEquals(rewritten.onCard, DownRewrite.Stored.contains(tpe), clues(tpe))
  }
