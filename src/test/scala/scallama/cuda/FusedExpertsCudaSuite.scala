package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import scala.collection.mutable
import scala.concurrent.duration.*
import scala.util.Using
import scallama.{ExpertFixture, Fixtures, MadeUpGguf, dot}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, Backend, CpuBackend}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.model.{Architecture, DenseRequest, ModelConfig}

/** Gemma 4 26B's experts on the card: gate and up in one Q4_K tensor, the down matrices in
  * Q5_1, which the card's kernels do not read, each with a factor of what it puts out. The card
  * takes every expert's down matrix written anew as Q8_0 with its factor in it
  * (`RewrittenDown`) and is held to the processor, which reads them as stored. The rounding
  * of that rewrite is tested in `model.Gemma4ExpertsSuite`.
  */
class FusedExpertsCudaSuite extends munit.FunSuite:
  // The first backend on a card compiles its kernels.
  override val munitTimeout = 15.minutes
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

  /** What `b` puts out, and the bytes of its expert pool and of one slot where it has a pool. */
  private def run(b: Backend, rows: Int, scales: Option[IArray[Float]]): (Array[Float], Option[(Long, Long)]) =
    val set = b.fusedExperts(gateUp, down, used, scales)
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
      val (expected, _) = Using.resource(CpuBackend())(run(_, rows, Some(factors)))
      val (got, pool) = Using.resource(CudaBackend(expertCacheBytes = bytes))(run(_, rows, Some(factors)))
      val (unscaled, _) = Using.resource(CpuBackend())(run(_, rows, None))
      for n <- slots; (cached, slot) <- pool do assertEquals(cached, n * slot, s"a pool of $n slots of $slot bytes")
      assert(slots.isEmpty || pool.isDefined, "the card made no pool")
      assert(Fixtures.relativeError(got, expected) < 2e-2, clues(Fixtures.relativeError(got, expected)))
      assert(Fixtures.relativeError(unscaled, expected) > 0.1, "the factors make no difference here: the test tells nothing")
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
    // nonzero weights on columns 1..31. RewrittenDown preserves the exact zero in column 0.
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
            val buf = memory.alloc(experts * 16L)
            val longs = Array.tabulate(experts * 2) { i =>
              val e = i / 2
              if i % 2 == 0 then bases(e)
              else (e * nPerExpert).toLong | (nPerExpert.toLong << 32)
            }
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

  test("Q5_1 misses assemble the original bytes without allocating, even across tile boundaries") {
    val fused = ExpertFixture.quantized("gate_up", IArray(count, 160, 64), GgmlType.Q8_0, 21)
    val stored = centred(ExpertFixture.quantized("down", IArray(count, 64, 80), GgmlType.Q5_1, 22))
    val set = DevExperts(0, fused, fused, stored, used, fused = true, downScale = Some(factors))
    val bytes = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](set.downBytes.toInt))
    val reference = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](set.downBytes.toInt))
    val values = new Array[Float](64 * 80)
    def misses(): Unit = scallama.loop(8)(e => set.copyTo(e, set.downAt, bytes))
    val bean = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
    val allocated = Using.resource(java.util.concurrent.Executors.newSingleThreadExecutor()) { worker =>
      worker.submit(() => {
        require(bean.isThreadAllocatedMemoryEnabled)
        scallama.loop(12)(_ => misses())
        Seq.fill(5) {
          val before = bean.getCurrentThreadAllocatedBytes
          misses()
          bean.getCurrentThreadAllocatedBytes - before
        }.min
      }).get()
    }
    for e <- 0 until 4 do
      Dequant.range(stored, e.toLong * values.length, values.length, values, 0)
      scallama.gguf.Recode.eightBit(values, factors(e), reference)
      for start <- 0L until set.downBytes by 4353L do
        set.copyTo(e, set.downAt + start, bytes.asSlice(start, (set.downBytes - start).min(4353L)))
      assertEquals(bytes.mismatch(reference), -1L)
    assertEquals(allocated, 0L)
  }

  test("a scaled Q8_0 down matrix keeps signed levels and rounds only its block scales") {
    val q8 = GgmlType.Q8_0
    val half = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN)
    val scales = Seq(0.5f, -1f, 1f, 1f, 65504f, 1f)
    val factors = IArray(-2f, 1.00048828125f, 1.00146484375f, Math.scalb(1f, -25), 1f, 0f)
    // Opposite ties round to even. Underflow rounds to zero. The upper endpoint is still representable.
    val expected = Seq(-1f, -1f, 1.001953125f, 0f, 65504f, 0f)
    val t = ExpertFixture.quantized("down", IArray(scales.size, 32, 32), q8, 9)
    val set = DevExperts(0, t, t, t, 1, downScale = Some(factors))
    val actual = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](set.downBytes.toInt))
    for e <- scales.indices do
      val stored = t.data.asSlice(e * set.downBytes, set.downBytes)
      for b <- 0L until set.downBytes by q8.blockBytes.toLong do
        stored.set(half, b, java.lang.Float.floatToFloat16(scales(e)))
        stored.set(ValueLayout.JAVA_BYTE, b + 2, Byte.MinValue)
        stored.set(ValueLayout.JAVA_BYTE, b + 3, 37.toByte)
      val wanted = java.lang.foreign.MemorySegment.ofArray(stored.toArray(ValueLayout.JAVA_BYTE))
      for b <- 0L until set.downBytes by q8.blockBytes.toLong do
        wanted.set(half, b, java.lang.Float.floatToFloat16(expected(e)))
      for start <- 0L until set.downBytes by 35L do
        set.copyTo(e, set.downAt + start, actual.asSlice(start, (set.downBytes - start).min(35L)))
      assertEquals(actual.mismatch(wanted), -1L, clues(e))
  }

  for scale <- Seq(65504f, -65504f, Float.NaN, Float.PositiveInfinity) do
    test(s"Q8_0 down requantizes a block when twice $scale is outside the finite half range") {
      val q8 = GgmlType.Q8_0
      val t = ExpertFixture.quantized("down", IArray(1, 32, 32), q8, 19)
      val set = DevExperts(0, t, t, t, 1, downScale = Some(IArray(2f)))
      val at = q8.blockBytes.toLong
      val block = t.data.asSlice(at, at)
      block.fill(0.toByte)
      block.set(ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(java.nio.ByteOrder.LITTLE_ENDIAN), 0, java.lang.Float.floatToFloat16(scale))
      // The product overflows, but with small levels the block can still have a valid scale.
      block.set(ValueLayout.JAVA_BYTE, 2, (-31).toByte)
      block.set(ValueLayout.JAVA_BYTE, 3, 12.toByte)
      val values = new Array[Float](32)
      Dequant.range(t, 32L, 32, values, 0)
      val actual = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](q8.blockBytes))
      val expected = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](q8.blockBytes))
      scallama.gguf.Recode.eightBit(values, 2f, expected)
      set.copyTo(0, set.downAt + at, actual)
      assertEquals(actual.mismatch(expected), -1L)
    }

  test("all assembly workers rewrite disjoint tiles including a short last tile without allocating") {
    val n = 288
    val fused = ExpertFixture.quantized("gate_up", IArray(4, 2 * n, n), GgmlType.Q8_0, 29)
    val stored = centred(ExpertFixture.quantized("down", IArray(4, n, n), GgmlType.Q5_1, 30))
    val scales = IArray(1f, -2f, 0.8f, 0.75f)
    Using.resource(scallama.cpu.ExpertTeam(3)) { team =>
      val set = DevExperts(0, fused, fused, stored, 1, fused = true, downScale = Some(scales), assembly = Some(team))
      val slot = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](set.slotBytes.toInt))
      val expected = java.lang.foreign.MemorySegment.ofArray(new Array[Byte](set.downBytes.toInt))
      val values = new Array[Float](n * n)
      Dequant.range(stored, 3L * values.length, values.length, values, 0)
      scallama.gguf.Recode.eightBit(values, scales(3), expected)
      val ids = new Array[Long](team.size)
      team.run(i => ids(i) = Thread.currentThread().threadId())
      val bean = java.lang.management.ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
      def misses(): Unit = scallama.loop(8)(i => set.copyTo(i % 4, 0L, slot))
      scallama.loop(12)(_ => misses())
      val start = ids.map(id => bean.getThreadCpuTime(id))
      val allocated = Seq.fill(5) {
        val before = ids.map(id => bean.getThreadAllocatedBytes(id))
        val caller = bean.getCurrentThreadAllocatedBytes
        misses()
        val used = bean.getCurrentThreadAllocatedBytes - caller
        used + ids.indices.map(i => bean.getThreadAllocatedBytes(ids(i)) - before(i)).sum
      }.min
      val active = ids.indices.count(i => bean.getThreadCpuTime(ids(i)) > start(i))
      assertEquals((active, allocated, slot.asSlice(set.downAt, set.downBytes).mismatch(expected)), (team.size, 0L, -1L))
      // Calibration can supply a thread-confined destination, even for a whole slot.
      Using.resource(Arena.ofConfined()) { arena =>
        val confined = arena.allocate(set.slotBytes)
        set.copyTo(3, 0L, confined)
        assertEquals(confined.asSlice(set.downAt, set.downBytes).mismatch(expected), -1L)
      }
    }
  }
