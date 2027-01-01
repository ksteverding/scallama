package scallama.model

import java.lang.foreign.Arena
import java.util.concurrent.atomic.LongAdder
import scala.io.Source
import scala.util.{Random, Using}
import scallama.{CardSuite, ExpertFixture, Fixtures, PredictionDifference}
import scallama.MadeUpGguf.{Meta, Tensor, withFile}
import scallama.backend.{Backend, CpuBackend, ExpertGating, ExpertRouting, KvCacheType, KvLayout, StartProgress, Routes, Routing, Span, SquaredExperts}
import scallama.cuda.CudaBackend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}

/** Independent reference, tiny model and CUDA parity checks for Nemotron-H latent MoE
  * (Nemotron 3 Super, 3.5 Super VL and 3 Ultra).
  */
class LightningLatentSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private val prefix = "nemotron_h_moe."
  private val tokens = Array(1, 7, 11, 23, 5, 41, 13, 7)
  private val prompt = Input.tokens(tokens)

  private def floats(v: ujson.Value): Array[Float] = v.arr.iterator.map(_.num.toFloat).toArray
  private def doubles(v: ujson.Value): Array[Double] = v.arr.iterator.map(_.num).toArray

  private def checkClose(actual: Array[Float], expected: Array[Double], label: String, rel: Double = 1e-6, abs: Double = 1e-6): Unit =
    assertEquals(actual.length, expected.length, label)
    for i <- actual.indices do
      val tol = Math.max(abs, Math.abs(expected(i)) * rel)
      assertEqualsDouble(actual(i).toDouble, expected(i), tol, clues(label, i, actual(i), expected(i)))

  /** Compares row-major `rows × width` float32 outputs against the float64 reference using each
    * row's L-infinity scale, because uncapped squared-ReLU experts can sum large opposite terms
    * whose float32 rounding scales with the row magnitude rather than the cancelled entry.
    */
  private def checkMatrix(actual: Array[Float], expected: Array[Double], width: Int, label: String,
      rel: Double = 2e-6, abs: Double = 1e-6): Unit =
    assertEquals(actual.length, expected.length, label)
    assertEquals(actual.length % width, 0, label)
    val rows = actual.length / width
    for r <- 0 until rows do
      val rowScale = (0 until width).iterator.map(c => Math.abs(expected(r * width + c))).max
      val tol = Math.max(abs, rowScale * rel)
      for c <- 0 until width do
        val i = r * width + c
        assertEqualsDouble(actual(i).toDouble, expected(i), tol, clues(label, r, c, actual(i), expected(i), rowScale))

  private def maxDiff(a: Array[Float], b: Array[Float]): Float =
    assertEquals(a.length, b.length)
    a.indices.iterator.map(i => Math.abs(a(i) - b(i))).max

  private def checkRows(actual: IndexedSeq[Array[Float]], expected: IndexedSeq[Array[Float]], label: String, tol: Float = 2e-5f): Unit =
    assertEquals(actual.length, expected.length, label)
    for i <- actual.indices do
      val err = maxDiff(actual(i), expected(i))
      assert(err <= tol, s"$label row $i max abs diff $err")

  private def baseMetadata(layers: Int, kv: Seq[Int], ffn: Seq[Int], dim: Int, latent: Int,
      hidden: Int, shared: Int, count: Int, used: Int, scale: Float, eps: Float): Seq[(String, Meta)] =
    Seq(
      "general.architecture" -> Meta.Str("nemotron_h_moe"),
      prefix + "block_count" -> Meta.Num(layers),
      prefix + "context_length" -> Meta.Num(256),
      prefix + "embedding_length" -> Meta.Num(dim),
      prefix + "vocab_size" -> Meta.Num(64),
      prefix + "feed_forward_length" -> Meta.Ints(ffn),
      prefix + "attention.head_count" -> Meta.Num(4),
      prefix + "attention.head_count_kv" -> Meta.Ints(kv),
      prefix + "attention.key_length" -> Meta.Num(8),
      prefix + "attention.value_length" -> Meta.Num(8),
      prefix + "attention.layer_norm_rms_epsilon" -> Meta.Real(eps),
      prefix + "attention.layer_norm_epsilon" -> Meta.Real(eps),
      prefix + "rope.dimension_count" -> Meta.Num(6),
      prefix + "rope.freq_base" -> Meta.Real(10000f),
      prefix + "rope.scaling.finetuned" -> Meta.Bool(false),
      prefix + "ssm.conv_kernel" -> Meta.Num(4),
      prefix + "ssm.state_size" -> Meta.Num(8),
      prefix + "ssm.group_count" -> Meta.Num(4),
      prefix + "ssm.inner_size" -> Meta.Num(32),
      prefix + "ssm.time_step_rank" -> Meta.Num(8),
      prefix + "moe_latent_size" -> Meta.Num(latent),
      prefix + "expert_count" -> Meta.Num(count),
      prefix + "expert_used_count" -> Meta.Num(used),
      prefix + "expert_shared_count" -> Meta.Num(1),
      prefix + "expert_group_count" -> Meta.Num(1),
      prefix + "expert_group_used_count" -> Meta.Num(1),
      prefix + "expert_feed_forward_length" -> Meta.Num(hidden),
      prefix + "expert_shared_feed_forward_length" -> Meta.Num(shared),
      prefix + "expert_weights_norm" -> Meta.Bool(true),
      prefix + "expert_weights_scale" -> Meta.Real(scale),
    )

  private def uniform(rng: Random, n: Int, bound: Float): Seq[Float] =
    Vector.fill(n)(((rng.nextDouble() * 2.0 - 1.0) * bound).toFloat)

  private def mambaTensors(l: Int, dim: Int, rng: Random): Seq[Tensor] = Seq(
    Tensor(s"blk.$l.attn_norm.weight", Seq(dim), f32 = Vector.fill(dim)(0.8f + rng.nextFloat() * 0.4f)),
    Tensor(s"blk.$l.ssm_in.weight", Seq(136, dim), f32 = uniform(rng, 136 * dim, 0.25f)),
    Tensor(s"blk.$l.ssm_conv1d.weight", Seq(96, 4), f32 = uniform(rng, 96 * 4, 0.3f)),
    Tensor(s"blk.$l.ssm_conv1d.bias", Seq(96), f32 = uniform(rng, 96, 0.1f)),
    Tensor(s"blk.$l.ssm_dt.bias", Seq(8), f32 = uniform(rng, 8, 0.2f)),
    Tensor(s"blk.$l.ssm_a", Seq(8, 1), f32 = Vector.fill(8)(-0.1f - rng.nextFloat() * 0.5f)),
    Tensor(s"blk.$l.ssm_d", Seq(8, 1), f32 = uniform(rng, 8, 0.5f)),
    Tensor(s"blk.$l.ssm_norm.weight", Seq(4, 8), f32 = Vector.fill(32)(0.8f + rng.nextFloat() * 0.4f)),
    Tensor(s"blk.$l.ssm_out.weight", Seq(dim, 32), f32 = uniform(rng, dim * 32, 0.25f)),
  )

  private def attentionTensors(l: Int, dim: Int, rng: Random): Seq[Tensor] = Seq(
    Tensor(s"blk.$l.attn_norm.weight", Seq(dim), f32 = Vector.fill(dim)(0.8f + rng.nextFloat() * 0.4f)),
    Tensor(s"blk.$l.attn_q.weight", Seq(32, dim), f32 = uniform(rng, 32 * dim, 0.25f)),
    Tensor(s"blk.$l.attn_k.weight", Seq(16, dim), f32 = uniform(rng, 16 * dim, 0.25f)),
    Tensor(s"blk.$l.attn_v.weight", Seq(16, dim), f32 = uniform(rng, 16 * dim, 0.25f)),
    Tensor(s"blk.$l.attn_output.weight", Seq(dim, 32), f32 = uniform(rng, dim * 32, 0.25f)),
  )

  /** Build a minimal 3-block GGUF whose block 2 holds the exact reference latent expert block. */
  private def withReferenceBlock[A](run: (GgufFile, ujson.Value) => A): A =
    val ref = Using.resource(Source.fromResource("nemotron-h/latent_block.json"))(s => ujson.read(s.mkString))
    val cfg = ref("config")
    val (dim, latent, hidden, shared) = (cfg("dim").num.toInt, cfg("latent").num.toInt, cfg("hidden").num.toInt, cfg("shared").num.toInt)
    val (count, used, scale, eps) = (cfg("count").num.toInt, cfg("used").num.toInt, cfg("scale").num.toFloat, cfg("eps").num.toFloat)
    val w = ref("weights")
    val rng = new Random(19)
    val globals = Seq(
      Tensor("token_embd.weight", Seq(64, dim), f32 = uniform(rng, 64 * dim, 0.2f)),
      Tensor("output_norm.weight", Seq(dim), f32 = Vector.fill(dim)(1f)),
      Tensor("output.weight", Seq(64, dim), f32 = uniform(rng, 64 * dim, 0.2f)),
    )
    val block2 = Seq(
      Tensor("blk.2.attn_norm.weight", Seq(dim), f32 = floats(w("attn_norm")).toSeq),
      Tensor("blk.2.ffn_gate_inp.weight", Seq(count, dim), f32 = floats(w("router")).toSeq),
      Tensor("blk.2.exp_probs_b.bias", Seq(count), f32 = floats(w("exp_probs_b")).toSeq),
      Tensor("blk.2.ffn_latent_down.weight", Seq(latent, dim), f32 = floats(w("ffn_latent_down")).toSeq),
      Tensor("blk.2.ffn_latent_up.weight", Seq(dim, latent), f32 = floats(w("ffn_latent_up")).toSeq),
      Tensor("blk.2.ffn_up_exps.weight", Seq(count, hidden, latent), f32 = floats(w("ffn_up_exps")).toSeq),
      Tensor("blk.2.ffn_down_exps.weight", Seq(count, latent, hidden), f32 = floats(w("ffn_down_exps")).toSeq),
      Tensor("blk.2.ffn_up_shexp.weight", Seq(shared, dim), f32 = floats(w("ffn_up_shexp")).toSeq),
      Tensor("blk.2.ffn_down_shexp.weight", Seq(dim, shared), f32 = floats(w("ffn_down_shexp")).toSeq),
    )
    val meta = baseMetadata(3, Seq(0, 2, 0), Seq(0, 0, hidden), dim, latent, hidden, shared, count, used, scale, eps)
    withFile(meta, globals ++ mambaTensors(0, dim, rng) ++ attentionTensors(1, dim, rng) ++ block2)(run(_, ref))

  /** Build a 7-block tiny latent-expert Nemotron model (Mamba, Experts, Mamba, Experts, Mamba, Attention, Experts). */
  private def withTinyLatent[A](scale: Float = 5f, compressGain: Float = 1f, expandGain: Float = 1f)(run: GgufFile => A): A =
    val (dim, latent, hidden, shared, count, used) = (24, 12, 16, 20, 10, 4)
    val rng = new Random(42)
    val globals = Seq(
      Tensor("token_embd.weight", Seq(64, dim), f32 = uniform(rng, 64 * dim, 0.4f)),
      Tensor("output_norm.weight", Seq(dim), f32 = Vector.fill(dim)(0.9f + rng.nextFloat() * 0.2f)),
      Tensor("output.weight", Seq(64, dim), f32 = uniform(rng, 64 * dim, 0.3f)),
    )
    def expertTensors(l: Int): Seq[Tensor] = Seq(
      Tensor(s"blk.$l.attn_norm.weight", Seq(dim), f32 = Vector.fill(dim)(0.8f + rng.nextFloat() * 0.4f)),
      Tensor(s"blk.$l.ffn_gate_inp.weight", Seq(count, dim), f32 = uniform(rng, count * dim, 0.4f)),
      Tensor(s"blk.$l.exp_probs_b.bias", Seq(count), f32 = uniform(rng, count, 0.4f)),
      Tensor(s"blk.$l.ffn_latent_down.weight", Seq(latent, dim), f32 = uniform(rng, latent * dim, 0.35f).map(_ * compressGain)),
      Tensor(s"blk.$l.ffn_latent_up.weight", Seq(dim, latent), f32 = uniform(rng, dim * latent, 0.35f).map(_ * expandGain)),
      Tensor(s"blk.$l.ffn_up_exps.weight", Seq(count, hidden, latent), f32 = uniform(rng, count * hidden * latent, 0.45f)),
      Tensor(s"blk.$l.ffn_down_exps.weight", Seq(count, latent, hidden), f32 = uniform(rng, count * latent * hidden, 0.3f)),
      Tensor(s"blk.$l.ffn_up_shexp.weight", Seq(shared, dim), f32 = uniform(rng, shared * dim, 0.3f)),
      Tensor(s"blk.$l.ffn_down_shexp.weight", Seq(dim, shared), f32 = uniform(rng, dim * shared, 0.25f)),
    )
    val blocks = mambaTensors(0, dim, rng) ++ expertTensors(1) ++ mambaTensors(2, dim, rng) ++ expertTensors(3) ++
      mambaTensors(4, dim, rng) ++ attentionTensors(5, dim, rng) ++ expertTensors(6)
    val meta = baseMetadata(7, Seq(0, 0, 0, 0, 0, 2, 0), Seq(0, hidden, 0, hidden, 0, 0, hidden),
      dim, latent, hidden, shared, count, used, scale, 1e-5f)
    withFile(meta, globals ++ blocks)(run)

  test("the processor latent expert block agrees with the independent double-precision numpy reference") {
    withReferenceBlock { (file, ref) =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.lightning.get.latent, Some(12))
      assertEquals(config.experts, Some(ExpertShape(10, 4, 16)))
      assertEquals(config.sharedExpertWidth, Some(20))
      assertEquals(config.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 5f))

      val rows = ref("config")("rows").num.toInt
      val input = floats(ref("input"))
      val expected = ref("expected")

      final class Recording extends CpuBackend:
        var recorded: Option[Routes] = None
        var latentIn: Array[Float] = Array.emptyFloatArray
        var latentOut: Array[Float] = Array.emptyFloatArray
        override private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, choice: TensorInfo, used: Int,
            routing: ExpertRouting): SquaredExperts[Buf, Weight] =
          val run = super.squaredExperts(up, down, choice, used, routing)
          val bias = Some(IArray.unsafeFromArray(weight(choice).data))
          (x, by, router, n, out) =>
            val logits = new Array[Float](n * up.shape(0))
            matmul(by, n)(router -> logits)
            recorded = Some(Routing.select(logits, n, up.shape(0), used, routing, bias))
            latentIn = x.take(n * up.cols)
            run(x, by, router, n, out)
            latentOut = out.take(n * up.cols)

      Using.resource(new Recording) { cpu =>
        val weights = Weights[cpu.type](cpu, file, config)
        val stack = Layers[cpu.type](weights, config, rows)
        val cache = cpu.kvCache(KvLayout.dense(rows, config.kvWidths.toIndexedSeq))
        val memory = cpu.memory(1, config.memory.get)
        val x = input.clone()
        val run = stack.Run(cache, Some(memory), Span(0, rows, 0), None)
        stack(2, x, rows, Seq(run))

        val routes = cpu.recorded.getOrElse(fail("squaredExperts was not called"))
        val latent = config.lightning.get.latent.get
        assertEquals(routes.experts.toSeq, expected("routes").arr.map(_.num.toInt).toSeq)
        checkClose(routes.weights, doubles(expected("weights")), "routing weights")
        checkMatrix(cpu.latentIn, doubles(expected("latent_in")), latent, "latent_in")
        checkMatrix(cpu.latentOut, doubles(expected("experts_out")), latent, "latent experts_out")
        checkMatrix(x, doubles(expected("residual_out")), config.dim, "block residual_out")
      }
    }
  }

  test("a tiny latent Nemotron model agrees across one pass, several passes, every split, token by token and mapped CPU") {
    withTinyLatent() { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.lightning.get.latent, Some(12))
      assertEquals(config.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 5f))

      val onePass = Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = tokens.length)
        val whole = Using.resource(model.newSession(64))(_.evalEach(tokens).map(_.clone()))
        assert(whole.forall(_.forall(_.isFinite)))
        for split <- 1 until tokens.length do
          Using.resource(model.newSession(64)) { s =>
            checkRows(s.evalEach(tokens.take(split)), whole.take(split), s"split $split prefix")
            checkRows(s.evalEach(tokens.drop(split)), whole.drop(split), s"split $split tail")
          }
        Using.resource(model.newSession(64)) { s =>
          for i <- prompt.indices do
            assert(maxDiff(s.eval(Array(prompt(i))), whole(i)) <= 2e-5f, s"token $i")
        }
        whole
      }
      // Several passes via small maxBatch, interleaved sequences, and fork.
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 3)
        Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), onePass, "maxBatch = 3"))
        Using.resources(model.newSession(64), model.newSession(64), model.newSession(64)) { (source, other, fork) =>
          assert(maxDiff(source.eval(prompt.take(3)), onePass(2)) <= 2e-5f)
          source.mark()
          val pair = model.evalTogether(Seq(other -> prompt.take(5), source -> prompt.drop(3)))
          assert(maxDiff(pair(0), onePass(4)) <= 2e-5f)
          assert(maxDiff(pair(1), onePass(7)) <= 2e-5f)
          assertEquals(Fork(model)(source, fork, prompt, 3), 3)
          assertEquals(source.truncate(5), 3)
          for s <- Seq(source, fork) do checkRows(s.evalEach(tokens.drop(3)), onePass.drop(3), "forked")
        }
      }
      // Mapped processor backend.
      Using.resource(CpuBackend.forModel(Architecture.NemotronHMoe, file.tensors.values, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 3)
        Using.resource(model.newSession(64))(s => checkRows(s.evalEach(tokens), onePass, "mapped CPU"))
      }

      // Negative controls: altering either latent projection or the routing scale changes logits.
      def differs(scale: Float = 5f, compressGain: Float = 1f, expandGain: Float = 1f) =
        val altered = withTinyLatent(scale, compressGain, expandGain) { alt =>
          Using.resource(CpuBackend()) { cpu =>
            Using.resource(Transformer(cpu, alt, maxBatch = tokens.length).newSession(64))(_.evalEach(tokens).map(_.clone()))
          }
        }
        onePass.zip(altered).map(maxDiff).max
      val diffScale = differs(scale = 2.5f)
      val diffDown = differs(compressGain = 0.5f)
      val diffUp = differs(expandGain = 0.5f)
      assert(diffScale > 1e-2f && diffDown > 1e-2f && diffUp > 1e-2f, clues(diffScale, diffDown, diffUp))

      // Memory plan matches actual allocations of Transformer to the exact byte.
      val batch = 8
      val need = DeviceNeeds(file, None, config, batch, 64, _ * 2L)
      final class Counting extends CpuBackend():
        val weights = LongAdder()
        val scratch = LongAdder()
        override def alloc(elems: Int): Buf = { scratch.add(4L * elems); Array.emptyFloatArray }
        override def weight(t: TensorInfo): Weight = { weights.add(t.data.byteSize()); CpuBackend.Matrix.mapped(t) }
      Using.resource(new Counting) { counting =>
        val _ = Transformer(counting, file, maxBatch = batch)
        assertEquals(counting.weights.sum(), need.weights)
        assertEquals(counting.scratch.sum(), need.scratch)
      }
      val withoutLatent = DeviceNeeds(file, None, config.copy(lightning = config.lightning.map(_.copy(latent = None))), batch, 64, _ * 2L)
      assertEquals(need.scratch - withoutLatent.scratch, 4L * batch * 2 * config.lightning.get.latent.get)
    }
  }

  test("CUDA agrees with the processor and numpy reference on the latent expert block") {
    assume(Fixtures.hasCuda, "needs CUDA")
    withReferenceBlock { (file, ref) =>
      val config = ModelConfig.fromGguf(file)
      val rows = ref("config")("rows").num.toInt
      val input = floats(ref("input"))
      val expected = doubles(ref("expected")("residual_out"))
      for exact <- Seq(true, false) do
        val request = DenseRequest(file, config, rows, positions = 32, slots = 1)
        Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native)) { gpu =>
          val weights = Weights[gpu.type](gpu, file, config)
          val stack = Layers[gpu.type](weights, config, rows)
          gpu.prefetchAtLoad(0L): Unit
          val cache = gpu.kvCache(KvLayout.dense(rows, config.kvWidths.toIndexedSeq))
          val memory = gpu.memory(1, config.memory.get)
          try
            val x = gpu.alloc(input.length)
            gpu.write(x, input, input.length)
            val run = stack.Run(cache, Some(memory), Span(0, rows, 0), None)
            gpu.expertPass(false)(stack(2, x, rows, Seq(run)))
            val out = new Array[Float](input.length)
            gpu.read(x, 0, out)
            checkMatrix(out, expected, config.dim, s"CUDA exact=$exact",
              rel = if exact then 5e-6 else 2e-3, abs = if exact then 1e-5 else 2e-3)
          finally
            gpu.releaseMemory(memory)
            gpu.releaseKv(cache)
        }
    }
  }

  test("CUDA agrees with the processor on the tiny latent model across modes and partial pools") {
    assume(Fixtures.hasCuda, "needs CUDA")
    withTinyLatent() { file =>
      val config = ModelConfig.fromGguf(file)
      val expected = Using.resource(CpuBackend()) { cpu =>
        Using.resource(Transformer(cpu, file, maxBatch = tokens.length).newSession(64))(_.evalEach(tokens).map(_.clone()))
      }
      val total = file.tensors.valuesIterator.filter(_.name.endsWith("_exps.weight")).map(_.data.byteSize()).sum
      for exact <- Seq(true, false); half <- Seq(false, true) do
        val cap = if half then total / 2 else total
        val request = DenseRequest(file, config, 3, positions = 64, slots = 1)
        Using.resource(CudaBackend(exact = exact, dense = Some(request), kvCacheType = KvCacheType.Native,
            expertCacheBytes = Some(cap), expertsBy = Some(""))) { gpu =>
          val model = Transformer(gpu, file, maxBatch = 3, longPasses = Some(true), positions = 64)
          gpu.prefetchAtLoad(0L): Unit
          def verify(got: IndexedSeq[Array[Float]], label: String): Unit =
            assertEquals(got.size, expected.size, label)
            for i <- got.indices do
              val diff = PredictionDifference(expected(i), got(i))
              assert(diff.acceptedWithExperts, clues(exact, half, label, i, diff))
              if exact then assert(maxDiff(got(i), expected(i)) <= 2e-5f, clues(label, i, maxDiff(got(i), expected(i))))
          Using.resource(model.newSession(64))(s => verify(s.evalEach(tokens), "multi-batch"))
          Using.resource(model.newSession(64)) { s =>
            verify(tokens.indices.map(i => s.eval(Array(prompt(i))).clone()), "single steps")
          }
          Using.resource(model.newSession(64)) { s =>
            val prefix = s.evalEach(tokens.take(3)).map(_.clone())
            val tail = s.evalEach(tokens.drop(3)).map(_.clone())
            verify(prefix ++ tail, "split at 3")
          }
        }
    }
  }

  test("CUDA agrees with the processor on quantized 22-of-32 latent experts including rewritten Q5_1 down") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Arena.ofShared()) { arena =>
      val (dim, latent, count, used) = (512, 256, 32, 22)
      val policy = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 5f)
      val bias = Fixtures.f32Tensor("exp_probs_b.bias", 1, count, Fixtures.randomVector(count, 71, 0.3f))
      val router = Fixtures.f32Tensor("ffn_gate_inp.weight", count, dim, Fixtures.randomVector(count * dim, 72, 0.25f))
      for (upType, downType) <- Seq(GgmlType.Q4_K -> GgmlType.Q5_1, GgmlType.Q4_0 -> GgmlType.Q4_0, GgmlType.Q4_K -> GgmlType.Q5_K) do
        // A row of Q5_K has whole blocks of 256 weights.
        val hidden = if downType == GgmlType.Q5_K then 512 else 288
        val up = ExpertFixture.quantized("ffn_up_exps.weight", IArray(count, hidden, latent), upType, 73 + upType.id, arena)
        val down = ExpertFixture.quantized("ffn_down_exps.weight", IArray(count, latent, hidden), downType, 74 + downType.id, arena)
        val downDevice = if downType == GgmlType.Q5_1 then GgmlType.Q8_0 else downType
        val slotBytes = upType.byteSize(hidden.toLong * latent) + downDevice.byteSize(latent.toLong * hidden)
        for n <- Seq(1, 16) do
          val fullIn = Fixtures.randomVector(n * dim, 75 + n, 0.25f)
          val latIn = Fixtures.randomVector(n * latent, 76 + n, 0.25f)
          def runOn(b: Backend): Array[Float] =
            val f = b.squaredExperts(up, down, bias, used, policy)
            val full = Fixtures.upload(b, fullIn)
            val lat = Fixtures.upload(b, latIn)
            val out = Fixtures.upload(b, Array.fill(n * latent)(Float.NaN))
            b.prefetch(0L)
            b.expertPass(false)(f(lat, full, b.weight(router), n, out))
            val y = new Array[Float](n * latent)
            b.read(out, 0, y)
            y
          val expected = Using.resource(CpuBackend())(runOn)
          for (exact, capacity) <- Seq((true, count), (true, 0), (false, count), (false, 8)) do
            val way = Option.when(!exact && capacity < count)("float").orElse(Some(""))
            Using.resource(CudaBackend(exact = exact, expertCacheBytes = Some(slotBytes * capacity), expertsBy = way)) { gpu =>
              val actual = runOn(gpu)
              val err = Fixtures.relativeError(actual, expected)
              val limit = if exact && downType != GgmlType.Q5_1 then 1e-4 else if exact then 1e-2 else 5e-2
              assert(err < limit, clues(upType, downType, n, exact, capacity, err))
            }
    }
  }
