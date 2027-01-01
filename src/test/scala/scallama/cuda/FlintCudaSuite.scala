package scallama.cuda

import java.nio.{ByteBuffer, ByteOrder}
import scala.util.{Random, Try, Using}
import scallama.{CardSuite, Device, EngineOptions, Fixtures, LoadParts, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, Backend, CpuBackend, ExpertGating, ExpertRouting, Routing}
import scallama.cpu.{ExpertArithmetic, ExpertTrial}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{DenseRequest, Input, ModelConfig, Transformer}

private[scallama] object FlintFixture:
  private[cuda] val used = 6
  private[cuda] val dim = 256
  private val count = 8
  private[cuda] val window = 513
  private val local = Seq(true, false, true, false)
  private[cuda] val metadata = Seq(
    "general.architecture" -> Meta.Str("flint"),
    "flint.block_count" -> Meta.Num(local.size),
    "flint.context_length" -> Meta.Num(768),
    "flint.embedding_length" -> Meta.Num(dim),
    "flint.feed_forward_length" -> Meta.Num(512),
    "flint.attention.head_count" -> Meta.Num(2),
    "flint.attention.head_count_kv" -> Meta.Num(1),
    "flint.attention.key_length" -> Meta.Num(128),
    "flint.attention.value_length" -> Meta.Num(128),
    "flint.rope.freq_base" -> Meta.Real(10000f),
    "flint.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
    "flint.attention.sliding_window" -> Meta.Num(window),
    "flint.attention.sliding_window_pattern" -> Meta.Bools(local),
    "flint.attention.rope_pattern" -> Meta.Bools(local),
    "flint.leading_dense_block_count" -> Meta.Num(2),
    "flint.expert_count" -> Meta.Num(count),
    "flint.expert_used_count" -> Meta.Num(used),
    "flint.expert_feed_forward_length" -> Meta.Num(dim),
    "flint.expert_shared_feed_forward_length" -> Meta.Num(dim),
    "flint.expert_shared_count" -> Meta.Num(2),
    "flint.expert_gating_func" -> Meta.Num(2),
    "flint.expert_weights_norm" -> Meta.Bool(true),
    "flint.expert_weights_scale" -> Meta.Real(1.75f),
  )

  // Center the random Q4_K codes on 7.5 with unit sub-block scales and minima.
  private def quantized(name: String, dims: Seq[Int], tpe: GgmlType, random: Random): Tensor =
    val data = new Array[Byte](tpe.byteSize(dims.product).toInt)
    random.nextBytes(data)
    val buffer = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
    for at <- data.indices by tpe.blockBytes do
      if tpe == GgmlType.Q4_K then
        buffer.putShort(at, java.lang.Float.floatToFloat16(0.012f))
        buffer.putShort(at + 2, java.lang.Float.floatToFloat16(0.09f))
        java.util.Arrays.fill(data, at + 4, at + 12, 1.toByte)
        java.util.Arrays.fill(data, at + 12, at + 16, 17.toByte)
      else buffer.putShort(at + 208, java.lang.Float.floatToFloat16(0.00003f)): Unit
    Tensor(name, dims, tpe, raw = data.toIndexedSeq)

  private[cuda] def tensors: Seq[Tensor] =
    val random = Random(419)
    def normal(sd: Double) = (sd * random.nextGaussian()).toFloat
    def matrix(name: String, rows: Int, cols: Int) =
      Tensor(name + ".weight", Seq(rows, cols), f32 = Vector.fill(rows * cols)(normal(0.06)))
    def gain(name: String, width: Int) = Tensor(name + ".weight", Seq(width), f32 = Vector.fill(width)(1f))
    // A common positive component keeps the sixth and seventh scores apart
    // even when the card rounds activations to eight bits.
    val embedding = Tensor("token_embd.weight", Seq(16, dim), f32 = Vector.tabulate(16 * dim)(i => if i % dim == 0 then 8f else normal(1)))
    Seq(embedding, gain("output_norm", dim), matrix("output", 16, dim)) ++ local.indices.flatMap { l =>
      val p = s"blk.$l."
      def feed(suffix: String, hidden: Int, outer: Seq[Int] = Nil) =
        def weight(part: String, rows: Int, cols: Int, tpe: GgmlType) =
          quantized(s"${p}ffn_$part$suffix.weight", outer ++ Seq(rows, cols), tpe, random)
        Seq(weight("gate", hidden, dim, GgmlType.Q4_K), weight("up", hidden, dim, GgmlType.Q4_K), weight("down", dim, hidden, GgmlType.Q6_K))
      val attention = Seq(gain(p + "attn_norm", dim), gain(p + "ffn_norm", dim), matrix(p + "attn_q", dim, dim),
        matrix(p + "attn_k", 128, dim), matrix(p + "attn_v", 128, dim), matrix(p + "attn_output", dim, dim),
        gain(p + "attn_q_norm", 128), gain(p + "attn_k_norm", 128), Tensor(p + "attn_sinks.weight", Seq(2), f32 = Seq(-1f, 6f)))
      attention ++ (if l < 2 then feed("", 512) else
        val router = Tensor(p + "ffn_gate_inp.weight", Seq(count, dim), f32 = Vector.tabulate(count * dim) { i =>
          if i % dim == 0 then (3 - i / dim) * 0.1f else 0f
        })
        Seq(router) ++ feed("_exps", dim, Seq(count)) ++ feed("_shexp", dim))
    }

  def withFile(run: GgufFile => Unit): Unit = MadeUpGguf.withFile(metadata, tensors)(run)

class FlintCudaSuite extends CardSuite:
  import FlintFixture.{dim, metadata, used, window}

  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private lazy val tensors = FlintFixture.tensors

  for normalize <- Seq(true, false) do
    test(s"sigmoid shares of six among 256 match the processor, normalize=$normalize"):
      assume(Fixtures.hasCuda, "requires CUDA")
      val width = 256
      val low = Float.NegativeInfinity
      val rows = Seq(Seq(4f, -1f, 3f, 2f, 3f, 0f, 0f), Seq(-47f, -46f, -45f, -49f, -48f, -50f),
        Seq(Float.NaN, low), Seq(Float.PositiveInfinity, 0f, Float.PositiveInfinity, Float.NaN))
      val input = rows.flatMap(_.padTo(width, low)).toArray
      val policy = ExpertRouting(ExpertGating.Sigmoid, normalize, 1.75f)
      val expected = Routing.select(input, rows.size, width, used, policy)
      Using.resource(CudaBackend()) { gpu =>
        val slots = rows.size * used
        val scores = gpu.alloc(input.length)
        gpu.write(scores, input, input.length)
        val shares = gpu.alloc(slots)
        val ids = gpu.alloc(slots)
        gpu.setup.kernels.sigmoidRoute.launch(1, rows.size, width)(scores.ptr, DevPtr.Null, DevPtr.Null, shares.ptr, ids.ptr,
          width, used, DevPtr.Null, if normalize then 1 else 0, policy.scale, DevPtr.Null)
        val indices = new Array[Int](slots)
        val weights = new Array[Float](slots)
        gpu.setup.driver.download(ids.ptr, indices)
        gpu.read(shares, 0, weights)
        assertEquals(indices.zip(weights).toSeq, expected.experts.zip(expected.weights).toSeq)
      }

  private def request(file: GgufFile) = DenseRequest(file, ModelConfig.fromGguf(file), 64, 768, 1)

  private def refusal(r: DenseRequest) =
    Try(DenseEntries(r, packed = false, None, gather = false, None).wideExperts).failed.toOption.map(_.getMessage)

  for (part, format) <- Seq("blk.0.ffn_down" -> GgmlType.Q2_K, "blk.2.ffn_gate_shexp" -> GgmlType.Q5_K,
      "blk.2.ffn_down_exps" -> GgmlType.Q8_0, "blk.2.ffn_up_exps" -> GgmlType.Q4_0) do
    test(s"fast Flint names the missing 16-bit reader for $part in $format"):
      val name = part + ".weight"
      val changed = tensors.map(t => if t.name == name then t.copy(tpe = format, raw = Nil) else t)
      MadeUpGguf.withFile(metadata, changed) { file =>
        val reason = refusal(request(file))
        assert(reason.exists(msg => Seq(name, format.toString, "--exact").forall(msg.contains)), clues(reason))
      }

  test("a separate draft cannot silently lower Flint input precision"):
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val paired = request(file).copy(draft = Some(file))
      val reason = refusal(paired)
      assert(reason.exists(msg => msg.contains("--draft") && msg.contains("--exact")), clues(reason))
    }

  test("fast CUDA leaves an automatic draft out of Flint without losing the target"):
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val options = EngineOptions(device = Device.Cuda, assistantAsComes = true)
      def usable(o: EngineOptions) = LoadParts.Decoder(Some(file), file, o, ModelConfig.fromGguf(file)).usable
      assertEquals(Seq(options, options.copy(exact = true), options.copy(device = Device.Cpu)).map(usable), Seq(false, true, true))
    }

  test("a CUDA backend opened without a model cannot run Flint at eight bits"):
    assume(Fixtures.hasCuda, "requires CUDA")
    MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CudaBackend()) { gpu =>
        val reason = Try(Transformer(gpu, file, maxBatch = 64)).failed.toOption.map(_.getMessage)
        assert(reason.exists(msg => msg.contains("Flint") && msg.contains("16-bit")), clues(reason))
      }
    }

  test("Flint keeps small inputs beside a unit value in the leading and shared blocks"):
    assume(Fixtures.hasCuda, "requires CUDA")
    MadeUpGguf.withFile(metadata, tensors) { file =>
      // Both values share a scale. 1/512 rounds to zero at 8 bits and to 64 at 16 bits.
      def run(b: Backend) =
        Seq("blk.0.ffn_down", "blk.2.ffn_gate_shexp").map { name =>
          val t = file.tensor(name + ".weight")
          val input = new Array[Float](t.cols)
          input(0) = 1f
          input(1) = 1f / 512
          val x = b.alloc(t.cols)
          b.write(x, input, t.cols)
          val y = b.alloc(t.rows)
          b.matmul(x, 1)(b.weight(t) -> y)
          val out = new Array[Float](t.rows)
          b.read(y, 0, out)
          out
        }
      val expected = Using.resource(CpuBackend())(run)
      val actual = Using.resource(CudaBackend(dense = Some(request(file))))(run)
      val errors = actual.zip(expected).map(Fixtures.relativeError)
      assert(errors.forall(_ < 1e-5), clues(errors))
    }

  private val slot = 2 * GgmlType.Q4_K.byteSize(dim * dim) + GgmlType.Q6_K.byteSize(dim * dim)

  // The pool seeds the two routed layers alternately. Eleven slots cover all
  // six winners of one layer and five of the other. Four force misses in both.
  private val pools = Seq(
    (false, None, None), (false, Some(11), None), (false, Some(4), Some("float")),
    (true, None, None), (true, Some(4), None), (true, Some(8), Some("host")),
  )
  for (exact, slots, way) <- pools do
    test(s"Flint logits through a 513-token window and global layers, exact=$exact slots=$slots experts=$way"):
      assume(Fixtures.hasCuda, "requires CUDA")
      MadeUpGguf.withFile(metadata, tensors) { file =>
        def run(b: Backend) =
          val model = Transformer(b, file, maxBatch = 64)
          b.prefetch(0L)
          Using.resource(model.newSession(768)) { session =>
            // A different prefix leaves the local window but stays in the global layers.
            Seq(Array.fill(128)(1), Array.tabulate(window)(i => 2 + i % 12), Array(15)).map { tokens =>
              session.eval(Input.tokens(tokens)).clone()
            }
          }
        val expected = Using.resource(CpuBackend())(run)
        // A draft shares the backend. Its presence must not restrict exact products.
        val target = request(file).copy(draft = Option.when(exact && way.isDefined)(file))
        Using.resource(CudaBackend(exact = exact, dense = Some(target), expertCacheBytes = slots.map(_ * slot), expertsBy = way)) { gpu =>
          val errors = run(gpu).zip(expected).map(Fixtures.relativeError)
          println(s"Flint exact=$exact slots=$slots experts=$way relative errors $errors cache ${gpu.expertCache}")
          // The fast bound covers every product route the engine may time and choose for the 128-token
          // pass, which is past the 96 rows kept on integer rows: on an RTX A4000 forced rows gave 3.5e-4
          // and forced tiles 6.4e-4; a GTX 1650, P100 and V100 chose float16 at 7.1e-4 to 7.9e-4.
          assert(errors.forall(_ < (if exact then 1e-4 else 1e-3)), clues(errors, gpu.expertCache))
        }
      }

  // Reproduce a saved Q8 trial even on a fast Float32 processor.
  private def saveQ8(gpu: CudaBackend): Unit =
    val layers = gpu.setup.expertStore.fresh
    gpu.setup.expertHistory.get.rate(layers, Some(ExpertArithmetic.Q8))(ExpertTrial.Rate(ExpertArithmetic.Q8, 1, 40.1)): Unit

  test("automatic Flint placement discards a saved Q8 trial before serving any misses"):
    assume(Fixtures.hasCuda, "requires CUDA")
    MadeUpGguf.withFile(metadata, tensors) { file =>
      Using.resource(CudaBackend(dense = Some(request(file)), expertCacheBytes = Some(4 * slot), expertFiles = Seq(file))) { gpu =>
        Transformer(gpu, file, maxBatch = 64): Unit
        saveQ8(gpu)
        val placement = gpu.prefetchAtLoad(0L)
        assert(placement.exists(_.line(768).contains("Float32")), clues(placement))
      }
    }

  // Two experts per layer are resident with four slots. With twelve slots all
  // six winners per layer fit. Force host placement for misses to exercise
  // the arithmetic the engine selects even on machines with fast uploads.
  private def greedy(file: GgufFile, slots: Int, exact: Boolean = false) =
    Using.resource(CudaBackend(exact = exact, dense = Some(request(file)), expertCacheBytes = Some(slots * slot),
        expertFiles = Seq(file), expertsBy = Option.unless(exact)("cpu"))) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 64)
      if !exact then saveQ8(gpu)
      gpu.prefetch(0L)
      Using.resource(model.newSession(768)) { session =>
        // The first two logits after this prefix differ by 0.00159 in exact
        // mode. Evaluate one row at a time to keep the product shape fixed.
        for token <- 0 until 16 do session.eval(Array(Input.token(token))): Unit
        val first = session.eval(Array(Input.token(0))).clone()
        val tokens = Vector.iterate(scallama.argMax(first), 8) { token =>
          scallama.argMax(session.eval(Array(Input.token(token))))
        }
        (first, tokens, gpu.expertCache.get.cpuUses)
      }
    }

  test("partial Flint stays within 0.06% of exact logits despite a saved Q8 trial"):
    assume(Fixtures.hasCuda, "requires CUDA")
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val (expected, _, _) = greedy(file, 4, exact = true)
      val (actual, _, misses) = greedy(file, 4)
      val error = Fixtures.relativeError(actual, expected)
      println(s"Flint with $misses host selections relative error against exact CUDA $error")
      assert(misses > 0 && error < 6e-4, clues(misses, error))
    }

  test("the same greedy Flint request repeats when the selected experts move to the card"):
    assume(Fixtures.hasCuda, "requires CUDA")
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val (_, mixed, cold) = greedy(file, 4)
      val (_, cached, warm) = greedy(file, 12)
      println(s"Flint greedy with $cold and $warm host selections: $mixed and $cached")
      assert(cold > 0 && warm == 0 && mixed == cached, clues(cold, warm, mixed, cached))
    }

  // The shared expert needs the normalized input, so the full Flint pass
  // cannot itself exercise the fused residual or its unfused fallback.
  for (exact, way) <- Seq((false, None), (false, Some("host")), (true, None), (true, Some("host"))) do
    test(s"expertBlock keeps unnormalized sigmoid routing, exact=$exact experts=$way"):
      assume(Fixtures.hasCuda, "requires CUDA")
      val policy = ExpertRouting(ExpertGating.Sigmoid, normalize = false, scale = 1.25f)
      MadeUpGguf.withFile(metadata, tensors) { file =>
        def run(b: Backend) =
          def tensor(part: String) = file.tensor(s"blk.2.$part.weight")
          val set = b.experts(tensor("ffn_gate_exps"), tensor("ffn_up_exps"), tensor("ffn_down_exps"), used)
          val router = b.weight(tensor("ffn_gate_inp"))
          val norm = b.weight(tensor("ffn_norm"))
          b.prefetch(0L)
          val x = b.alloc(dim)
          val input = Fixtures.randomVector(dim, 207)
          input(0) = 8f
          b.write(x, input, dim)
          b.expertBlock(x, norm, 1, dim, 1e-6f, b.alloc(dim))(router, set, used, Activation.Silu, policy)
          val out = new Array[Float](dim)
          b.read(x, 0, out)
          out
        val expected = Using.resource(CpuBackend())(run)
        val actual = Using.resource(CudaBackend(exact = exact, dense = Some(request(file)), expertsBy = way))(run)
        val error = Fixtures.relativeError(actual, expected)
        assert(error < 1e-4, clues(error))
      }

  test("CUDA accepts the two sigmoid modes with positive finite scale and only the original softmax"):
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(CudaBackend()) { gpu =>
      val sigmoid = ExpertRouting(ExpertGating.Sigmoid)
      val supported = Seq(ExpertRouting(), sigmoid, sigmoid.copy(normalize = false, scale = 0.25f))
      val unsupported = Seq(ExpertRouting(normalize = false), ExpertRouting(scale = 2f), sigmoid.copy(scale = 0f),
        sigmoid.copy(scale = -1f), sigmoid.copy(scale = Float.PositiveInfinity), sigmoid.copy(scale = Float.NaN))
      assertEquals((supported ++ unsupported).filter(gpu.supportsExpertRouting), supported)
    }
