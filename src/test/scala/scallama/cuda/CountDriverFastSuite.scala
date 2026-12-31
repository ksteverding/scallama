package scallama.cuda

import java.lang.foreign.ValueLayout
import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.{Random, Using}
import scallama.{ExpertFixture, MadeUpGguf, argMax}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Heads, KvCacheType}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Input, Transformer}

/** Driver call counts for fast mode (integer products on Q4_K and Q6_K weights, float16 KV
  * cache, fused norm+quantize and gated+quantize, tensor-core tiles, and joint multi-sequence
  * decode attention). All load-time choices are fixed via saved `MeasureStore` records and
  * `powerThrottled = Some(false), adapting = false` so `model.calibrate` runs zero trials.
  */
class CountDriverFastSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  // Batch prompt (12 rows): larger integer tiles (laid Q4_K via to_tiles, async cp.async Q6_K)
  // and fused batch attention.
  private val batchLayer: List[String] = List(
    "norm_quantize 1x12x1", "to_tiles 2x1x1", "tiled_q4_k_j1 2x1x1", "tiled_q4_k_j1 1x1x1", "tiled_q4_k_j1 1x1x1",
    "prepare_qkv_f16 48x1x1", "attend_batch_d128 1x1x1",
    "quantize_i8 1x12x1", "to_tiles 2x1x1", "tiled_q4_k_j1 2x1x1", "add 12x1x1",
    "norm_quantize 1x12x1", "to_tiles 2x1x1", "tiled_q4_k_j1 2x1x1", "tiled_q4_k_j1 2x1x1",
    "gated_quantize 1x12x1", "async_q6_k_64x32 4x1x1", "add 12x1x1",
  )

  // Few-row prompt (4 rows): tensor-core few-row tiles joining QKV and gate+up, with residual
  // addition fused into O and down.
  private def fewLayer(spans: Int*): List[String] =
    val attend = spans.toList.flatMap(n => List(s"prepare_qkv_f16 ${4 * n}x1x1", "attend_batch_d128 1x1x1"))
    List("norm_quantize 1x4x1", "few_q4_k_i8 4x1x1") ++ attend ++
      List("quantize_i8 1x4x1", "few_q4_k_i8 2x1x1", "norm_quantize 1x4x1", "few_q4_k_i8 4x1x1", "gated_quantize 1x4x1", "few_q6_k_i8 2x1x1")

  // Single-row decode: stock integer row kernels joining QKV and gate+up, attention_once, and
  // fused residual adds (10 launches per layer).
  private val singleDecodeLayer: List[String] = List(
    "norm_quantize 1x1x1", "matmul_q4_stock_i8_n1 64x1x1", "prepare_qkv_f16 4x1x1", "attention_once_g2_e4 1x1x1",
    "quantize_i8 1x1x1", "matmul_q4_stock_i8_n1 32x1x1",
    "norm_quantize 1x1x1", "matmul_q4_stock_i8_n1 64x1x1", "gated_quantize 1x1x1", "matmul_q6_stock_i8_n1 32x1x1",
  )

  // Two-conversation decode: multi-row integer kernels + joint prepare_queries_rows,
  // store_kv_rows, and attend_batch_rows_d128 (11 launches per layer).
  private val twoDecodeLayer: List[String] = List(
    "norm_quantize 1x2x1", "matmul_q4_k_i8_n2 64x1x1",
    "prepare_queries_rows 4x1x1", "store_kv_rows 2x2x1", "attend_batch_rows_d128 2x1x1",
    "quantize_i8 1x2x1", "matmul_q4_k_i8_n2 32x1x1",
    "norm_quantize 1x2x1", "matmul_q4_k_i8_n2 64x1x1", "gated_quantize 1x2x1", "matmul_q6_k_i8_n2 32x1x1",
  )

  /** The last rows of a step lie side by side and are copied at once, 256 values to a block;
    * those of several prompts are copied one by one.
    */
  private def outputEnd(sequences: Int, adjoining: Boolean = true): List[String] =
    val outMatmul = if sequences == 1 then "matmul_q6_stock_i8_n1 4x1x1" else s"matmul_q6_k_i8_n$sequences 4x1x1"
    val copies = if adjoining then List(s"copy_floats ${sequences}x1x1") else List.fill(sequences)("copy_floats 1x1x1")
    copies ++ List(s"rms_norm ${sequences}x1x1", s"quantize_i8 1x${sequences}x1", outMatmul)

  private def insertBefore(calls: List[String], target: String, extra: List[String]): List[String] =
    val at = calls.indexOf(target)
    assert(at >= 0, s"$target not found")
    calls.patch(at, extra, 0)

  test("count the driver's work for fast-mode integer products without running timing trials") {
    CountDriver.withDriver("count-driver-fast") { root =>
      val cache = Files.createDirectory(root.resolve("cache"))
      val env = Map(
        "RECORDING_VOCAB" -> "32",
        "RECORDING_UUID" -> "1",
        "SCALLAMA_CACHE_DIR" -> cache.toString,
      )
      val steps = CountDriverFastProbe.steps(extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverFastProbe", steps, Seq("plain"), extraEnv = env)
      Files.write(Path.of("target/count-driver-fast.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      assertEquals(CountDriver.calls(trace, "calibrate"), Nil)

      val p12Kernels = List.fill(2)(batchLayer).flatten ++ outputEnd(1)
      val p12Body =
        val step1 = insertBefore(p12Kernels.map("launch " + _), "launch norm_quantize 1x12x1", List("alloc 3072", "alloc 384", "alloc 384"))
        val step2 = insertBefore(step1, "launch to_tiles 2x1x1", List("alloc 11264"))
        insertBefore(step2, "launch prepare_qkv_f16 48x1x1", List("alloc 512", "upload 512"))
      assertEquals(CountDriver.calls(trace, "prompt 12"), ("upload 12288" :: p12Body) :+ "download 128")

      val p4Kernels = List.fill(2)(fewLayer(4)).flatten ++ outputEnd(1)
      assertEquals(CountDriver.calls(trace, "prompt 4"), ("upload 4096" :: p4Kernels.map("launch " + _)) :+ "download 128")

      val d1Kernels = List.fill(2)(singleDecodeLayer).flatten ++ outputEnd(1)
      val d1Direct = ("upload 1024" :: d1Kernels.map("launch " + _)) :+ "download 128"
      val d1Capture = d1Direct ++ List("graph") ++ d1Kernels.map("node " + _) :+ "instantiate"
      val d1Updates = List.fill(2)(List("update prepare_qkv_f16 4x1x1", "update attention_once_g2_e4 1x1x1")).flatten
      val d1Replay = List("upload 1024", "replay") ++ d1Kernels.map("replayed " + _) ++ d1Updates :+ "download 128"
      assertEquals(CountDriver.calls(trace, "decode 1"), d1Direct)
      assertEquals(CountDriver.calls(trace, "decode 2"), d1Direct)
      assertEquals(CountDriver.calls(trace, "decode 3"), d1Capture)
      assertEquals(CountDriver.calls(trace, "decode 4"), d1Replay)
      assertEquals(CountDriver.calls(trace, "decode 5"), d1Replay)

      val twoPromptKernels = List.fill(2)(fewLayer(2, 2)).flatten ++ outputEnd(2, adjoining = false)
      val twoPromptBody =
        val step1 = insertBefore(twoPromptKernels.map("launch " + _), "launch norm_quantize 1x4x1", List("alloc 2048", "alloc 256", "alloc 256"))
        insertBefore(step1, "launch prepare_qkv_f16 8x1x1", List("alloc 512", "upload 512"))
      assertEquals(CountDriver.calls(trace, "two prompt"), ("upload 4096" :: twoPromptBody) ++ List("download 128", "download 128"))

      val twoKernels = List.fill(2)(twoDecodeLayer).flatten ++ outputEnd(2)
      val twoPass = ("upload 2048" :: twoKernels.map("launch " + _)) ++ List("download 128", "download 128")
      val twoDirect = "upload 48" :: twoPass
      val twoCapture = twoDirect ++ List("graph") ++ twoKernels.map("node " + _) :+ "instantiate"
      // Joint multi-sequence decode reads positions from the uploaded row table, so replay needs zero node updates.
      val twoReplay = List("upload 48", "upload 2048", "replay") ++ twoKernels.map("replayed " + _) ++ List("download 128", "download 128")
      assertEquals(CountDriver.calls(trace, "two decode 1"), "alloc 48" :: twoDirect)
      assertEquals(CountDriver.calls(trace, "two decode 2"), twoDirect)
      assertEquals(CountDriver.calls(trace, "two decode 3"), twoCapture)
      assertEquals(CountDriver.calls(trace, "two decode 4"), twoReplay)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverFastProbe", steps, Seq("plain"), extraEnv = env), trace)
      val controlSteps = CountDriverFastProbe.steps(extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverFastProbe", controlSteps, Seq("extra"), extraEnv = env)
      for label <- controlSteps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "two decode 2")
      CountDriver.report("two decode 2 with extra calls", changed)
      assertEquals(changed, ("upload 48" :: CountDriver.ControlCalls) ++ twoPass)
    }
  }

object CountDriverFastProbe:
  def steps(extra: Boolean): List[String] =
    val single = List("calibrate", "prompt 12", "prompt 4", "decode 1", "decode 2", "decode 3", "decode 4", "decode 5")
    val two = "two prompt" :: (1 to (if extra then 2 else 4)).map(i => s"two decode $i").toList
    single ++ two

  private val Layers = 2
  private val Dim = 256
  private val HeadsCount = 2
  private val HeadDim = 128
  private val Vocab = 32
  private val Context = 64
  private val MaxBatch = 16

  private def quantizedLlama[A](run: GgufFile => A): A =
    val metadata = Seq(
      "general.architecture" -> Meta.Str("llama"),
      "llama.block_count" -> Meta.Num(Layers),
      "llama.context_length" -> Meta.Num(Context),
      "llama.embedding_length" -> Meta.Num(Dim),
      "llama.feed_forward_length" -> Meta.Num(Dim),
      "llama.attention.head_count" -> Meta.Num(HeadsCount),
      "llama.attention.head_count_kv" -> Meta.Num(1),
      "llama.attention.key_length" -> Meta.Num(HeadDim),
      "llama.attention.value_length" -> Meta.Num(HeadDim),
      "llama.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
      "llama.rope.freq_base" -> Meta.Real(10000f),
    )
    val rng = Random(73)
    def values(n: Int, sd: Double) = Vector.fill(n)((sd * rng.nextGaussian()).toFloat)
    def f32(name: String, dims: Int*)(sd: Double, base: Float = 0f) = Tensor(name + ".weight", dims, f32 = values(dims.product, sd).map(_ + base))
    def packed(name: String, tpe: GgmlType, dims: Int*) =
      val t = ExpertFixture.quantized(name + ".weight", IArray(dims*), tpe, rng.nextLong())
      Tensor(t.name, dims, tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)
    val tensors = Seq(f32("token_embd", Vocab, Dim)(1.0), f32("output_norm", Dim)(0.1, 1f), packed("output", GgmlType.Q6_K, Vocab, Dim)) ++
      (0 until Layers).flatMap { l =>
        val p = s"blk.$l."
        Seq(
          f32(p + "attn_norm", Dim)(0.1, 1f), f32(p + "ffn_norm", Dim)(0.1, 1f),
          packed(p + "attn_q", GgmlType.Q4_K, HeadsCount * HeadDim, Dim),
          packed(p + "attn_k", GgmlType.Q4_K, HeadDim, Dim),
          packed(p + "attn_v", GgmlType.Q4_K, HeadDim, Dim),
          packed(p + "attn_output", GgmlType.Q4_K, Dim, HeadsCount * HeadDim),
          packed(p + "ffn_gate", GgmlType.Q4_K, Dim, Dim),
          packed(p + "ffn_up", GgmlType.Q4_K, Dim, Dim),
          packed(p + "ffn_down", GgmlType.Q6_K, Dim, Dim),
        )
      }
    MadeUpGguf.withFile(metadata, tensors)(run)

  private def openFast(): CudaBackend =
    CudaBackend(exact = false, kvCacheType = KvCacheType.Native, powerThrottled = Some(false), adapting = false)

  private def seedPlans(): Unit =
    Using.resource(openFast()) { gpu =>
      val rows = RowSharing.Chosen.all(1).withWay(4, RowSharing.Way.Tiles(1)).withWay(8, RowSharing.Way.Tiles(1))
      for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K) do
        gpu.remembered(RowSharing.kept(tpe, Dim, Dim) + ", all tried") = rows.written
      val sizes = Calibration.Ladder.takeWhile(_ <= 64).toSeq
      val batch = Calibration.Measured(
        sizes.map(n => Calibration.Sample(Calibration.Route.Laid, n, 1e-4)),
        sizes.map(_ -> Some(Calibration.Route.Laid)),
        0.0,
      )
      for (tpe, r) <- Seq(GgmlType.Q4_K -> Dim, GgmlType.Q4_K -> HeadDim, GgmlType.Q6_K -> Dim) do
        gpu.remembered(s"product $tpe $r $Dim 64") = batch.written
      gpu.remembered("more than the cache holds") = (8L << 20).toString
      val attentionStore = MeasureStore(gpu.setup.kept, s"${gpu.setup.calibration.source}|attention|q8=${gpu.setup.packedKv}|cuBLAS=${gpu.setup.blas.map(_.version)}")
      val attnPlan = AttentionPlan.Plan(Seq(
        AttentionPlan.Cell(1, Context, AttentionPlan.Way.Rows),
        AttentionPlan.Cell(MaxBatch, Context, AttentionPlan.Way.Kernel),
      ))
      attentionStore(AttentionPlan.key(Heads(HeadsCount, 1, HeadDim, Int.MaxValue), Context, MaxBatch)) = attnPlan.written
    }

  private def evalAll(model: Transformer, parts: Seq[(model.Session, Array[Input])], label: String, meanwhile: () => Unit = () => ()): IndexedSeq[Int] =
    println(label)
    val rows = model.evalTogether(parts, meanwhile = meanwhile)
    val tokens = rows.map { logits =>
      val token = argMax(logits.length)(logits(_))
      require(token == 3)
      token
    }
    println("end")
    tokens

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    val extra = args.contains("extra")
    seedPlans()
    quantizedLlama { file =>
      Using.resource(openFast()) { gpu =>
        val model = Transformer(gpu, file, maxBatch = MaxBatch)
        println("calibrate")
        model.calibrate(1, Context)
        println("end")
        Using.resource(model.newSession(Context)) { session =>
          evalAll(model, Seq(session -> Input.tokens(Array.tabulate(12)(i => 1 + (i % 20)))), "prompt 12"): Unit
          val first = evalAll(model, Seq(session -> Input.tokens(Array(4, 5, 6, 7))), "prompt 4").head
          (1 to 5).foldLeft(first) { (tok, step) =>
            evalAll(model, Seq(session -> Array(Input.token(tok))), s"decode $step").head
          }: Unit
        }
      }
      Using.resource(openFast()) { gpu =>
        val model = Transformer(gpu, file, maxBatch = MaxBatch)
        model.calibrate(2, Context)
        Using.resources(model.newSession(Context), model.newSession(Context)) { (a, b) =>
          val scratch = Option.when(extra)(gpu.alloc(1))
          val first = evalAll(model, Seq(a -> Input.tokens(Array(1, 2)), b -> Input.tokens(Array(4, 5))), "two prompt")
          (1 to (if extra then 2 else 4)).foldLeft(first) { (tokens, step) =>
            evalAll(
              model,
              Seq(a -> Array(Input.token(tokens(0))), b -> Array(Input.token(tokens(1)))),
              s"two decode $step",
              meanwhile = () => if step == 2 then scratch.foreach(CountDriver.injectControl(gpu, _)),
            )
          }: Unit
        }
      }
    }
    println("finished")
