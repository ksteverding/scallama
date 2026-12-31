package scallama.cuda

import java.lang.foreign.ValueLayout
import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.{Random, Using}
import scallama.{ExpertFixture, MadeUpGguf, Qwen35MoeFixture, argMax}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Input, Transformer}

/** Driver call counts for resident mixtures of experts: Qwen3.5 MoE (three linear-attention
  * layers and one gated-attention layer, routed and shared experts) and a pure-attention
  * Qwen3 MoE (graph capture and replay with on-device routing).
  */
class CountDriverMoeSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  private def routed(rows: Int): List[String] =
    val slots = 2 * rows
    List(
      s"matmul_f32 1x${rows}x1", s"expert_route_exact 1x${rows}x1", "expert_tiles 8x1x1",
      s"expert_gather 1x${slots}x1", s"expert_pairs 32x${slots}x1", s"expert_pairs 32x${slots}x1",
      s"gated ${slots}x1x1", s"expert_pairs 32x${slots}x1", s"expert_mix 1x${rows}x1",
    )

  private def shared(rows: Int): List[String] =
    val (q4, q6, gateBlocks) =
      if rows >= 2 then (s"matmul_q4_k_pairs 64x${(rows + 1) / 2}x1", s"matmul_q6_k_pairs 32x${(rows + 1) / 2}x1", 2 * rows)
      else ("matmul_q4_k 64x1x1", "matmul_q6_k 32x1x1", 2)
    List(q4, q4, s"matmul_f16 1x${rows}x1", s"gated ${gateBlocks}x1x1", q6, s"gate_by ${rows}x1x1", s"add ${rows}x1x1", s"residual 1x${rows}x1")

  private def qwen35Kernels(rows: Int): List[String] =
    val ffn = s"rms_norm ${rows}x1x1" :: routed(rows) ++ shared(rows)
    val deltaWindow = Option.when(rows > 1)("delta_window 1x1x1").toList
    val linear = List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 32x${rows}x1", s"matmul_f32 16x${rows}x1",
      s"matmul_f32 1x${rows}x1", s"matmul_f32 1x${rows}x1", s"delta_mix 8x${rows}x1",
    ) ++ deltaWindow ++ List(
      "delta_rule_p4 2x4x1", s"delta_finish 4x${rows}x1", s"matmul_f32 32x${rows}x1", s"residual 1x${rows}x1",
    ) ++ ffn
    val gated = List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 64x${rows}x1", s"matmul_f32 16x${rows}x1", s"matmul_f32 16x${rows}x1",
      s"unzip ${2 * rows}x1x1", s"prepare_qkv_f32 ${4 * rows}x1x1", s"attention 2x${rows}x1",
      s"gate_by ${rows}x1x1", s"matmul_f32 32x${rows}x1", s"add ${rows}x1x1",
    ) ++ ffn
    List.fill(3)(linear).flatten ++ gated ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 4x1x1")

  private def moeKernels(rows: Int): List[String] =
    val layer = List(
      s"rms_norm ${rows}x1x1", s"matmul_f32 32x${rows}x1", s"matmul_f32 16x${rows}x1", s"matmul_f32 16x${rows}x1",
      s"prepare_qkv_f32 ${4 * rows}x1x1", s"attention 2x${rows}x1", s"matmul_f32 32x${rows}x1", s"add ${rows}x1x1",
      s"rms_norm ${rows}x1x1",
    ) ++ routed(rows) :+ s"residual 1x${rows}x1"
    List.fill(2)(layer).flatten ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 4x1x1")

  private def insertBefore(calls: List[String], target: String, extra: List[String]): List[String] =
    val at = calls.indexOf(target)
    assert(at >= 0, s"$target not found")
    calls.patch(at, extra, 0)

  test("count the driver's work for resident mixtures of experts") {
    CountDriver.withDriver("count-driver-moe") { root =>
      val env = Map("RECORDING_VOCAB" -> Qwen35MoeFixture.Vocabulary.toString)
      val steps = CountDriverMoeProbe.steps(extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverMoeProbe", steps, Seq("plain"), extraEnv = env)
      Files.write(Path.of("target/count-driver-moe.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      val qPromptLaunches = qwen35Kernels(4).map("launch " + _)
      // Layer 0 scratch allocations on the first prompt: delta mixed buffer and row table,
      // router scores, expert tables, gate/up/out/input buffers; then layer 3 rotary table and scores.
      val qPromptWithAllocs =
        val step1 = insertBefore(qPromptLaunches, "launch delta_mix 8x4x1", List("alloc 4096", "alloc 32", "upload 32"))
        val routerAt = step1.indexOf("launch expert_route_exact 1x4x1")
        val step2 = step1
          .patch(routerAt - 1, List("alloc 128"), 0)
          .patch(routerAt + 1, List("alloc 384"), 0)
        val step3 = insertBefore(step2, "launch expert_gather 1x8x1", List.fill(4)("alloc 8192"))
        val step4 = insertBefore(step3, "launch prepare_qkv_f32 16x1x1", List("alloc 512", "upload 512"))
        insertBefore(step4, "launch attention 2x4x1", List("alloc 256"))
      assertEquals(CountDriver.calls(trace, "qwen35 prompt"), ("upload 4096" :: qPromptWithAllocs) :+ "download 128")

      val qDirect = ("upload 1024" :: qwen35Kernels(1).map("launch " + _)) :+ "download 128"
      // Qwen3.5 keeps matrices. Its first delta layer uploads the row table where it uses it.
      val qDecode1 =
        val withTable = insertBefore(qDirect, "launch delta_mix 8x1x1", List("upload 32"))
        insertBefore(withTable, "launch attention 2x1x1", List("alloc 1024")) ++ List("wait context", "free")
      assertEquals(CountDriver.calls(trace, "qwen35 decode 1"), qDecode1)
      for i <- 2 to 6 do assertEquals(CountDriver.calls(trace, s"qwen35 decode $i"), qDirect)

      val mPromptLaunches = moeKernels(4).map("launch " + _)
      val mPromptWithAllocs =
        val step1 = insertBefore(mPromptLaunches, "launch prepare_qkv_f32 16x1x1", List("alloc 512", "upload 512"))
        val step2 = insertBefore(step1, "launch attention 2x4x1", List("alloc 256"))
        val step3 = insertBefore(step2, "launch matmul_f32 1x4x1", List("alloc 128"))
        val step4 = insertBefore(step3, "launch expert_route_exact 1x4x1", List("alloc 384"))
        insertBefore(step4, "launch expert_gather 1x8x1", List.fill(4)("alloc 8192"))
      assertEquals(CountDriver.calls(trace, "moe prompt"), ("upload 4096" :: mPromptWithAllocs) :+ "download 128")

      val mDirect = ("upload 1024" :: moeKernels(1).map("launch " + _)) :+ "download 128"
      val mCold = insertBefore(mDirect, "launch attention 2x1x1", List("alloc 1024")) ++ List("wait context", "free")
      val mCapture = mDirect ++ List("graph") ++ moeKernels(1).map("node " + _) :+ "instantiate"
      val mUpdates = List.fill(2)(List("update prepare_qkv_f32 4x1x1", "update attention 2x1x1")).flatten
      val mReplay = List("upload 1024", "replay") ++ moeKernels(1).map("replayed " + _) ++ mUpdates :+ "download 128"
      assertEquals(CountDriver.calls(trace, "moe decode 1"), mCold)
      assertEquals(CountDriver.calls(trace, "moe decode 2"), mDirect)
      assertEquals(CountDriver.calls(trace, "moe decode 3"), mDirect)
      assertEquals(CountDriver.calls(trace, "moe decode 4"), mCapture)
      for i <- 5 to 6 do assertEquals(CountDriver.calls(trace, s"moe decode $i"), mReplay)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverMoeProbe", steps, Seq("plain"), extraEnv = env), trace)
      val controlSteps = CountDriverMoeProbe.steps(extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverMoeProbe", controlSteps, Seq("extra"), extraEnv = env)
      for label <- controlSteps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "moe decode 2")
      CountDriver.report("moe decode 2 with extra calls", changed)
      assertEquals(changed, CountDriver.ControlCalls ++ mDirect)
    }
  }

object CountDriverMoeProbe:
  def steps(extra: Boolean): List[String] =
    val qwen = "qwen35 prompt" :: (1 to 6).map(i => s"qwen35 decode $i").toList
    val moe = "moe prompt" :: (1 to (if extra then 2 else 6)).map(i => s"moe decode $i").toList
    qwen ++ moe

  private[cuda] def pureAttentionMoe[A](run: GgufFile => A): A =
    val (layers, dim, heads, headDim, experts, used, vocab) = (2, 256, 2, 128, 8, 2, Qwen35MoeFixture.Vocabulary)
    val metadata = Seq(
      "general.architecture" -> Meta.Str("qwen3moe"),
      "qwen3moe.block_count" -> Meta.Num(layers),
      "qwen3moe.context_length" -> Meta.Num(64),
      "qwen3moe.embedding_length" -> Meta.Num(dim),
      "qwen3moe.feed_forward_length" -> Meta.Num(dim),
      "qwen3moe.attention.head_count" -> Meta.Num(heads),
      "qwen3moe.attention.head_count_kv" -> Meta.Num(1),
      "qwen3moe.attention.key_length" -> Meta.Num(headDim),
      "qwen3moe.attention.value_length" -> Meta.Num(headDim),
      "qwen3moe.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
      "qwen3moe.rope.freq_base" -> Meta.Real(10000f),
      "qwen3moe.expert_count" -> Meta.Num(experts),
      "qwen3moe.expert_used_count" -> Meta.Num(used),
      "qwen3moe.expert_feed_forward_length" -> Meta.Num(dim),
    )
    val rng = Random(42)
    def values(n: Int, sd: Double) = Vector.fill(n)((sd * rng.nextGaussian()).toFloat)
    def matrix(name: String, rows: Int, cols: Int, sd: Double = 0.06) = Tensor(name + ".weight", Seq(rows, cols), f32 = values(rows * cols, sd))
    def gain(name: String, width: Int) = Tensor(name + ".weight", Seq(width), f32 = values(width, 0.1).map(_ + 1f))
    def packed(name: String, tpe: GgmlType, dims: Int*) =
      val t = ExpertFixture.quantized(name + ".weight", IArray(dims*), tpe, rng.nextLong())
      Tensor(t.name, dims, tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)
    val tensors = Seq(matrix("token_embd", vocab, dim, 1.0), gain("output_norm", dim), matrix("output", vocab, dim)) ++
      (0 until layers).flatMap { l =>
        val p = s"blk.$l."
        Seq(
          gain(p + "attn_norm", dim), gain(p + "ffn_norm", dim),
          matrix(p + "attn_q", heads * headDim, dim), matrix(p + "attn_k", headDim, dim),
          matrix(p + "attn_v", headDim, dim), matrix(p + "attn_output", dim, heads * headDim),
          gain(p + "attn_q_norm", headDim), gain(p + "attn_k_norm", headDim),
          matrix(p + "ffn_gate_inp", experts, dim, 0.2),
          packed(p + "ffn_gate_exps", GgmlType.Q4_K, experts, dim, dim),
          packed(p + "ffn_up_exps", GgmlType.Q4_K, experts, dim, dim),
          packed(p + "ffn_down_exps", GgmlType.Q6_K, experts, dim, dim),
        )
      }
    MadeUpGguf.withFile(metadata, tensors)(run)

  private def runModel(file: GgufFile, prefix: String, decodes: Int, extraStep: Option[String]): Unit =
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 8)
      gpu.prefetch(0L)
      model.calibrate(1, 64)
      Using.resource(model.newSession(64)) { session =>
        val scratch = extraStep.map(_ => gpu.alloc(1))
        val prompt = Input.tokens(Array(1, 2, 4, 5))
        val labels = s"$prefix prompt" :: (1 to decodes).map(i => s"$prefix decode $i").toList
        labels.foldLeft(prompt) { (inputs, label) =>
          println(label)
          val logits = model.evalTogether(
            Seq(session -> inputs),
            meanwhile = () => if extraStep.contains(label) then scratch.foreach(CountDriver.injectControl(gpu, _)),
          ).head
          val token = argMax(logits.length)(logits(_))
          require(token == 3)
          println("end")
          Array(Input.token(token))
        }: Unit
      }
    }

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    val extra = args.contains("extra")
    Qwen35MoeFixture().withFile(file => runModel(file, "qwen35", decodes = 6, extraStep = None))
    pureAttentionMoe(file => runModel(file, "moe", decodes = if extra then 2 else 6, extraStep = Option.when(extra)("moe decode 2")))
    println("finished")
