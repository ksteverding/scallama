package scallama.cuda

import java.util.concurrent.Executors
import scala.concurrent.{Await, ExecutionContext, Future}
import scala.concurrent.duration.*
import scala.util.Try

/** The runtime compiler and headers suffice. No CUDA context, driver or GPU is opened. */
class Mxfp4SourceSuite extends munit.FunSuite:
  override val munitTimeout = 15.minutes
  private val integer = (1 to 8).map(n => s"n$n") ++ Seq("routed", "grouped")
  private val products = Seq("matmul_mxfp4", "matmul_mxfp4_pairs", "dequant_mxfp4", "matmul_bf16", "dequant_bf16",
    "bf16_qkv_bias_row", "bf16_bias_residual_row", "add_qkv_bias_row", "expert_route", "expert_route_exact", "expert_gated_quantize", "expert_gated_bias", "expert_mix_bias", "attention", "attention_f16", "causal_softmax_f16", "attention_merge", "norm_quantize_half") ++
    integer.map("matmul_mxfp4_i8_" + _)
  private val stacks = for r <- Seq(2, 4); n <- 2 to 8 yield s"matmul_mxfp4_stacked_i8_r${r}_n$n"
  private val tiles = Seq("gemm_mxfp4_i8_c1", "gemm_mxfp4_i8_c2", "few_mxfp4_i8", "few_mxfp4_i8_t2", "few_mxfp4_i8_t4",
    "few_q4_k_i8_grouped", "few_q4_k_i8_grouped_t2", "few_q4_k_i8_grouped_t4",
    "few_q5_k_i8", "few_q5_k_i8_t2", "few_q5_k_i8_t4",
    "few_q5_k_i8_grouped", "few_q5_k_i8_grouped_t2", "few_q5_k_i8_grouped_t4",
    "gemm_q5_k_i8_c1", "gemm_q5_k_i8_c2", "tiled_q5_k_j1", "tiled_q5_k_j4", "tiled_q5_k_short",
    "few_q6_k_i8_grouped", "few_q6_k_i8_grouped_t2", "few_q6_k_i8_grouped_t4",
    "few_q4_0_i8_grouped", "few_q4_0_i8_grouped_t2", "few_q4_0_i8_grouped_t4",
    "to_tiles", "tiled_mxfp4_short", "async_mxfp4_64x32", "async_mxfp4_64x64", "async_mxfp4_128x128",
    "async_q4_0_64x32", "async_q4_0_64x64", "async_q4_0_128x128",
    "async_q6_k_64x32", "async_q6_k_64x64", "async_q6_k_128x128",
    "async_q8_0_64x32", "async_q8_0_64x64", "async_q8_0_128x128",
    "async_q2_0_64x32", "async_q2_0_64x64", "async_q2_0_128x128") ++
    (1 to 4).map(n => s"tiled_mxfp4_j$n")
  private val common = Seq("kernels.cu" -> products, "rows_stacked.cu" -> stacks,
    "kv_q8.cu" -> Seq("attend_kv_q8_d64"), "kv_q8_paged.cu" -> Seq("attend_paged_kv_q8_d64", "merge_paged_kv_q8"),
    "attention_paged.cu" -> Seq("attention_once_paged_g1_e2"), "kv_q8_heads.cu" -> Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"))
  test("every module expands its in-jar headers on a machine without CUDA") {
    for file <- common.map(_._1) ++ Seq("tensor.cu", "attention.cu") do
      val source = Kernels.sourceOf(file)
      assert(!source.contains("#include \""), file)
      assert(source.contains("sink_div"), file)
      if Set("kernels.cu", "rows_stacked.cu", "tensor.cu")(file) then assert(source.contains("mx_half_scale"), file)
  }
  /** One module to compile for one target, and the entry points it must have. */
  private final case class Job(target: CompileTarget, file: String, names: Seq[String], defines: Map[String, String] = Map.empty)

  test("NVRTC emits all dispatch symbols for every capability of the installed compiler") {
    val available = Try(Nvrtc.supportedArchs.getOrElse(Seq(52, 61, 75, 80))).toOption
    assume(available.isDefined, "requires the CUDA runtime compiler")
    val jobs = available.get.map(arch => CompileTarget(arch / 10, arch % 10)).flatMap { target =>
      common.map((file, names) => Job(target, file, names)) ++
        Option.when(target.hasIntegerTensorCores)(Job(target, "tensor.cu", tiles)) ++
        (if target.hasAsyncCopies then Seq(
          Job(target, "attention.cu", Seq("attend_batch_d64", "attend_wide_rows_d512")),
          Job(target, "attention.cu", Seq("attend_batch_paged_d64", "attend_wide_paged_rows_d512"), Map("PAGED_ROWS" -> "1")))
        else Nil) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "8", "Q8_WIDTH" -> "64")) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "4", "Q8_WIDTH" -> "80")) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "4", "Q8_WIDTH" -> "96"))
    }
    // NVRTC compiles independent programs on several threads at once ("Thread Safety" in its
    // documentation); one thread took five minutes for the twelve targets of CUDA 13.
    val pool = Executors.newFixedThreadPool(Runtime.getRuntime.availableProcessors)
    try
      given ExecutionContext = ExecutionContext.fromExecutor(pool)
      val compiled = jobs.map(job => Future(Nvrtc.compile(Kernels.sourceOf(job.file), job.file, job.target, job.defines).ptx))
      for (job, ptx) <- jobs.zip(compiled.map(Await.result(_, Duration.Inf))) do
        for name <- job.names do assert(ptx.contains(s".entry $name("), clues(job.target, job.file, name))
        if job.target.major * 10 + job.target.minor < 61 then assert(!ptx.contains("dp4a."), clues(job.target, job.file))
    finally pool.shutdownNow(): Unit
  }
