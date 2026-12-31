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
    "bf16_qkv_bias_row", "bf16_bias_residual_row", "add_qkv_bias_row", "expert_route", "expert_route_exact", "expert_route_sigmoid", "expert_gated_quantize", "expert_gated_bias", "expert_mix_bias", "attention", "attention_f16", "causal_softmax_f16", "attention_merge", "norm_quantize_half") ++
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
    "crew_q8_0_1x4", "crew_q8_0_2x4", "crew_q8_0_3x4",
    "async_q2_0_64x32", "async_q2_0_64x64", "async_q2_0_128x128") ++
    (1 to 4).map(n => s"tiled_mxfp4_j$n")
  // The formats that are compiled only for a model that has them (`Kernels.added`), and with them the rest.
  private val added = KernelRows.Added.values.toSeq.flatMap(_.formats.map(KernelRows.symbol))
  private val everyGroup = KernelRows.Added.values.map(_.define -> "1").toMap
  private val addedProducts = added.flatMap(f => Seq(s"matmul_$f", s"dequant_$f") ++ integer.map(i => s"matmul_${f}_i8_$i"))
  private val addedWide = added.flatMap(f => integer.map(i => s"matmul_${f}_i16_$i"))
  private val addedTiles = added.flatMap(f => Seq("", "_t2", "_t4").flatMap(t => Seq(s"few_${f}_i8$t", s"few_${f}_i8_grouped$t")) ++
    Seq(s"gemm_${f}_i8_c1", s"gemm_${f}_i8_c2", s"grouped_$f", s"tiled_${f}_j1", s"tiled_${f}_j4", s"tiled_${f}_short")) :+ "async_iq4_nl_128x128"
  private val addedWideTiles = added.flatMap(f => Seq("", "_t2", "_t4").flatMap(t => Seq(s"few_${f}_i16$t", s"few_${f}_i16_grouped$t")))
  private val common = Seq("kernels.cu" -> (products ++ addedProducts), "rows_stacked.cu" -> stacks, "expert_down.cu" -> Seq("rewrite_down"),
    "kv_q8.cu" -> Seq("attend_kv_q8_d64"), "kv_q8_paged.cu" -> Seq("attend_paged_kv_q8_d64", "merge_paged_kv_q8"),
    "attention_paged.cu" -> Seq("attention_once_paged_g1_e2"), "kv_q8_heads.cu" -> Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"))
  test("every module expands its in-jar headers on a machine without CUDA") {
    for file <- common.map(_._1) ++ Seq("tensor.cu", "attention.cu", "attention_q8.cu") do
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
      common.map((file, names) => Job(target, file, names, if file == "kernels.cu" then everyGroup else Map.empty)) ++
        Option.when(target.hasIntegerTensorCores)(Job(target, "tensor.cu", tiles ++ addedTiles, everyGroup)) ++
        // With 16-bit inputs the instructions change at 6.1 and 8.0 only.
        Option.when(Set((5, 2), (6, 1), (8, 0), (9, 0), (12, 0))((target.major, target.minor)))(
          Job(target, "kernels.cu", if target.hasIntegerTensorCores then addedWide ++ addedWideTiles else addedWide, everyGroup.updated("WIDE_INPUT", "1"))) ++
        (if target.hasAsyncCopies then Seq(
          Job(target, "attention.cu", Seq("attend_batch_d64", "attend_batch_wide_d256", "attend_wide_rows_d512")),
          Job(target, "attention.cu", Seq("attend_batch_paged_d64", "attend_batch_wide_paged_d256", "attend_wide_paged_rows_d512"), Map("PAGED_ROWS" -> "1")),
          Job(target, "attention_q8.cu", Seq("attend_q8k_d256")))
        else Nil) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "8", "Q8_WIDTH" -> "64")) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "4", "Q8_WIDTH" -> "80")) :+
        Job(target, "kv_q8_heads.cu", Seq("attend_kv_q8_heads", "attend_paged_kv_q8_heads"), Map("Q8_HEADS" -> "4", "Q8_WIDTH" -> "96")) :++
        // A looped model's attention for the heads of Inkling 2 Mini and of the tiny model: for rows everywhere, on tiles where there are async copies.
        Seq(LoopAttention.Heads(128, 3, 16), LoopAttention.Heads(16, 2, 16)).map { heads =>
          val kernels = if target.hasAsyncCopies then Seq("loop_attend_rows", "loop_attend_tiles") else Seq("loop_attend_rows")
          Job(target, LoopAttention.File, kernels, heads.input(target.hasAsyncCopies).defines)
        }
    }
    for (job, ptx) <- compiled(jobs) do
      for name <- job.names do assert(ptx.contains(s".entry $name("), clues(job.target, job.file, name))
      if job.target.major * 10 + job.target.minor < 61 then assert(!ptx.contains("dp4a."), clues(job.target, job.file))
      if job.file == LoopAttention.File && !job.target.hasAsyncCopies then assert(!ptx.contains(".entry loop_attend_tiles("), clues(job.target))
  }

  /** Every job with its PTX. NVRTC compiles independent programs on several threads at once
    * ("Thread Safety" in its documentation); one thread took five minutes for the twelve targets of CUDA 13.
    */
  private def compiled(jobs: Seq[Job]): Seq[(Job, String)] =
    val pool = Executors.newFixedThreadPool(Runtime.getRuntime.availableProcessors)
    try
      given ExecutionContext = ExecutionContext.fromExecutor(pool)
      val running = jobs.map(job => Future(Nvrtc.compile(Kernels.sourceOf(job.file), job.file, job.target, job.defines).ptx))
      jobs.zip(running.map(Await.result(_, Duration.Inf)))
    finally pool.shutdownNow(): Unit

  test("each group of added formats compiles alone, with all entry points of its own formats and none of another group's") {
    assume(Try(Nvrtc.supportedArchs).isSuccess, "requires the CUDA runtime compiler")
    val modules = Seq(("kernels.cu", Map.empty[String, String], addedProducts),
      ("kernels.cu", Map("WIDE_INPUT" -> "1"), addedWide ++ addedWideTiles), ("tensor.cu", Map.empty[String, String], addedTiles))
    val jobs = for group <- KernelRows.Added.values.toSeq; (file, defines, names) <- modules yield
      group -> Job(CompileTarget(8, 6), file, names, defines.updated(group.define, "1"))
    for ((group, job), (_, ptx)) <- jobs.zip(compiled(jobs.map(_._2))) do
      val own = job.names.filter(name => group.formats.exists(tpe => name.contains(KernelRows.symbol(tpe))))
      assertEquals(job.names.filter(name => ptx.contains(s".entry $name(")), own, clues(group, job.file, job.defines))
  }
