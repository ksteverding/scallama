package scallama.cuda

import scala.concurrent.duration.*
import scala.util.Try

/** Compile the same sources and check the launch signatures without a driver or card. */
class NemoSourceSuite extends munit.FunSuite:
  override val munitTimeout = 10.minutes

  test("NVRTC builds the NemoChonk modules for each supported compute capability") {
    val available = Try(Nvrtc.supportedArchs).toOption
    assume(available.isDefined, "requires NVRTC")
    val targets = available.get.getOrElse(Seq(52, 61, 75, 80))
    assert(targets.nonEmpty)
    println(s"NVRTC ${Nvrtc.version} targets ${targets.mkString(" ")}")
    for arch <- targets do
      val target = CompileTarget(arch / 10, arch % 10)
      def check(file: String, entries: Map[String, Int]): Unit =
        val compiled = Nvrtc.compile(Kernels.sourceOf(file), file, target, device = true)
        val params = KernelCode.parameters(compiled.ptx)
        for (entry, count) <- entries do
          assertEquals(params.get(entry), Some(count), clues(target, file, entry))
      check("nemo_streams.cu", Map("nemo_read" -> 5, "nemo_write" -> 7, "nemo_pack" -> 8))
      check("nemo_experts.cu", Map("nemo_route_logit" -> 6, "nemo_shares" -> 3, "nemo_relu_squared" -> 2))
      check("nemo_attention.cu", Map("nemo_scores" -> 10, "nemo_choose" -> 6, "nemo_attend" -> 12,
        "nemo_index" -> 10, "nemo_cutoff" -> 6, "nemo_refine" -> 10, "nemo_select" -> 6,
        "nemo_attend_tiles" -> 9, "nemo_attend_reduce" -> 9))
      check("nemo_delta.cu", Map("nemo_delta_conv" -> 6, "nemo_delta_prepare" -> 9,
        "nemo_delta_prepare_bounded" -> 10, "nemo_delta_rule" -> 8, "nemo_delta_finish" -> 5))
  }

  test("NVRTC builds the products of expert pairs for every format that has them") {
    val available = Try(Nvrtc.supportedArchs).toOption
    assume(available.isDefined, "requires NVRTC")
    val lowest = available.get.fold(52)(_.min)
    for (format, defines) <- KernelRows.PairFormats do
      val compiled = Nvrtc.compile(Kernels.sourceOf("expert_pairs.cu"), "expert_pairs.cu", CompileTarget(lowest / 10, lowest % 10), defines, device = true)
      assertEquals(KernelCode.parameters(compiled.ptx).get("expert_pairs"), Some(6), clues(format, lowest))
  }
