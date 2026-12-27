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
      check("nemo_experts.cu", Map("nemo_shares" -> 3, "nemo_relu_squared" -> 2))
      check("nemo_attention.cu", Map("nemo_scores" -> 10, "nemo_choose" -> 6, "nemo_attend" -> 12,
        "nemo_index" -> 10, "nemo_cutoff" -> 6, "nemo_refine" -> 10, "nemo_select" -> 6,
        "nemo_attend_tiles" -> 9, "nemo_attend_reduce" -> 9))
      check("nemo_delta.cu", Map("nemo_delta_conv" -> 6, "nemo_delta_prepare" -> 9, "nemo_delta_rule" -> 8, "nemo_delta_finish" -> 5))
  }

  test("the CUDA loader checks the storage of the stream, router and recurrent weights") {
    import java.lang.foreign.MemorySegment
    import scallama.gguf.{GgmlType, TensorInfo}
    val data = MemorySegment.ofArray(new Array[Byte](64))
    for (name, shape) <- Seq("hc_attn_read" -> IArray(3), "ffn_gate_inp" -> IArray(4, 4),
        "ssm_conv1d" -> IArray(4, 4), "ssm_norm" -> IArray(4), "attn_q" -> IArray(4, 4)) do
      val t = TensorInfo(s"blk.1.$name.weight", shape, GgmlType.F16, data)
      val error = intercept[IllegalArgumentException](CudaNemo.checkWeight(t))
      assert(error.getMessage.contains(t.name), error.getMessage)
      CudaNemo.checkWeight(t.copy(tpe = GgmlType.F32))
    for tpe <- Seq(GgmlType.BF16, GgmlType.F16) do CudaNemo.checkWeight(TensorInfo("blk.1.hc_ffn_mix.weight", IArray(3, 3), tpe, data))
    for tpe <- Seq(GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0) do
      CudaNemo.checkWeight(TensorInfo("blk.1.attn_q.weight", IArray(4, 256), tpe, data))
    CudaNemo.checkWeight(TensorInfo("blk.3.indexer.proj.weight", IArray(4, 256), GgmlType.Q4_K, data))
  }
