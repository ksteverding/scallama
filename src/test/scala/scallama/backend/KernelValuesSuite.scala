package scallama.backend

import scallama.model.inkling2.Inkling2Mix
import scala.io.Source
import scala.util.Using

/** Read the constants where the kernels use them, without loading a CUDA driver. */
class KernelValuesSuite extends munit.FunSuite:
  private def numbers(file: String, pattern: String): List[Double] =
    val source = Using.resource(Source.fromResource(s"kernels/$file"))(_.mkString)
    pattern.r.findAllMatchIn(source).map(_.group(1).toDouble).toList

  private def number(file: String, pattern: String): Double =
    numbers(file, pattern).headOption.getOrElse(fail(s"missing $pattern in $file"))

  test("Inkling 2 mixes states and gates messages with the same RMS epsilon"):
    assertEquals(number("loop.cu", """(?m)^#define\s+STATE_EPS\s+(\S+)f$"""), Inkling2Mix.StateEps)

  test("sigmoid routing adds the same epsilon to the sum of the chosen shares"):
    assertEquals(number("expert_route.cuh", """Sigmoid\s*\?\s*sum\s*\+\s*(\S+)\s*:"""), Routing.ShareEps)

  test("both precisions of the n-gram gate use the processor's score floor"):
    assertEquals(number("streams.cu", """fmax\(fabs\(s\),\s*([^)]+)\)"""), CpuStreams.NgramFloor)
    assertEquals(number("streams.cu", """fmaxf\(fabsf\(s\),\s*(\S+)f\)"""), CpuStreams.NgramFloor)

  test("NemoChonk normalizes queries and keys with the same epsilon"):
    assertEquals(number("nemo_delta.cu", """nemo_warp_total\(ss\)\s*\+\s*(\S+)\);""").toFloat, CpuDelta.MultiUpdateQkEps)

  test("GPT-OSS bounds the gate above and the linear input on both sides"):
    val limit = Activation.GptOssLimit.toDouble
    assertEquals(number("common.cu", """fminf\(g,\s*(\S+)f\)"""), limit)
    assertEquals(number("common.cu", """fminf\((\S+)f,\s*fmaxf\("""), limit)
    assertEquals(number("common.cu", """fmaxf\((\S+)f,\s*up\)"""), -limit)

  test("the Q8 cache packs a scale and one code per lane in a GGUF block"):
    import scallama.gguf.GgmlType
    assertEquals(number("common.cu", """#define\s+WARP\s+(\d+)"""), GgmlType.Q8Values.toDouble)
    assertEquals(number("kv_q8_pack.cuh", """p\[(\d+) \+ lane\]"""), GgmlType.Q8ScaleBytes.toDouble)
    assertEquals(number("kv_q8_pack.cuh", """\(i / WARP\) \* (\d+)"""), GgmlType.Q8Bytes.toDouble)

  test("the NemoChonk mixer advances one position by the model's stream count"):
    val strides = numbers("nemo_streams.cu", """\(i / dim\) \* (\d+) \* dim""")
    assertEquals(strides, List.fill(2)(scallama.model.NemoConfig.StreamCount.toDouble))
