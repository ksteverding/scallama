package scallama.cuda

import scallama.{CardSuite, Fixtures, SoftCard}
import scala.util.{Try, Using}

class SignedDotSuite extends CardSuite:
  // The first compile of kernels.cu on a host takes the driver's whole translation of the PTX
  // when the card is newer than the toolkit (56 to 78 s on an RTX 5060 of a rented host), far
  // beyond munit's 30 s.
  override val cardLimit: scala.concurrent.duration.Duration = scala.concurrent.duration.Duration(5, "min")

  private val ScalarTarget = CompileTarget(6, 0)
  private lazy val supportsCompute60 = Try(Nvrtc.supportedArchs).toOption.flatten.exists(_.contains(60))
  private val probe = """
    |extern "C" __global__ void signed_dot_probe(int* words) {
    |    int* v = words + 5 * threadIdx.x;
    |    v[3] = dot4_i8_scalar(v[0], v[1], v[2]);
    |    v[4] = dot4_i8(v[0], v[1], v[2]);
    |}
    |""".stripMargin

  private def compile(target: CompileTarget): String =
    Nvrtc.compile(Kernels.sourceOf("kernels.cu") + "\n" + probe, "signed_dot_probe.cu", target).ptx

  test("NVRTC emits compute_60 signed-dot dispatch without DP4A") {
    assume(supportsCompute60, "requires NVRTC with compute_60 support")
    val ptx = compile(ScalarTarget)
    assert(ptx.contains(".target sm_60"))
    assert(ptx.contains(".entry signed_dot_probe("))
    assert(!ptx.contains("dp4a."))
  }

  test("NVRTC emits a signed byte instruction with no unresolved dot product on capable targets") {
    assume(!SoftCard.present, SoftCard.Reason)
    val target = Try(Nvrtc.supportedArchs).toOption.flatten.flatMap(_.find(_ >= 61))
    assume(target.nonEmpty, "requires NVRTC with a DP4A target")
    val arch = target.get
    val compiled = Nvrtc.compile(Kernels.sourceOf("i8_rows.cuh") + "\n" + probe, "signed_dot_probe.cu",
      CompileTarget(arch / 10, arch % 10), device = true)
    assert(compiled.ptx.contains("dp4a.s32.s32"))
    assert(!compiled.ptx.contains("__dp4a"))
    assert(compiled.device.exists(_.nonEmpty))
  }

  test("signed-dot dispatch and scalar code match the host with 32-bit wraparound") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // Include -128 in both operands, unequal lane values, and wrapping sums in both directions.
    val cases = Seq(
      (0x807fff01, 0x7f8002ff, 19),
      (0x04fd02ff, 0xfb0607f8, -103),
      (0x80808080, 0x80808080, Int.MaxValue),
      (0x7f7f7f7f, 0x80808080, Int.MinValue),
      (0, 0x90807060, -997),
    )
    Using.resource(Driver()) { driver =>
      // A card older than compute 6.0 (Maxwell) cannot load code built for 6.0; it runs the scalar
      // dispatch anyway, under its own target.
      val loadsScalar = driver.target.major * 10 + driver.target.minor >= ScalarTarget.major * 10 + ScalarTarget.minor
      val targets = Seq(driver.target) ++ Option.when(supportsCompute60 && loadsScalar)(ScalarTarget)
      for target <- targets.distinct do
        val module = driver.loadModule(compile(target))
        try
          val words = cases.flatMap((a, b, acc) => Seq(a, b, acc, 0, 0)).toArray
          val buf = driver.alloc(words.length * 4L)
          try
            driver.upload(buf, words)
            module.kernel("signed_dot_probe").launch(1, 1, cases.size)(buf)
            driver.download(buf, words)
          finally driver.free(buf)
          for ((a, b, acc), i) <- cases.zipWithIndex do
            val dot = (0 until 32 by 8).map(shift => (a >>> shift).toByte * (b >>> shift).toByte).sum
            val expected = (acc.toLong + dot).toInt
            assertEquals(words(5 * i + 3), expected, clues(target, "scalar", a, b, acc))
            assertEquals(words(5 * i + 4), expected, clues(target, "dispatch", a, b, acc))
        finally module.unload()
    }
  }
