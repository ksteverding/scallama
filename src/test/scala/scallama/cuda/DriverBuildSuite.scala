package scallama.cuda

/** What is kept of measurements names the driver's build and every setting of the row products. */
class DriverBuildSuite extends munit.FunSuite:
  test("the build is read from the proprietary and the open kernel module's line, and nothing from other text") {
    assertEquals(DriverBuild.of("NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.196.07  Wed Oct  7 19:57:28 UTC 2026"), Some("580.196.07"))
    assertEquals(DriverBuild.of("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.71.05  Release Build  (builder)"), Some("595.71.05"))
    assertEquals(DriverBuild.of("NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  580.95.05  Release Build"), Some("580.95.05"))
    assertEquals(DriverBuild.of("no driver here"), None)
  }

  test("the encoder's key tells apart the warps of a row tile") {
    val plain = EncoderImages.rows(Some(2), Some(8), None, None)
    assertNotEquals(EncoderImages.rows(Some(2), Some(8), Some(4), None), plain)
    assertNotEquals(EncoderImages.rows(Some(2), Some(8), Some(4), None), EncoderImages.rows(Some(2), Some(8), Some(2), None))
  }
