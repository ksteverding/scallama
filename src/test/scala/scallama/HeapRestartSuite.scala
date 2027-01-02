package scallama

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit

/** The heap a dense split asks for and the one restart that carries it. */
class HeapRestartSuite extends munit.FunSuite:
  import HeapRestart.Decision
  private val GiB = 1L << 30

  private def probe(mode: String, env: Map[String, Option[String]]): (Int, String) =
    val builder = Fixtures.testJvm("scallama.HeapRestartProbe", mode)
    for name <- Seq("SCALLAMA_HEAP", "SCALLAMA_LAUNCHER", "SCALLAMA_VECTOR_RECORD", "SCALLAMA_VECTOR") do builder.environment().remove(name)
    env.foreach { (name, value) => value.foreach(builder.environment().put(name, _): Unit) }
    val child = builder.start()
    try
      assertWaited(child.waitFor(25, TimeUnit.SECONDS), s"the $mode probe did not finish")
      child.exitValue() -> new String(child.getInputStream.readAllBytes(), UTF_8)
    finally if child.isAlive then { child.destroyForcibly().waitFor(); () }

  test("a heap larger than the address space cannot prompt a restart"):
    assertEquals(HeapRestart.decide(Long.MaxValue, 1L, Some(GiB), false, false), Decision.Refuse)
    assertEquals(HeapRestart.decide(GiB, 1L, Some(4 * GiB), false, false, Long.MaxValue), Decision.Refuse)

  test("a load that fits the heap asks for no restart") {
    assertEquals(HeapRestart.decide(6 * GiB, 6 * GiB, Some(100 * GiB), false, false), Decision.Fits)
    assertEquals(HeapRestart.decide(5 * GiB, 6 * GiB, None, false, true), Decision.Fits)
  }

  test("a larger heap adds collection headroom, rounds up to whole GiB, and never exceeds three quarters of host memory") {
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, Some(20 * GiB), false, false), Decision.Restart(15 * GiB))
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, Some(20 * GiB - 1), false, false), Decision.Refuse)
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, None, false, false), Decision.Refuse)
    // Mapped processor weights share host memory with the heap, so they count in the bound.
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, Some(20 * GiB), false, false, mapped = 1L), Decision.Refuse)
  }

  test("a user's heap limit and an already restarted process keep the refusal") {
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, Some(100 * GiB), true, false), Decision.Refuse)
    assertEquals(HeapRestart.decide(12 * GiB, 6 * GiB, Some(100 * GiB), false, true), Decision.Refuse)
  }

  test("the seen 32B split asks for the packed heap and a 64 GB host refuses the wide one") {
    val limit = 5730000000L
    val free = 5680000000L
    val packed = 11480000000L
    val wide = 43210000000L
    val live = limit - free + packed
    assertEquals(HeapRestart.decide(live, limit, Some(183240000000L), false, false), Decision.Restart(14 * GiB))
    assertEquals(HeapRestart.decide(live, limit, Some(14 * GiB - 1), false, false), Decision.Refuse)
    val wideLive = limit - free + wide
    assertEquals(HeapRestart.decide(wideLive, limit, Some(64_000_000_000L), false, false), Decision.Refuse)
    assertEquals(HeapRestart.decide(wideLive, limit, Some(183240000000L), false, false), Decision.Restart(51 * GiB))
  }

  test("the boundary writes the heap once for the launcher and exits with the restart status") {
    val at = Files.createTempDirectory("heap").resolve("record.need")
    val (status, said) = probe("demand", Map(
      "SCALLAMA_LAUNCHER" -> Some("1"),
      "SCALLAMA_VECTOR_RECORD" -> Some(at.toString),
    ))
    assertEquals(status, VectorModule.RestartStatus, said)
    assert(said.contains("starting again with a larger heap"), said)
    assertEquals(Files.readString(Path.of(at.toString + ".heap")), "15g")
  }

  test("a user heap, a restarted process and a host too small keep the refusal") {
    val at = Files.createTempDirectory("heap").resolve("record.need")
    val user = probe("demand", Map(
      "SCALLAMA_LAUNCHER" -> Some("1"),
      "SCALLAMA_VECTOR_RECORD" -> Some(at.toString),
      "SCALLAMA_HEAP" -> Some("3g"),
    ))
    assertEquals(user._1, 0, user._2)
    assert(!Files.exists(Path.of(at.toString + ".heap")))
    val restarted = probe("demand", Map("SCALLAMA_VECTOR_RECORD" -> Some(at.toString)))
    assertEquals(restarted._1, 0, restarted._2)
    val short = probe("short-host", Map(
      "SCALLAMA_LAUNCHER" -> Some("1"),
      "SCALLAMA_VECTOR_RECORD" -> Some(at.toString),
    ))
    assertEquals(short._1, 0, short._2)
    assert(!Files.exists(Path.of(at.toString + ".heap")))
  }
