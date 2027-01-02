package scallama.model

import scallama.assertWaited
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scallama.Device

/** Tests the calibration/statistics helpers, Step 3 CPU micro-benchmark at Qwen3.5-4B width,
  * synthetic end-to-end execution of `WatchWordExperiment.runAll`, and the one-command script
  * `tools/jacobian/watch_eval.sh`.
  */
class WatchWordExperimentSuite extends munit.FunSuite:
  test("rocAuc, spearman, workspaceBand and farAtRecall match exact mathematical values") {
    assertEqualsDouble(WatchWordExperiment.rocAuc(Seq(true, true, false, false), Seq(0.9, 0.8, 0.2, 0.1)), 1.0, 1e-12)
    assertEqualsDouble(WatchWordExperiment.rocAuc(Seq(true, true, false, false), Seq(0.1, 0.2, 0.8, 0.9)), 0.0, 1e-12)
    assertEqualsDouble(WatchWordExperiment.rocAuc(Seq(true, false), Seq(0.5, 0.5)), 0.5, 1e-12)
    assert(WatchWordExperiment.rocAuc(Seq(true, true), Seq(0.1, 0.2)).isNaN)

    assertEqualsDouble(WatchWordExperiment.spearman(Seq(1.0, 2.0, 3.0, 4.0), Seq(10.0, 20.0, 30.0, 40.0)), 1.0, 1e-12)
    assertEqualsDouble(WatchWordExperiment.spearman(Seq(1.0, 2.0, 3.0, 4.0), Seq(40.0, 30.0, 20.0, 10.0)), -1.0, 1e-12)
    assert(WatchWordExperiment.spearman(Seq(1.0, 1.0, 1.0), Seq(1.0, 2.0, 3.0)).isNaN)

    // Qwen3.5-4B has 32 layers (target 31): workspace band [10..25] (16 layers).
    assertEquals(WatchWordExperiment.workspaceBand(32, 31), (10 to 25).toIndexedSeq)
    // Qwen3.5-0.8B has 24 layers (target 23): workspace band [8..19] (12 layers).
    assertEquals(WatchWordExperiment.workspaceBand(24, 23), (8 to 19).toIndexedSeq)

    val (thr, far) = WatchWordExperiment.farAtRecall(Seq(10.0, 8.0, 6.0, 4.0, 2.0), Seq(9.0, 5.0, 3.0, 1.0), 0.80)
    assertEqualsDouble(thr, 4.0, 1e-12)
    assertEqualsDouble(far, 0.5, 1e-12)
  }

  test("WatchWordExperiment.runAll executes all four parts end-to-end on synthetic fixture and verifies algebraic z-score parity") {
    LensWatchSuite.withWordModel { (modelPath, lensPath, _) =>
      val synthTrials = Vector(
        WatchWordExperiment.TrialCase("t1-en", "en", "g1", "target",  " alpha"),
        WatchWordExperiment.TrialCase("t2-zh", "zh", "g1", "control", " alpha"),
      )
      val synthNeutral = Vector(
        WatchWordExperiment.NeutralPassage("n-en", "en", " alpha beta"),
        WatchWordExperiment.NeutralPassage("n-zh", "zh", " alpha beta"),
      )
      val synthHops = Vector(
        WatchWordExperiment.ChineseHop("h1", " alpha", "protest", "beta"),
        WatchWordExperiment.ChineseHop("h2", " alpha", "beta", "quiet"),
      )
      val result = WatchWordExperiment.runAll(
        modelRef = modelPath.toString,
        lensPath = lensPath,
        device = Device.Cpu,
        maxGenTokens = 3,
        maxGenLensPositions = 3,
        maxNeutralPositions = 2,
        benchTokens = 4,
        benchPairs = 1,
        trialLimit = 2,
        neutralLimit = 1,
        chineseHopLimit = 2,
        englishWords = Vector("protest", "censorship", "quiet"),
        chineseWords = Vector("beta", "quiet"),
        trialCases = synthTrials,
        neutralPassages = synthNeutral,
        chineseHops = synthHops,
      )
      assertEquals(result("backend").str, "cpu")
      assertEquals(result("part1_first_trial").arr.length, 2)
      assert(result("part2_calibration")("english")("grid").arr.nonEmpty)
      assert(result("part3_chinese_matrices")("two_hop_jacobian_lens")("items").arr.length == 2)
      val p4 = result("part4_step3_measurement")
      assert(p4("samples").num.toInt > 0)
      assert(p4("max_zscore_algebraic_error").num < 1e-4, p4("max_zscore_algebraic_error"))
      val summary = WatchWordExperiment.formatSummary(result)
      assert(summary.contains("Part 1: First-trial known cases"), summary)
      assert(summary.contains("Part 2: Ordinary-text false-alarm calibration"), summary)
      assert(summary.contains("Part 3: Do published matrices read Chinese words?"), summary)
      assert(summary.contains("Part 4: Step 3 directional probe measurement"), summary)
    }
  }

  test("Step 3 CPU directional probe micro-benchmark at Qwen3.5-4B width (dim=2560, 16 workspace layers) runs cleanly") {
    val bench = WatchWordExperiment.cpuProbeMicroBench(dim = 2560, layerCount = 16, wordCounts = Seq(1, 10, 32, 64), controls = 32, iters = 100)
    val rows = bench("results").arr
    assertEquals(rows.length, 4)
    for row <- rows do
      val w = row("words").num.toInt
      val cosUs = row("method_a_cosine_us_per_token").num
      val zUs = row("method_b_control_z_us_per_token").num
      assert(cosUs > 0.0 && zUs > 0.0, row.render())
      Console.err.println(f"[step3-cpu-microbench dim=2560 layers=16] words=$w%2d  cosine=${cosUs}%6.1f us/tok (${row("memory_bytes_method_a").num.toLong / 1024} KiB)  control-z=${zUs}%6.1f us/tok (${row("memory_bytes_method_b").num.toLong / 1024} KiB)")
  }

  test("tools/jacobian/watch_eval.sh is executable and prints usage on --help") {
    val script = Path.of("tools/jacobian/watch_eval.sh")
    assert(Files.isExecutable(script), s"$script must be executable")
    val proc = ProcessBuilder("bash", script.toString, "--help").redirectErrorStream(true).start()
    try
      val out = new String(proc.getInputStream.readAllBytes(), UTF_8)
      assertWaited(proc.waitFor(20, TimeUnit.SECONDS), "watch_eval.sh --help hung")
      assertEquals(proc.exitValue(), 2, out)
      assert(out.contains("usage: tools/jacobian/watch_eval.sh MODEL LENS_GGUF"), out)
    finally if proc.isAlive then proc.destroyForcibly().waitFor(): Unit
  }
