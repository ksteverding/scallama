package scallama

import java.nio.file.{Files, Path}
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** The measurement scripts as a missing baseline or another checkout's engine shows them.
  * Each case runs the script in a checkout made for it, with stand-ins for the programs and
  * the engine.
  */
class MeasureScriptsSuite extends munit.FunSuite:
  private val root = Path.of("").toAbsolutePath

  private val folder = FunFixture[Path](
    _ => Files.createTempDirectory("measure"),
    dir => Using.resource(Files.walk(dir))(_.iterator.asScala.toList.reverse.foreach(Files.deleteIfExists(_))),
  )

  private def executable(path: Path, text: String): Unit =
    Files.createDirectories(path.getParent)
    Files.writeString(path, text)
    Files.setPosixFilePermissions(path, PosixFilePermissions.fromString("rwxr-xr-x")): Unit

  private def run(directory: Path, command: Seq[String], environment: Map[String, String]): (Int, String) =
    val builder = ProcessBuilder(command*).directory(directory.toFile).redirectErrorStream(true)
    for name <- Seq("SCALLAMA_SCRATCH", "MODELS", "RECORD", "BENCH_FAIL", "LOSS", "COMMIT", "CUDA_VISIBLE_DEVICES", "NOISY", "TRACE") do builder.environment().remove(name): Unit
    for (name, value) <- environment do builder.environment().put(name, value): Unit
    val process = builder.start()
    val said    = String(process.getInputStream.readAllBytes())
    val ended   = process.waitFor(120, TimeUnit.SECONDS)
    if !ended then process.destroyForcibly(): Unit
    (if ended then process.exitValue() else -1, said)

  private def checkout(dir: Path, scripts: Seq[String], name: String = "checkout"): Path =
    val at      = Files.createDirectories(dir.resolve(name))
    val measure = Files.createDirectories(at.resolve("tools/measure"))
    val readers = if scripts.contains("against.sh") then Seq("rates.awk", "plans.awk") else Seq.empty
    for script <- scripts ++ readers do Files.copy(root.resolve("tools/measure").resolve(script), measure.resolve(script))
    Files.createDirectories(measure.resolve("prompts"))
    Files.writeString(measure.resolve("prompts/short.txt"), "hi")
    at

  private def stubs(dir: Path): Path =
    val bin = Files.createDirectories(dir.resolve("stubs"))
    executable(bin.resolve("nvidia-smi"), "#!/bin/bash\ncase \"$*\" in *clocks*) echo \"1500, 50, 99.90, 100.00, 0x0000000000000004\" ;; *temperature*) echo cool >> \"$TRACE\"; echo 50 ;; *) echo Fake-Card ;; esac\n")
    executable(bin.resolve("git"), "#!/bin/bash\nexit 127\n")
    bin

  // The engine as against.sh drives it: a warm-up, then one timed run at each width a process.
  // The five processes give the samples 10, 5, 9.95, 9.90 and 10 in turn; NOISY lowers the
  // fourth at that width, and CONTRADICT makes the third process's report disagree with itself.
  // A checkout holding a file .slow is a build that is 10% slower.
  private def engine(at: Path): Unit =
    executable(at.resolve("bin/scallama"), """#!/bin/bash
if [[ $1 == list ]]; then
  more=', {"name": "mistral:7b"}'; [[ -z ${NO_MISTRAL:-} ]] || more=""
  echo "[{\"name\": \"granite4.2:8b\"}, {\"name\": \"gemma2:9b\"}, {\"name\": \"gemma4:12b\"}, {\"name\": \"qwen3:0.6b\"}$more]"; exit 0
fi
if [[ " $* " == *" --help "* ]]; then
  echo "--tokens N --requests N --runs N Report fields: model weight bytes, individual runs, low, high, spread and median."; exit 0
fi
[[ $1 == bench && ${BENCH_FAIL:-0} == 0 ]] || exit 1
if [[ " $* " != *" --tokens "* ]]; then
  [[ $SCALLAMA_AOT == warm && " $* " != *" ${WARM_FAIL:-none} "* ]] || exit 1
  if [[ -n ${SCALLAMA_CACHE_DIR:-} ]]; then
    mkdir -p "$SCALLAMA_CACHE_DIR/jvm"; rm -f "$SCALLAMA_CACHE_DIR"/jvm/*.aot; pwd > "$SCALLAMA_CACHE_DIR/jvm/$(basename "$PWD").aot"
  fi
  rm -f .sample; echo "warm ${*: -3:1}" >> "$TRACE"; exit 0
fi
[[ $SCALLAMA_AOT == use && $SCALLAMA_LOOKUP == 0 && " $* " == *" --runs 1 "* ]] || exit 1
[[ " $* " == *" --tokens 1500 "* && " $* " == *" --requests 1,2,4 "* ]] || exit 1
k=$(( $(cat .sample 2>/dev/null || echo 0) + 1 )); echo "$k" > .sample
echo time >> "$TRACE"
echo "Q4_K 256 x 512: row-wise kernels up to 12 rows, float16 beyond"
echo "   12 rows    0.00$k ms"
echo "one unseeded request: stock"
echo "one unseeded request: stock"
if [[ $k == 3 && ${CHANGE_PLAN:-0} == 1 ]]; then
  echo "attention, 16 heads on 8 of 128: row by row"
else
  echo "attention, 16 heads on 8 of 128: one kernel"
fi
echo "Model weights: ${BYTES:-100} bytes"
echo "Generating for several requests at once, ${HEADER_TOKENS:-1500} tokens each:"
for n in 1 2 4; do
  samples=(10 5 9.95 9.90 10)
  if [[ -f .slow ]]; then samples=(9 5 8.95 8.90 9); fi
  if [[ $n == ${NOISY:-0} ]]; then samples[3]=9; fi
  rate=${samples[k-1]}; low=$rate; high=$rate; spread=0.000; median=$rate
  if [[ $n == 2 && $k == 5 && ${CONTRADICT:-} == missing ]]; then :
  else echo "    $n requests run 1: $rate tokens/s"; fi
  if [[ $n == 2 && ${CONTRADICT:-} == duplicate ]]; then echo "    2 requests run 1: 10 tokens/s"; fi
  if [[ $n == 2 && $k == 3 ]]; then
    case ${CONTRADICT:-} in
      low) low=9.80 ;;
      high) high=10.10 ;;
      spread) spread=1.000 ;;
      rate) median=10.00 ;;
    esac
  fi
  echo "  $n requests: $high tokens/s in total low $low high $high spread $spread% median $median"
done
""")

  private def environment(dir: Path, stub: Path, extra: (String, String)*): Map[String, String] =
    Map("PATH" -> s"$stub:${sys.env("PATH")}", "SCALLAMA_SCRATCH" -> dir.resolve("scratch").toString, "MODELS" -> "granite4.2:8b",
      "TRACE" -> dir.resolve("trace").toString) ++ extra

  // What the engine and the card were asked, in order, since the trace was last emptied.
  private def traced(dir: Path): List[String] =
    val trace = dir.resolve("trace")
    val lines = if Files.exists(trace) then Files.readAllLines(trace).asScala.toList else Nil
    Files.deleteIfExists(trace): Unit
    lines

  // One warm-up, then five processes of one run each, the card cooled before each: the kept
  // figures and the ones compared with them are of the kind a merge comparison takes (R20).
  private val oneSampleAProcess = "warm granite4.2:8b" :: List.fill(5)(List("cool", "time")).flatten

  private def baseline(at: Path, rows: String): Path =
    val kept = at.resolve("tools/measure/fixtures/one-request/Fake-Card.tsv")
    Files.createDirectories(kept.getParent)
    Files.writeString(kept, rows)
    kept

  private def row(model: String, one: Int = 10, two: Int = 10, four: Int = 10, bytes: Int = 100): String =
    s"$model\t$one\t2026-01-01\tabc\t$two\t$four\t$bytes\t$one\t$one\t0\t$two\t$two\t0\t$four\t$four\t0\t5\tplain\n"

  folder.test("against.sh refuses a card with no baseline and says how to record one") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh"), environment(dir, stubs(dir)))
    assertNotEquals(status, 0, said)
    assert(said.contains("no figures kept for Fake-Card"), said)
    assert(said.contains("--record"), said)
  }

  folder.test("against.sh --record writes a first baseline") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh", "--record"), environment(dir, stubs(dir)))
    assertEquals(status, 0, said)
    assert(said.contains("recording a first baseline"), said)
    assert(!said.contains("kernel plans differ"), said)
    val kept = at.resolve("tools/measure/fixtures/one-request/Fake-Card.tsv")
    assert(Files.isRegularFile(kept), said)
    val rows = Files.readAllLines(kept)
    assertEquals(rows.size(), 1)
    val fields = rows.get(0).split("\t").toSeq
    assertEquals(fields.take(2), Seq("granite4.2:8b", "9.95"))
    assertEquals(fields.drop(3), (Seq("export", "9.95", "9.95", "100") ++ Seq.fill(3)(Seq("9.90", "10.00", "1.000")).flatten) :+ "5" :+ "plain")
    assertEquals(traced(dir), oneSampleAProcess)
  }

  folder.test("against.sh reports a changed plan without counting timing noise or repeated lines") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir), "CHANGE_PLAN" -> "1")
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh", "--record"), env)
    assertEquals(status, 0, said)
    assert(said.contains("kernel plans differ"), said)
    assert(said.contains("candidate.3") && said.contains("row by row") && said.contains("one kernel"), said)
    assert(!said.contains("Q4_K") && !said.contains("unseeded") && !said.contains(" ms"), said)
  }

  folder.test("bench comparisons name both builds and ignore varying memory figures") { dir =>
    def report(build: String, family: String, warps: Int, held: Double): String =
      val path = dir.resolve(s"sample.$build.1")
      val _ = Files.writeString(path, s"""Q4_K single-row kernels: $family
rows of 3840 Q4_0 weights, a few input rows: $warps warps to a row
grouped Q4_K/Q4_K/Q6_K 2048 x 768 8 of 128 bias=false, mean rows per expert: at 8 use ${8 * warps} slots
decoded weights: $held of 21.81 GB kept for good, 0.58 GB for the others in turn
""")
      path.toString
    val left = report("main", "stock", 2, 5.66)
    val right = report("candidate", "16-bit inputs", 4, 5.67)
    val (status, said) = run(dir, Seq("awk", "-f", root.resolve("tools/measure/plans.awk").toString, left, right), Map.empty)
    assertEquals(status, 0, said)
    assert(said.contains("main.1  Q4_K single-row kernels: stock"), said)
    assert(said.contains("candidate.1  rows of 3840") && said.contains("4 warps"), said)
    assert(said.contains("main.1  grouped Q4_K") && said.contains("at 8 use 16 slots"), said)
    assert(said.contains("candidate.1  grouped Q4_K") && said.contains("at 8 use 32 slots"), said)
    assert(!said.contains("decoded weights"), said)
  }

  folder.test("against.sh stops when the warm-up bench fails") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    baseline(at, row("granite4.2:8b"))
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh"), environment(dir, stubs(dir), "BENCH_FAIL" -> "1"))
    assertNotEquals(status, 0, said)
    assert(said.contains("warm-up bench"), said)
  }

  folder.test("against.sh refuses a model with no kept row") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    baseline(at, row("another"))
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh"), environment(dir, stubs(dir)))
    assertNotEquals(status, 0, said)
    assert(said.contains("nothing kept for Fake-Card"), said)
  }

  folder.test("old figures need recording again and each long-run width can fail") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    val model = env("MODELS")
    val kept = baseline(at, s"$model\t10.0\t2026-01-01\tabc\n")
    val (old, message) = run(at, cmd, env)
    assertNotEquals(old, 0)
    assert(message.contains("old format, record again"), message)
    val (recorded, report) = run(at, cmd :+ "--record", env.updated("COMMIT", "reference"))
    assertEquals(recorded, 0, report)
    assertEquals(Files.readString(kept).trim.split("\t").slice(3, 6).toSeq, Seq("reference", "9.95", "9.95"))
    for n <- Seq(1, 2, 4) do
      baseline(at, row(model, if n == 1 then 11 else 10, if n == 2 then 11 else 10, if n == 4 then 11 else 10))
      val (status, said) = run(at, cmd, env)
      assertNotEquals(status, 0, said)
      val losses = said.linesIterator.filter(_.toLowerCase.endsWith(" lost")).toList
      assertEquals(losses.size, 1, said)
      assert(losses.head.contains(s"$n request(s)"), said)
  }

  folder.test("the smallest kept weights are compared and recording requires a steady single request") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    val rows = row("large", bytes = 900) + row("granite4.2:8b") + row("qwen3:0.6b", bytes = 50)
    val kept = baseline(at, rows)
    val (status, said) = run(at, cmd :+ "--smallest", env)
    assertEquals(status, 0, said)
    assert(said.contains("granite4.2:8b, 4 request") && !said.contains("large") && !said.contains("qwen3:0.6b"), said)
    for args <- Seq(cmd, cmd :+ "--record") do
      val (status, said) = run(at, args, env.updated("NOISY", "1"))
      assertEquals(status, 4, said)
      assert(said.linesIterator.exists(l => l.contains("1 request(s)") && l.contains("not decisive")), said)
      assertEquals(Files.readString(kept), rows)
    val (recorded, report) = run(at, cmd :+ "--record", env.updated("NOISY", "2"))
    assertEquals(recorded, 0, report)
    val recordedRow = Files.readAllLines(kept).asScala.find(_.startsWith(env("MODELS"))).get
    assertEquals(recordedRow.split("\t").slice(10, 13).toList, List("9.00", "10.00", "10.000"))
    assert(Files.readString(kept).contains(row("large", bytes = 900)))
  }

  folder.test("one request keeps its scatter limit and a median loss takes precedence") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    // For a median of 10, the kept middle three span exactly 3%, then 4%.
    for (low, spread, result) <- Seq(("9.70", "3", 0), ("9.60", "4", 4)) do
      baseline(at, row(env("MODELS")).replaceFirst("100\t10\t10\t0", s"100\t$low\t10\t$spread"))
      val (status, said) = run(at, cmd, env)
      assertEquals(status, result, said)
    baseline(at, row(env("MODELS"), one = 11))
    val (status, said) = run(at, cmd, env.updated("NOISY", "1"))
    assertEquals(status, 1, said)
    assert(said.linesIterator.exists(l => l.contains("1 request(s)") && l.contains("LOST")), said)
  }

  folder.test("a wider loss must exceed the tolerance and the middle-three spread on each side") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    // The candidate median is 9.95. Against 19.90 its loss is exactly 50%.
    for width <- Seq(2, 4) do
      val median = if width == 2 then 4 else 5
      val low = if width == 2 then 10 else 13
      for (reference, lower, spread, tolerance, verdict) <- Seq(
          ("10", "10", "0", "3", "within"),
          ("11", "11", "0", "3", "not decisive"),     // candidate spread is 10%
          ("19.90", "9.95", "50", "3", "not decisive"),
          ("19.90", "19.90", "0", "50", "within"),
          ("19.90", "18", "9.548", "3", "lost")) do
        val fields = row(env("MODELS")).trim.split("\t").toVector.updated(median, reference)
          .updated(low, lower).updated(low + 1, reference).updated(low + 2, spread)
        baseline(at, fields.mkString("\t") + "\n")
        val (status, said) = run(at, cmd, env ++ Map("NOISY" -> width.toString, "LOSS" -> tolerance))
        assertEquals(status, if verdict == "lost" then 1 else 0, said)
        assert(said.linesIterator.exists(l => l.contains(s"$width request(s)") && l.endsWith(s"  $verdict")), said)
  }

  folder.test("migration keeps unselected old rows and compares only current rows") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    val oldBest = "large\t10\ttoday\told\t10\t10\t900\t10\t0\t10\t0\t10\t0\n"
    val legacy = "older\t10\ttoday\told\n"
    val twoRuns = row("twoSamples").stripSuffix("\t5\tplain\n") + "\n"
    val withLookup = row("lookup").stripSuffix("\tplain\n") + "\n"
    val kept = baseline(at, oldBest + legacy + twoRuns + withLookup + "granite4.2:8b\t10\ttoday\told\n")
    assertEquals(run(at, cmd :+ "--record", env)._1, 0)
    assert(Files.readString(kept).contains(oldBest + legacy + twoRuns + withLookup))
    for args <- Seq(cmd, cmd :+ "--smallest") do
      val (status, said) = run(at, args, env - "MODELS")
      assertEquals(status, 0, said)
      for name <- Seq("large", "older", "twoSamples", "lookup") do assert(said.contains(s"$name: old format, record again"), said)
      assert(said.contains("granite4.2:8b, 4 request(s)"), said)
  }

  folder.test("the model too small to time has only to run") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir), "MODELS" -> "qwen3:0.6b", "NOISY" -> "1")
    baseline(at, row("qwen3:0.6b", one = 11))
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh"), env)
    assertEquals(status, 0, said)
    assert(said.contains("-9.55%") && said.contains("too small to time"), said)
    assertNotEquals(run(at, Seq("bash", "tools/measure/against.sh"), env.updated("BENCH_FAIL", "1"))._1, 0)
    val (other, report) = run(at, Seq("bash", "tools/measure/against.sh"), env.updated("BYTES", "200"))
    assertEquals(other, 1, report)
    assert(report.contains("different weights under the same name, record again"), report)
  }

  folder.test("recording adds the models that decide a merge to what is kept") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir)) - "MODELS"
    val kept = baseline(at, row("large", bytes = 900) + row("granite4.2:8b"))
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh", "--record"), env.updated("NO_MISTRAL", "1"))
    assertEquals(status, 0, said)
    val names = Files.readAllLines(kept).asScala.map(_.takeWhile(_ != '\t')).toSet
    assertEquals(names, Set("large", "granite4.2:8b", "gemma2:9b", "gemma4:12b"))
  }

  folder.test("a merge is decided by four mid-size models, and the smallest model has only to run") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val main = checkout(dir, Seq("common.sh"), "main"); engine(main)
    val rows = row("granite4.2:8b") + row("qwen3:0.6b", bytes = 50)
    val kept = baseline(at, rows)
    val env = environment(dir, stubs(dir), "SCALLAMA_CACHE_DIR" -> dir.resolve("cache").toString) - "MODELS"
    val cmd = Seq("bash", "tools/measure/against.sh", "--smallest", kept.toString, main.toString)
    val (status, said) = run(at, cmd, env)
    assertEquals(status, 0, said)
    val deciding = List("mistral:7b", "gemma2:9b", "granite4.2:8b", "gemma4:12b")
    assert(deciding.forall(model => said.contains(s"$model, 1 request(s)")) && !said.contains("qwen3:0.6b, "), said)
    assert(said.contains("qwen3:0.6b runs on the candidate (not timed)"), said)
    assert(said.contains("mistral:7b: no current figure kept for Fake-Card, compared with main only"), said)
    for build <- Seq("main", "candidate") do
      assert(said.contains(s"gemma4:12b, the card during the samples of $build: up to 50 degrees, 100 W of 100 W, power cap in 5 of 5 readings"), said)
    assertEquals(traced(dir).filter(_.startsWith("warm")), deciding.flatMap(model => List.fill(2)(s"warm $model")) :+ "warm qwen3:0.6b")
    assertEquals(run(at, cmd, env.updated("NO_MISTRAL", "1"))._1, 3)
    assertNotEquals(run(at, cmd, env.updated("WARM_FAIL", "qwen3:0.6b"))._1, 0)
    Files.writeString(at.resolve(".slow"), "")
    val (slower, report) = run(at, cmd, env)
    assertEquals(slower, 1, report)
    for model <- deciding do
      assert(report.linesIterator.exists(l => l.contains(s"$model, 1 request(s)") && l.contains(", main ") && l.endsWith("LOST")), report)
    // Level with main and 9.55% under the kept figure: the kept figure decides too.
    Files.delete(at.resolve(".slow"))
    baseline(at, rows.replaceFirst("granite4.2:8b\t10\t", "granite4.2:8b\t11\t").replaceFirst("100\t10\t10\t0", "100\t11\t11\t0"))
    val (under, kind) = run(at, cmd, env)
    assertEquals(under, 1, kind)
    assert(kind.linesIterator.exists(l => l.contains("granite4.2:8b, 1 request(s)") && l.contains(", kept ") && l.endsWith("LOST")), kind)
    assert(!kind.linesIterator.exists(l => l.contains(", main ") && l.endsWith("LOST")), kind)
  }

  folder.test("a repointed tag or a contradictory range cannot supply a comparison") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    val cmd = Seq("bash", "tools/measure/against.sh")
    val rows = row(env("MODELS"))
    val kept = baseline(at, rows)
    for (key, value, message) <- Seq(("BYTES", "200", "different weights under the same name, record again"),
        ("CONTRADICT", "spread", "contradictory"), ("CONTRADICT", "rate", "contradictory"),
        ("CONTRADICT", "low", "contradictory"), ("CONTRADICT", "high", "contradictory"),
        ("CONTRADICT", "missing", "contradictory"), ("CONTRADICT", "duplicate", "contradictory"), ("HEADER_TOKENS", "200", "contradictory")) do
      val (status, said) = run(at, cmd, env.updated(key, value))
      assertEquals(status, 1, said)
      assert(said.contains(message), said)
      assertEquals(Files.readString(kept), rows)
    baseline(at, rows.replaceFirst("100\t10\t10\t0", "100\t6\t10\t0"))
    val (status, said) = run(at, cmd, env)
    assertEquals(status, 1, said)
    assert(said.contains("invalid figures"), said)
    baseline(at, rows.replaceFirst("plain", "lookup"))
    val (marked, report) = run(at, cmd, env)
    assertEquals(marked, 1, report)
    assert(report.contains("invalid figures"), report)
  }

  folder.test("a median loss fails even when the fastest run falls within tolerance") { dir =>
    val at = checkout(dir, Seq("common.sh", "against.sh")); engine(at)
    val env = environment(dir, stubs(dir))
    baseline(at, row(env("MODELS")).replaceFirst("\t10\t", "\t10.28\t")
      .replaceFirst("100\t10\t10", "100\t10.28\t10.28"))
    val (status, said) = run(at, Seq("bash", "tools/measure/against.sh"), env)
    assertEquals(status, 1, said)
    assert(said.linesIterator.exists(l => l.contains("1 request(s)") && l.contains("LOST")), said)
    assertEquals(traced(dir), oneSampleAProcess)
  }

  folder.test("table and power propagate a failed benchmark") { dir =>
    val at = checkout(dir, Seq("common.sh", "table.sh", "power.sh"))
    executable(at.resolve("bin/scallama"), "#!/bin/bash\necho 'requested tokens exceed context'; exit 17\n")
    for (script, spec) <- Seq("table" -> "tiny:test:128", "power" -> "tiny:test:4:128") do
      val (status, said) = run(at, Seq("bash", s"tools/measure/$script.sh", spec), environment(dir, stubs(dir)))
      assertEquals(status, 17, said)
      assert(said.contains("requested tokens exceed context"), said)
  }

  folder.test("readme returns the failing bench status and diagnostic at either end of the table") { dir =>
    val at = checkout(dir, Seq("common.sh", "readme.sh"))
    Files.writeString(at.resolve("tools/measure/prompts/long.txt"), "hello")
    executable(at.resolve("bin/scallama"), """#!/bin/bash
if [[ $1 == bench && $3 == "$FAIL_MODEL" ]]; then echo "bench context error" >&2; exit 17; fi
echo 'run 3: 10 tokens/s'
""")
    for model <- Seq("qwen3:0.6b", "qwen3:14b") do
      val (status, said) = run(at, Seq("bash", "tools/measure/readme.sh"),
        environment(dir, stubs(dir), "FAIL_MODEL" -> model, "SHORT_MODELS" -> "tiny", "LONG_MODELS" -> "tiny"))
      assertEquals(status, 17, said)
      assert(said.contains("bench context error"), said)
  }

  folder.test("stop_engines leaves an engine of another checkout running") { dir =>
    val at        = checkout(dir, Seq("common.sh"))
    val elsewhere = Files.createDirectories(dir.resolve("elsewhere"))
    def start(cwd: Path) =
      ProcessBuilder("bash", "-c", "while :; do sleep 1; done", "scallama.Main").directory(cwd.toFile).start()
    val mine  = start(at)
    val other = start(elsewhere)
    try
      assert(mine.isAlive && other.isAlive, "the test engines did not stay up")
      val stub = stubs(dir)
      executable(stub.resolve("pgrep"), s"#!/bin/bash\nprintf '%s\\n' ${mine.pid()} ${other.pid()}\n")
      val harness = s""". tools/measure/common.sh
echo "ROOT=$$ROOT"
echo "mine=$$(readlink -f /proc/${mine.pid()}/cwd)"
echo "other=$$(readlink -f /proc/${other.pid()}/cwd)"
stop_engines
"""
      val (status, said) = run(at, Seq("bash", "-c", harness),
        Map("PATH" -> s"$stub:${sys.env("PATH")}", "SCALLAMA_SCRATCH" -> dir.resolve("scratch").toString))
      assertEquals(status, 0, said)
      assert(mine.waitFor(5, TimeUnit.SECONDS), s"the engine of this checkout was not stopped: $said")
      assert(other.isAlive, s"an engine of another checkout was stopped: $said")
    finally
      mine.destroyForcibly(): Unit
      other.destroyForcibly(): Unit
  }
