package scallama

import java.nio.file.{Files, Path}
import java.nio.file.attribute.PosixFilePermissions
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** A card and two builds that report known rates. The fastest sample of a bench is
  * deliberately unrepresentative, and the two widths prefer different settings.
  */
class ChoicesScriptSuite extends munit.FunSuite:
  private def executable(path: Path, body: String): Unit =
    Files.writeString(path, "#!/bin/bash\nset -eu\n" + body)
    Files.setPosixFilePermissions(path, PosixFilePermissions.fromString("rwxr-xr-x")): Unit

  private val engine = """
[[ $1 == bench && " $* " == *" --model tiny "* && " $* " == *" --backend cuda "* ]]
[[ " $* " == *" --requests 1,4 "* && " $* " == *" --parallel 4 "* ]]
[[ " $* " == *" --tokens 40 "* && " $* " == *" --runs 5 "* ]]
[[ -z ${SCALLAMA_ATTENTION:-} ]]
build=${0##*/}
way=${SCALLAMA_POWER_LIMIT:-auto}
echo "$build $way $SCALLAMA_CACHE_DIR" >> "$TRACE"
echo "Model weights: 12345 bytes"
state="not throttled"
if [[ $way == throttled ]]; then
  if [[ -e $TRACE.ignore ]]; then rm "$TRACE.ignore"; else state=throttled; fi
fi
echo "power limit: assuming $state under load (as asked for)"
echo "Generating for several requests at once, 40 tokens each:"
for width in 1 4; do
  if [[ $width == 4 && $way == throttled && -e $TRACE.stop ]]; then exit 0; fi
  case $width-$way in
    1-throttled) v=100 ;;
    1-*)         v=80 ;;
    4-free)      v=200 ;;
    4-*)         v=180 ;;
  esac
  if [[ $build == old && $way == auto ]]; then v=$((v / 2)); fi
  for i in 1 2 3 4 5; do
    rate=$v
    if [[ $i == 2 ]]; then rate=$((2*v)); fi
    echo "    $width requests run $i: $rate.00 tokens/s"
  done
  echo "  $width requests: $((2*v)).0 tokens/s in total  low $v.00 high $((2*v)).00 spread 50.000% median $v.00"
done
echo "In short: one request 1.0 tokens/s, 4 requests $v.0 tokens/s in total"
"""

  private val folder = FunFixture[Path](_ => {
    val dir = Files.createTempDirectory("choices")
    executable(dir.resolve("nvidia-smi"), """
case "$*" in
  *temperature*) echo 40 ;;
  *memory.used*) echo 0 ;;
  *compute-apps*) if [[ -e $TRACE.busy ]]; then echo 123; fi ;;
  *) echo Fake-Card ;;
esac
""")
    for name <- Seq("old", "new") do executable(dir.resolve(name), engine)
    dir
  }, dir => Using.resource(Files.walk(dir))(_.iterator.asScala.toList.reverse.foreach(Files.delete(_))))

  private def run(dir: Path, success: Boolean, extra: String*): String =
    val selected = if extra.contains("--starts") || extra.contains("--only") || extra.contains("--estimate") then Nil else Seq("--only", "POWER_LIMIT")
    val command = Seq("tools/measure/choices.sh", "tiny", dir.resolve("out").toString,
      "--engine", dir.resolve("new").toString, "--tokens", "40", "--seconds-per-run", "10") ++ selected ++ extra
    val report = dir.resolve("report")
    val builder = ProcessBuilder(command*).redirectErrorStream(true).redirectOutput(report.toFile)
    val env = builder.environment()
    env.put("PATH", s"$dir:${sys.env("PATH")}")
    env.put("TRACE", dir.resolve("trace").toString)
    env.put("SCALLAMA_ATTENTION", "rows")
    env.put("SCALLAMA_POWER_LIMIT", "free")
    val process = builder.start()
    try
      assertWaited(process.waitFor(30, TimeUnit.SECONDS), "choices.sh timed out")
      val output = Files.readString(report)
      assertEquals(process.exitValue() == 0, success, output)
      output
    finally if process.isAlive then process.destroyForcibly().waitFor(): Unit

  private def calls(dir: Path): List[String] =
    Files.readAllLines(dir.resolve("trace")).asScala.toList.map(_.split(" ", 3).take(2).mkString(" "))

  private def rows(dir: Path): Set[String] =
    Files.readString(dir.resolve("out/results.tsv")).linesIterator.drop(1).toSet

  private val ways = List("throttled", "free").flatMap(v => List("auto", v, v, "auto"))

  folder.test("choices estimates before starting and alternates builds in both orders of a comparison") { dir =>
    val old = dir.resolve("old").toString
    val estimate = run(dir, true, "--old", old, "--estimate", "--only", "POWER_LIMIT")
    assert(estimate.contains("160 s"), estimate)
    assert(!Files.exists(dir.resolve("trace")))
    val report = run(dir, true, "--old", old)
    assert(report.contains("160 s"), report)
    assertEquals(calls(dir), ways.flatMap(v => List(s"old $v", s"new $v")))
    val caches = Files.readAllLines(dir.resolve("trace")).asScala.groupMap(_.takeWhile(_ != ' '))(_.split(" ", 3).last)
    assert(caches("old").toSet.intersect(caches("new").toSet).isEmpty)
    val results = rows(dir)
    assertEquals(Files.readAllLines(dir.resolve("out/elapsed.tsv")).size(), 5)
    assertEquals(results.size, 8)
    assert(results.contains("new\tPOWER_LIMIT\tthrottled\t1\t80.00\t100.00\t20.00"), results)
    assert(results.contains("new\tPOWER_LIMIT\tfree\t4\t180.00\t200.00\t10.00"), results)
    assert(results.contains("new\tPOWER_LIMIT\tfree\t1\t80.00\t80.00\t0.00"), results)
    assert(results.contains("old\tPOWER_LIMIT\tthrottled\t1\t40.00\t100.00\t60.00"), results)
  }

  folder.test("choices retries only incomplete work and refuses a different workload on resume") { dir =>
    val stop = Files.createFile(dir.resolve("trace.stop"))
    run(dir, false)
    assertEquals(calls(dir), List("new auto", "new throttled"))
    Files.delete(stop)
    run(dir, false, "--context", "4096")
    assertEquals(calls(dir), List("new auto", "new throttled"))
    val report = run(dir, true)
    assert(report.contains("70 s"), report)
    assertEquals(calls(dir), "new auto" :: "new throttled" :: ways.tail.map(v => s"new $v"))
    val results = rows(dir)
    assertEquals(results.size, 4)
    run(dir, true)
    assertEquals(rows(dir), results)
    assertEquals(calls(dir).size, 9)
    executable(dir.resolve("new"), engine + "\n")
    run(dir, false)
    assertEquals(calls(dir).size, 9)
  }

  folder.test("both forced benches must report the requested route") { dir =>
    Files.createFile(dir.resolve("trace.ignore"))
    run(dir, true)
    val skipped = rows(dir).filter(_.contains("\tthrottled\t"))
    assertEquals(skipped.size, 2)
    assert(skipped.forall(_.contains("not taken")), skipped)
    val best = Files.readString(dir.resolve("out/best.tsv"))
    assert(!best.contains("throttled") && best.contains("free"), best)
    assert(Files.readString(dir.resolve("out/elapsed.tsv")).contains("not taken"))
  }

  private val server = """
[[ $1 == serve && " $* " == *" --port 0 "* ]]
if [[ " $* " == *" --parallel 1 "* ]]; then
  mkdir "$SCALLAMA_CACHE_DIR/measured"
  if [[ " $* " == *" --assistant auto "* ]]; then export MODE=qwen4-nextn; else export MODE=none; fi
  if [[ ! -e $TRACE.servers ]]; then export FIRST_START=1; fi
  echo "$MODE $SCALLAMA_CACHE_DIR" >> "$TRACE.servers"
  printf 'row warps test\t2\n' > "$SCALLAMA_CACHE_DIR/measured/plan"
else
  [[ " $* " == *" --parallel 4 "* && " $* " == *" --assistant off "* ]]
fi
exec python3 -u - <<'PY'
import http.server, json, os
lookup = os.getenv("SCALLAMA_LOOKUP", "auto")
class Server(http.server.BaseHTTPRequestHandler):
    def reply(self, **data):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        assert self.path == "/stats"
        count = os.stat(os.environ["TRACE"]).st_size if lookup == "1" else 0
        mode = os.getenv("MODE", "none")
        drafted = 0 if mode == "none" or os.path.exists(os.environ["TRACE"]+".stop") else os.stat(os.environ["TRACE"]).st_size
        self.reply(backend="cuda:Fake-Card", assistant_mode=mode, slots=dict(configured=1),
                   tokens=dict(lookup_drafted=count, drafted=drafted, drafts_accepted=drafted//2))
    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert data["max_tokens"] == 40 and data["messages"][0]["role"] == "user"
        with open(os.environ["TRACE"], "a") as f:
            print(lookup, file=f)
        short = lookup == "1" and os.path.exists(os.environ["TRACE"] + ".short")
        speed = 80 if os.getenv("FIRST_START") else 100
        self.reply(choices=["answer"], timings=dict(tokens_per_second=speed), usage=dict(prompt_tokens=23, completion_tokens=39 if short else 40))
server = http.server.ThreadingHTTPServer(("localhost", 0), Server)
print(f"serving tiny on cuda:Fake-Card (context 2048, up to 4 requests together) at http://localhost:{server.server_port}/v1")
server.serve_forever()
PY
"""

  folder.test("lookup uses ordinary serving and times the whole reply from every client") { dir =>
    executable(dir.resolve("new"), server)
    run(dir, true, "--only", "LOOKUP=1")
    // A warming and five timed runs, one request then four.
    assertEquals(calls(dir), List("auto", "1", "1", "auto").flatMap(v => List.fill(6 * (1 + 4))(v)))
    assertEquals(rows(dir).map(_.split("\t")(3)), Set("1", "4"))
    assertEquals(Files.readAllLines(dir.resolve("out/best.tsv")).size(), 3)
  }

  folder.test("a route used only for warm-up earns no rate") { dir =>
    executable(dir.resolve("new"), server.replace("lookup_drafted=count", "lookup_drafted=10"))
    run(dir, true, "--only", "LOOKUP=1")
    assertEquals(rows(dir).count(_.contains("not taken")), 2)
  }

  folder.test("different numbers of tokens do not earn a rate or an elapsed time comparison") { dir =>
    executable(dir.resolve("new"), server)
    Files.createFile(dir.resolve("trace.short"))
    run(dir, true, "--only", "LOOKUP=1")
    assertEquals(Files.readAllLines(dir.resolve("out/best.tsv")).size(), 1)
    assert(rows(dir).exists(_.contains("unequal tokens")))
    assert(Files.readString(dir.resolve("out/elapsed.tsv")).contains("unequal tokens"))
  }

  folder.test("an occupied rented card stops the step before the engine starts") { dir =>
    Files.createFile(dir.resolve("trace.busy"))
    assert(run(dir, false).contains("another compute process"))
    assert(!Files.exists(dir.resolve("trace")))
    assert(!Files.exists(dir.resolve("out/0000.json")))
  }

  folder.test("the default decoder list costs fewer than 100 processes a build") { dir =>
    val report = run(dir, true, "--estimate")
    val choices = report.linesIterator.drop(1).toList
    val processes = 4 * choices.size
    assert(processes > 0 && processes < 100, report)
    assertEquals(processes, 48)
    assert(report.contains(s"$processes processes per build"), report)
    assert(!choices.exists(_.matches("(AOT|HEAP|CACHE_DIR|VECTOR.*|SERVE_.*)=.*")), report)
    assert(!Files.exists(dir.resolve("trace")))
  }

  folder.test("the estimate covers the inventory with all model families present") { dir =>
    val table = Path.of("docs/internal/choices.md")
    val names = if Files.exists(table) then
      "SCALLAMA_([A-Z_0-9]+)".r.findAllMatchIn(Files.readString(table)).map(_.group(1)).toSet
    else Set("PRODUCTS", "ROW_WARPS", "ENCODER_ATTENTION")
    val report = run(dir, true, "--estimate", "--only", names.toVector.sorted.mkString(","),
      "--encoder", "encoder", "--moe", "experts", "--split", "split", "--draft", "draft",
      "--vision", "pictures", "--image", "photo", "--audio", "sound", "recording", "--video", "clips", "film")
    assert(report.contains("PRODUCTS=rows tiny prompt"))
    assert(report.contains("ENCODER_ATTENTION=portable encoder embed"))
    val listed = report.linesIterator.drop(1).map(_.takeWhile(_ != '=')).toSet
    assertEquals(listed, names)
  }

  folder.test("first starts retry cold, require drafting after warm-up and summarize process medians") { dir =>
    executable(dir.resolve("new"), server)
    val args = Seq("--starts", "2", "--assistant", "paired")
    val stop = Files.createFile(dir.resolve("trace.stop"))
    assert(run(dir, false, args*).contains("no assistant proposals after warm-up"))
    assert(Files.readString(dir.resolve("out/summary.tsv")).contains("tiny\tnone\t2\t"))
    Files.delete(stop)
    run(dir, true, args*)
    val summary = Files.readAllLines(dir.resolve("out/summary.tsv")).asScala
    assertEquals(summary.size, 3)
    assert(summary(1).startsWith("new\ttiny\tnone\t2\t90.00\t20.00\t1\t1\t80.00,100.00\t"), summary)
    assert(summary(2).startsWith("new\tpaired\tqwen4-nextn\t2\t100.00\t0.00"), summary)
    run(dir, true, args*)
    val starts = Files.readAllLines(dir.resolve("trace.servers")).asScala
    assertEquals(starts.map(_.split(" ").head).toList, List("none", "qwen4-nextn", "none", "qwen4-nextn", "qwen4-nextn"))
    assertEquals(starts.map(_.split(" ").last).distinct.size, 5)
  }
