package scallama.cuda

import java.lang.foreign.Arena
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.jdk.CollectionConverters.*
import scala.util.{Random, Using}
import scallama.{ExpertFixture, Fixtures}
import scallama.backend.Measuring
import scallama.gguf.GgmlType

class SingletonPassSuite extends munit.FunSuite:
  // The default 30 s are too short on slow cards: 34 to 48 s on a GTX 1650 and a Tesla P100 (11 Dec).
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private val directory = FunFixture[Path](_ => Files.createTempDirectory("scallama-singleton"),
    root => Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete)))

  private def probe(root: Path, mode: String, recording: Boolean): List[String] =
    val process = Fixtures.testJvm("scallama.cuda.SingletonPassProbe", mode)
    val env = process.environment()
    env.keySet().removeIf(_.startsWith("SCALLAMA_"))
    env.put("SCALLAMA_CACHE_DIR", root.resolve("store").toString)
    if recording then
      env.put("CUDA_HOME", root.toString)
      if mode != "unidentified" then env.put("SCALLAMA_TEST_CUDA_FAILURE", "singleton"): Unit
      val _ = env.put("RECORDING_THERMAL_FLAG", root.resolve("hot").toString)
    val trace = root.resolve(mode)
    val child = process.redirectOutput(trace.toFile).start()
    try assert(child.waitFor(120, TimeUnit.SECONDS), "the singleton probe did not finish")
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    val lines = Files.readAllLines(trace).asScala.toList
    assertEquals(child.exitValue(), 0, lines.takeRight(40).mkString("\n"))
    lines

  directory.test("the backend launches both singleton profiles, changes graph identity and reports the switch across reloads") { root =>
    RecordingDriver.install(root)
    val trace = probe(root, "heat", recording = true)
    def calls(label: String) =
      assert(trace.contains(label), label)
      trace.dropWhile(_ != label).tail.takeWhile(_ != "end")
    assert(calls("wide graph").contains("replay"))
    assert(calls("first capped graph").contains("row warps 2"))
    assert(!calls("first capped graph").contains("replay"))
    assert(calls("seeded singleton").contains("row warps 4"))
    assert(calls("stable legacy singleton").contains("row warps 4"))
    probe(root, "restart", recording = true)
    probe(root, "tune", recording = true)
  }

  directory.test("a card without a UUID keeps calibration and power records in memory only") { root =>
    RecordingDriver.install(root)
    probe(root, "unidentified", recording = true)
    assert(Files.notExists(root.resolve("store").resolve("measured")))
  }

  directory.test("legacy stable Q8 and live singleton launches match their forced reductions bit for bit") { root =>
    assume(Fixtures.hasCuda, "needs CUDA")
    probe(root, "arithmetic", recording = false)
  }

object SingletonPassProbe:
  private val cols = 4096
  private val rows = 97
  private val format = GgmlType.Q8_0
  private val key = RowSharing.kept(format, cols, rows)
  private val wide = RowSharing.Chosen.all(4)
  private val capped = wide.withWay(1, RowSharing.Way.Rows(2))
  private val model = "singleton fixture"

  private def reports(gpu: CudaBackend, expected: String): Unit =
    for lines <- Seq(gpu.describe, gpu.afterWork) do require(lines.contains("one unseeded request: " + expected), lines.mkString("\n"))

  private final class Projection(gpu: CudaBackend, host: Arena, stable: Boolean):
    gpu.remembered(key + ", all tried") = (if stable then capped else wide).written
    gpu.remembered(key + ", capped singleton") = capped.written
    if stable then
      gpu.remembered(key + ", at work") = wide.written
      gpu.remembered(key + ", at work for") = "2 3"
    val weight = gpu.weight(ExpertFixture.quantized("projection", IArray(rows, cols), format, 417, host))
    gpu.calibrate(Seq(Seq(weight -> 1)), Measuring.AsKept)
    private val x = gpu.alloc(cols)
    private val y = gpu.alloc(rows)
    private val rng = Random(513)
    gpu.write(x, Array.fill(cols)(rng.nextFloat() - 0.5f), cols)
    def launch(): Unit = gpu.matmul(x, 1)(weight -> y)
    def bits(): Vector[Int] =
      launch()
      val output = new Array[Float](rows)
      gpu.read(y, 0, output)
      require(output.forall(_.isFinite))
      output.iterator.map(java.lang.Float.floatToRawIntBits).toVector
    def forced(warps: Int) =
      gpu.take(RowPlans.rowsOf(format, cols), 1, RowSharing.Way.Rows(warps).said)
      bits()

  private def opened(stable: Boolean = false, name: String = model)(run: (CudaBackend, Projection) => Unit): Unit =
    Using.resources(CudaBackend(model = Some(name), stableBatching = stable), Arena.ofConfined()) { (gpu, host) =>
      run(gpu, Projection(gpu, host, stable))
    }

  private def marked(label: String)(body: => Unit): Unit =
    println(label)
    body
    println("end")

  private def workUntil(gpu: CudaBackend)(done: => Boolean): Unit =
    val cache = gpu.kvCache(32, Seq(64))
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
    Iterator.from(0).takeWhile(_ => !done && System.nanoTime() < deadline).foreach { i =>
      gpu.unseededStep(gpu.foreseen("observed work", Seq(cache -> (i % 32)), () => ())(Thread.sleep(10)))
      gpu.passed(1, 1, 10000000L)
    }
    require(done, gpu.afterWork.mkString("\n"))

  def main(args: Array[String]): Unit =
    val (card, limit) = Using.resource(Driver())(driver => (driver.card, PowerLimit.setLimit(driver)))
    def stored = PowerLimit.store(Kept.byDefault, card, Some(model), limit)
    args.head match
      case "unidentified" =>
        require(card.endsWith("|unidentified"))
        val measurement = "test product route"
        Using.resource(CudaBackend(model = Some(model))) { gpu =>
          gpu.remembered(measurement) = "wide"
          require(gpu.remembered(measurement).contains("wide"))
          workUntil(gpu)(gpu.afterWork.exists(_.contains("did not throttle the card under load")))
        }
        Using.resource(CudaBackend(model = Some(model))) { gpu =>
          require(gpu.remembered(measurement).isEmpty)
          require(!gpu.describe.exists(_.contains("as seen with this model in an earlier run")))
        }
      case "heat" =>
        opened() { (gpu, projection) =>
          reports(gpu, "wide")
          workUntil(gpu)(stored.flatMap(_(PowerLimit.What)).flatMap(PowerLimit.read).contains(false))
          Files.createFile(Path.of(sys.env("RECORDING_THERMAL_FLAG")))
          workUntil(gpu)(PowerLimit.wasHot(stored))
          reports(gpu, "capped (changed from wide during this run)")
          val cache = gpu.kvCache(32, Seq(64))
          def step(i: Int) = gpu.foreseen("projection", Seq(cache -> i), () => ())(projection.launch())
          (0 until 5).foreach(step)
          marked("wide graph")(step(5))
          marked("first capped graph")(gpu.unseededStep(step(6)))
          marked("seeded singleton")(step(7))
        }
        Files.delete(Path.of(sys.env("RECORDING_THERMAL_FLAG")))
        opened(name = "model with no verdict")((gpu, _) => reports(gpu, "capped"))
        opened(stable = true)((gpu, p) => marked("stable legacy singleton")(gpu.stableDecode(p.launch())))
      case "restart" =>
        opened() { (gpu, _) =>
          reports(gpu, "capped")
          workUntil(gpu)(gpu.afterWork.exists(_.contains("restricted one-row choice was in use")))
          require(PowerLimit.wasHot(stored), "capped cool passes erased the heat record")
          require(stored.flatMap(_(PowerLimit.What)).flatMap(PowerLimit.read).contains(false))
        }
      case "tune" =>
        PowerLimit.Seen(true, 1, PowerLimit.Evidence.Count(1)).keep(stored)
        for winner <- Seq(false, true) do
          Using.resources(CudaBackend(model = Some(model), adapting = false), Arena.ofConfined()) { (gpu, host) =>
            val projection = Projection(gpu, host, stable = false)
            def one = gpu.tunables.filter(_.rows == 1)
            val baseline = one.head.chosen
            def rate() =
              projection.launch()
              val active = one.head.chosen
              Some(if winner && active == RowSharing.Way.Rows(1).said then 150.0 else if active == baseline then 100.0 else 90.0)
            val result = scallama.Tune.trials(1, one, _ => ())(rate, gpu.take, gpu.keepTaken)
            require(result == (1, if winner then 1 else 0))
          }
          opened() { (gpu, _) =>
            reports(gpu, if winner then "as tuned" else "capped")
            require(gpu.remembered(key + ", at work, by row") == Option.when(winner)("1:1:selected"))
          }
      case "arithmetic" =>
        PowerLimit.Seen(true, 1, PowerLimit.Evidence.Count(1)).keep(stored)
        opened() { (gpu, p) =>
          val ordinary = p.bits()
          val limited = gpu.unseededStep(p.bits())
          require(ordinary != limited)
          require(ordinary == p.forced(4) && limited == p.forced(2))
        }
        opened(stable = true) { (gpu, p) =>
          val restored = gpu.stableDecode(p.bits())
          require(restored == gpu.stableDecode(p.forced(4)))
          require(restored != gpu.stableDecode(p.forced(2)))
        }
