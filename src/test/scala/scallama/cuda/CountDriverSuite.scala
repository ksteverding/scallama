package scallama.cuda

import java.lang.foreign.Arena
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Fixtures, argMax}
import scallama.model.{Input, SlidingWindowFixture, Transformer}

/** One synchronous evaluation per output token. The prompt produces the first one.
  * Keep the ordered trace so a changed count can be followed to the individual call.
  */
class CountDriverSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  private def walk(root: Path, extra: Boolean = false): List[String] =
    val probe = Fixtures.testJvm("scallama.cuda.CountDriverProbe", if extra then "extra" else "plain")
    val env = probe.environment()
    env.keySet().removeIf(key => key.startsWith("SCALLAMA_") || key.startsWith("RECORDING_"))
    env.put("CUDA_VISIBLE_DEVICES", "")
    env.put("CUDA_HOME", root.toString)
    env.put("SCALLAMA_CACHE_DIR", "")
    env.put("SCALLAMA_TEST_CUDA_FAILURE", "decode")
    val trace = root.resolve("trace")
    val child = probe.redirectOutput(trace.toFile).start()
    try assert(child.waitFor(60, TimeUnit.SECONDS), "the recording JVM did not finish")
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
    val lines = Files.readAllLines(trace).asScala.toList
    assertEquals(child.exitValue(), 0, lines.takeRight(60).mkString("\n"))
    assert(lines.contains("finished"), "incomplete driver trace")
    val measured = lines.dropWhile(_ != "prompt").takeWhile(_ != "finished")
    assertEquals(measured.filter(line => line == "prompt" || line.startsWith("decode ")), CountDriverProbe.steps(extra))
    measured

  private def report(label: String, calls: List[String]): Unit =
    def count(kind: String) = calls.count(_.takeWhile(_ != ' ') == kind)
    def sizes(kind: String) =
      val bytes = calls.collect { case s"$op $size" if op == kind || op == kind + "-async" => size.toLong }
      s"${bytes.size}/${bytes.sum}B"
    println(s"$label  launches=${count("launch")} uploads=${sizes("upload")} downloads=${sizes("download")} " +
      s"waits=${count("wait")} allocations=${sizes("alloc")} frees=${count("free")} " +
      s"graphs=${count("graph")} nodes=${count("node")} replays=${count("replay")} replayed=${count("replayed")} updates=${count("update")}")

  // Five dense layers of fourteen launches each, then the last row, its norm and projection.
  private def kernels(rows: Int): List[String] =
    val norm = s"rms_norm ${rows}x1x1"
    val product = s"matmul_f32 2x${rows}x1"
    val kv = s"matmul_f32 1x${rows}x1"
    val layer = List(norm, product, kv, kv, s"prepare_qkv_f32 ${4 * rows}x1x1", s"attention 2x${rows}x1",
      product, "add 1x1x1", norm, product, product, "gated 1x1x1", product, "add 1x1x1")
    List.fill(5)(layer).flatten ++ List("copy_floats 1x1x1", "rms_norm 1x1x1", "matmul_f32 3x1x1")

  private def launches(rows: Int) = kernels(rows).map("launch " + _)

  test("count the driver's work for a dense prompt and each decode step") {
    val root = Files.createTempDirectory("count-driver")
    try
      RecordingDriver.install(root)
      val trace = walk(root)
      Files.write(Path.of("target/count-driver.trace"), trace.asJava): Unit
      def calls(label: String) = trace.dropWhile(_ != label).tail.takeWhile(_ != "end")
      CountDriverProbe.steps(false).foreach(label => report(label, calls(label)))

      val prompt = launches(4).patch(4, List("alloc 32", "upload 32"), 0).patch(7, List("alloc 256"), 0)
      assertEquals(calls("prompt"), ("upload 256" :: prompt) :+ "download 68")
      val direct = ("upload 64" :: launches(1)) :+ "download 68"
      assertEquals(calls("decode 1"), direct.patch(6, List("alloc 1024"), 0) ++ List("wait context", "free"))
      assertEquals(calls("decode 2"), direct)
      assertEquals(calls("decode 3"), direct)
      assertEquals(calls("decode 4"), direct ++ List("graph") ++ kernels(1).map("node " + _) :+ "instantiate")
      val updates = List.fill(5)(List("update prepare_qkv_f32 4x1x1", "update attention 2x1x1")).flatten
      val replay = List("upload 64", "replay") ++ kernels(1).map("replayed " + _) ++ updates :+ "download 68"
      for i <- 5 to 7 do assertEquals(calls(s"decode $i"), replay)

      assertEquals(walk(root), trace)
      val control = walk(root, extra = true)
      assertEquals(control.takeWhile(_ != "decode 2"), trace.takeWhile(_ != "decode 2"))
      val changed = control.dropWhile(_ != "decode 2").tail.takeWhile(_ != "end")
      report("decode 2 with extra calls", changed)
      assertEquals(changed, List("upload 4", "launch scale 1x1x1", "wait context") ++ direct)
    finally Using.resource(Files.walk(root))(_.iterator.asScala.toList.reverse.foreach(Files.delete))
  }

object CountDriverProbe:
  def steps(extra: Boolean) = "prompt" :: (1 to (if extra then 2 else 7)).map(i => s"decode $i").toList

  def main(args: Array[String]): Unit =
    Using.resource(Arena.ofConfined()) { arena =>
      require(Libraries.load(arena, "libcuda.so.1", "libcuda.so").find("recordingDriver").isPresent)
    }
    val extra = args.contains("extra")
    SlidingWindowFixture.modelFile(3, everywhere = true, family = "llama") { file =>
      // Exact mode fixes the product and attention routes without timing trials.
      Using.resource(CudaBackend(exact = true)) { gpu =>
        val model = Transformer(gpu, file, SlidingWindowFixture.batch)
        model.calibrate(1, SlidingWindowFixture.context)
        Using.resource(model.newSession(SlidingWindowFixture.context)) { session =>
          val prompt = Input.tokens(SlidingWindowFixture.tokens(4, 1))
          // Run the control inside the second decode pass. Stop there, since the extra
          // calls can change which later passes the driver predicts.
          val scratch = Option.when(extra)(gpu.alloc(1))
          def meanwhile(label: String): Unit = if label == "decode 2" then scratch.foreach { buffer =>
            gpu.write(buffer, Array(1f), 1)
            gpu.scale(buffer, 2f, 1)
            gpu.setup.driver.synchronize()
          }
          steps(extra).foldLeft(prompt) { (inputs, label) =>
            println(label)
            val logits = model.evalTogether(Seq(session -> inputs), meanwhile = () => meanwhile(label)).head
            val token = argMax(logits.length)(logits(_))
            require(token == 3)
            println("end")
            Array(Input.token(token))
          }: Unit
          println("finished")
        }
      }
    }
