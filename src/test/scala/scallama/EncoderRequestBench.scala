package scallama

import java.lang.management.ManagementFactory
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Files
import scala.util.Using
import scallama.server.EmbeddingEndpoint

/** Run in an isolated JVM so the allocated byte count includes the engine worker
  * and CPU team. The endpoint path includes JSON parsing and serialization.
  */
object EncoderRequestBench:
  private def measured[A](work: => A): A = sys.env.get("ENCODER_JFR") match
    case None => work
    case Some(path) => Using.resource(new jdk.jfr.Recording(jdk.jfr.Configuration.getConfiguration("profile"))) { recording =>
      recording.start()
      try work finally
        recording.stop()
        recording.dump(java.nio.file.Path.of(path))
    }

  def main(args: Array[String]): Unit =
    val Array(model, device, mode, warm, samples) = args: @unchecked
    val fixture = Option.when(model == "fixture")(Files.createTempFile("encoder-profile", ".gguf"))
    try
      fixture.foreach(p => TinyEncoder.write(p, context = 64))
      val name = fixture.fold(model)(_.toString)
      Using.resource(Engine.load(name, EngineOptions(device = Device.parse(device).toOption.get, contextSize = fixture.fold(512)(_ => 64)))) { engine =>
        val colors = "red blue green black white pink gold gray".split(" ")
        val places = "lake hill park road farm river field town".split(" ")
        val items = "bag coat book box hat key cup map".split(" ")
        // Identical to the short singleton corpus and wire body in embed_bench.py.
        val texts = Vector.tabulate(512) { sample =>
          val i = 137 * sample
          s"The ${colors(i % 8)} ${items(i / 64 % 8)} was on the bench by the ${places(i / 8 % 8)} when we left."
        }
        val requests = texts.map(text => ujson.write(ujson.Obj("model" -> name, "input" -> ujson.Arr(text), "truncate" -> false)).getBytes(UTF_8))
        def once(sample: Int): Unit = mode match
          case "engine" => require(engine.embed(texts(sample % texts.size)).isRight)
          case "endpoint" => require(EmbeddingEndpoint.Ollama.answer(engine, requests(sample % texts.size)).toOption.get.render().getBytes(UTF_8).nonEmpty)
        for i <- 0 until warm.toInt do once(i)
        measured {
          val allocations = ManagementFactory.getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
          val times = new Array[Long](samples.toInt)
          val before = allocations.getTotalThreadAllocatedBytes
          for i <- times.indices do
            val start = System.nanoTime()
            once(i)
            times(i) = System.nanoTime() - start
          val allocated = allocations.getTotalThreadAllocatedBytes - before
          java.util.Arrays.sort(times)
          println(f"$model $device $mode samples=${times.length} median_us=${times(times.length / 2) / 1e3}%.2f bytes/request=${allocated.toDouble / times.length}%.0f")
        }
        if mode == "endpoint" then
          val probes = new java.util.concurrent.atomic.AtomicInteger()
          require(EmbeddingEndpoint.Ollama.answer(engine, requests.head, gone = () => { probes.incrementAndGet(); false }).isRight)
          println(s"$model $device singleton cancellation probes=${probes.get()}")
        require(device != "cuda" || (engine.backendName.startsWith("cuda:") && engine.encoderCpuFallbacks == 0))
      }
    finally fixture.foreach(Files.delete)
