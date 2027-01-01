package scallama.model

import java.nio.file.{FileAlreadyExistsException, Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{CardSuite, Fixtures, Inkling2Fixtures}
import scallama.backend.CpuBackend

class LayerTraceSuite extends CardSuite:
  import LayerTrace.*

  override val cardLimit = 10.minutes

  private def files(test: (Path, Path) => Unit): Unit =
    val dir = Files.createTempDirectory(Path.of("target"), "layer-trace")
    try test(dir.resolve("a"), dir.resolve("b"))
    finally
      Using.resource(Files.list(dir))(_.iterator.asScala.foreach(Files.delete))
      Files.delete(dir)

  private val first = Point(0, 7, 2, 6, "attention", "residual")
  private val next = Point(0, 7, 2, 6, "experts", "residual")
  private def save(path: Path, records: Record*): Unit = write(path)(emit => records.foreach(emit))

  test("a rounding difference passes and the first larger difference wins in execution order") {
    files { (a, b) =>
      val last = next.copy(layer = 1, visit = 7)
      save(a, Record(first, Array(0f, 1f)), Record(next, Array(-1f)), Record(last, Array(1f)))
      save(b, Record(first, Array(1e-6f, 1.0009f)), Record(next, Array(-1.002f)), Record(last, Array(-9f)))
      for (left, right) <- Seq(a -> b, b -> a) do
        assert(compare(left, right).exists(_.startsWith(s"$next index 0")))
        assert(compare(left, right, Limits(0, 0)).exists(_.startsWith(s"$first index 1")))
    }
  }

  test("a small systematic drift exceeds the RMS bound even below the peak bound") {
    files { (a, b) =>
      save(a, Record(first, Array(10f, 0f, 0f, 0f)))
      save(b, Record(first, Array(10f, 0.009f, 0.009f, 0.009f)))
      assert(compare(a, b).exists(_.contains("RMS")))
    }
  }

  test("the peak check detects a single wrong value in a large row and respects the absolute floor") {
    for state <- Seq("residual", "key", "value", "matrix", "window", "history", "logits") do files { (a, b) =>
      val point = first.copy(state = state)
      val values = Array.fill(4096)(1f)
      save(a, Record(point, Array(0f)), Record(point, values))
      save(b, Record(point, Array(9e-6f)), Record(point, values.updated(314, 1.002f)))
      assert(compare(a, b).exists(_.startsWith(s"$point index 314")))
    }
  }

  test("nonfinite values fail even at identical positions") {
    for value <- Seq(Float.NaN, Float.PositiveInfinity, Float.NegativeInfinity) do files { (a, _) =>
      save(a, Record(first, Array(0f, value)))
      assert(compare(a, a).exists(_.contains("nonfinite at index 1")))
    }
  }

  test("a changed token, visit, order, stream, label, count or missing suffix cannot pass") {
    val row = Record(first, Array(1f))
    for changed <- Seq(first.copy(token = 8), first.copy(visit = 7), first.copy(stream = 1), next, first.copy(state = "key")) do
      files { (a, b) =>
        save(a, row)
        save(b, row.copy(at = changed))
        assert(compare(a, b).exists(_.contains(changed.toString)))
      }
    files { (a, b) =>
      save(a, row)
      save(b, Record(first, Array(1f, 1f)))
      assert(compare(a, b).exists(_.contains("1 vs 2")))
    }
    files { (a, b) =>
      save(a, row, row.copy(at = next))
      save(b, row)
      assert(compare(a, b).exists(_.contains(next.toString)))
      assert(compare(b, a).exists(_.contains(next.toString)))
    }
  }

  test("a damaged, truncated or empty trace is invalid even beside itself") {
    val header = "scallama-layers 1\n"
    for body <- Seq("", "end\n", "end\nextra", "0 1 2 2 ffn residual 0 2\n1234", "0 1 2 2 ffn residual 0 2147483647\n", "bad\n") do
      files { (a, _) =>
        Files.writeString(a, header + body)
        intercept[IllegalArgumentException](compare(a, a)): Unit
      }
    intercept[IllegalArgumentException](Limits(Double.NaN, 0))
    intercept[IllegalArgumentException](Limits(0, -1))
  }

  test("a failed capture can be retried and cannot overwrite an existing file") {
    files { (a, _) =>
      intercept[IllegalArgumentException](write(a)(_ => throw IllegalArgumentException("bad input")))
      assert(!Files.exists(a))
      save(a, Record(first, Array(1f)))
      intercept[FileAlreadyExistsException](save(a, Record(first, Array(2f))))
      assertEquals(compare(a, a), None)
    }
  }

  private def reference(model: Path, trace: Path, layersOnly: Boolean = false): Int =
    val process = ProcessBuilder("python3", "-B", "tools/reference/tiny_layers.py", model.toString, trace.toString, "1", "4", "1")
    if layersOnly then process.command().add("--layers"): Unit
    process.redirectErrorStream(true)
    val child = process.start()
    val output = child.getInputStream.readAllBytes()
    val code = child.waitFor()
    if code != 0 && !String(output).contains("choose new paths") then println(String(output))
    code

  test("the independent Python decoder agrees on every record, including rotated keys at later positions") {
    files { (model, trace) =>
      assertEquals(reference(model, trace), 0)
      val cpu = trace.resolveSibling("cpu")
      LayerCompare.main(Array("capture", "cpu", model.toString, cpu.toString, "1", "4", "1"))
      assertEquals(compare(trace, cpu, Limits(1e-6, 1e-5)), None)
    }
  }

  test("a reference with just the hidden state after each layer needs no intermediate values") {
    files { (model, trace) =>
      assertEquals(reference(model, trace, layersOnly = true), 0)
      val cpu = trace.resolveSibling("layers")
      LayerCompare.main(Array("capture", "cpu-layers", model.toString, cpu.toString, "1", "4", "1"))
      assertEquals(compare(trace, cpu, Limits(1e-6, 1e-5)), None)
    }
  }

  test("the Python writer refuses to overwrite either file") {
    files { (model, trace) =>
      Files.writeString(model, "existing")
      assertNotEquals(reference(model, trace), 0)
      assertEquals(Files.readString(model), "existing")
      Files.delete(model)
      Files.writeString(trace, "existing")
      assertNotEquals(reference(model, trace), 0)
      assertEquals(Files.readString(trace), "existing")
    }
  }

  test("the processor can write just the residuals and logits for a card comparison") {
    files { (cpu, filtered) =>
      Qwen4File { file =>
        LayerCompare.main(Array("capture", "cpu-residuals", file.path.toString, cpu.toString, "1", "4", "1"))
        Using.resource(CpuBackend()) { backend =>
          write(filtered) { emit =>
            LayerCapture.run(backend, file, Array(1, 4, 1)) { r =>
              if r.at.state == "residual" || r.at.state == "logits" then emit(r)
            }
          }
        }
        assertEquals(compare(cpu, filtered), None)
      }
    }
  }

  test("Inkling 2 residuals agree on the processor and exact CUDA, and between exact and fast CUDA") {
    assume(Fixtures.hasCuda, "needs CUDA")
    files { (cpu, exact) =>
      val fast = exact.resolveSibling("fast")
      def capture(mode: String, out: Path): Unit =
        LayerCompare.main(Array("capture", mode, Inkling2Fixtures.decided.toString, out.toString, "10", "20", "30"))
      capture("cpu-residuals", cpu)
      capture("exact", exact)
      capture("cuda", fast)
      assertEquals(compare(cpu, exact), None)
      assertEquals(compare(exact, fast, Limits(1e-4, 1e-2)), None)
    }
  }
