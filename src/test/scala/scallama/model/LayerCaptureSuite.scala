package scallama.model

import java.nio.file.{Files, Path}
import scala.util.{Random, Using}
import scallama.{Inkling2Fixtures, MadeUpGguf}
import scallama.backend.CpuBackend
import scallama.gguf.{GgufFile, TensorInfo}

object LayerCaptureSuite:
  /** Only this processor's decoded copy loses the weight. Both runs read the same file. */
  private[model] final class Missing(nameOfWeight: String, lastRow: Boolean) extends CpuBackend():
    override def weight(t: TensorInfo): Weight =
      val w = super.weight(t)
      if t.name == nameOfWeight then
        val from = if lastRow then w.data.length - w.cols else 0
        java.util.Arrays.fill(w.data, from, w.data.length, 0f)
      w

class LayerCaptureSuite extends munit.FunSuite:
  import LayerCaptureSuite.Missing
  import LayerTrace.Point

  private val tokens = Array(1, 4, 2)

  private def capture(file: GgufFile, path: Path, processor: CpuBackend): Unit =
    Using.resource(processor) { cpu =>
      val model = Transformer(cpu, file, maxBatch = 1)
      val logits = Using.resource(model.newSession(tokens.length)) { session =>
        tokens.map(id => session.eval(Array(Input.token(id))).toList)
      }
      val seen = Vector.newBuilder[Point]
      LayerTrace.write(path) { emit =>
        LayerCapture.run(cpu, file, tokens) { record =>
          val at = record.at
          assertEquals(at.token, tokens(at.position))
          if at.state == "logits" then assertEquals(record.values.toList, logits(at.position), at)
          if at.state == "residual" then assertEquals(record.values.length, model.config.dim, at)
          seen += at
          emit(record)
        }
      }
      val points = seen.result()
      val streams = model.config.streams.fold(1)(_.count)
      val residuals = for
        visit <- 0 until model.config.layers
        _ <- 0 until 2
        stream <- 0 until streams
      yield visit -> stream
      for i <- tokens.indices do
        val row = points.filter(_.position == i)
        assertEquals(row.head, Point(i, tokens(i), -1, -1, "input", "residual"))
        assertEquals(row.last, Point(i, tokens(i), -1, -1, "output", "logits"))
        assertEquals(row.tail.filter(_.state == "residual").map(p => p.visit -> p.stream), residuals.toVector)
    }

  private def check(file: GgufFile, weight: String, first: Point, lastRow: Boolean = false): Unit =
    val dir = Files.createTempDirectory(Path.of("target"), "scallama-traces")
    val left = dir.resolve("left")
    val right = dir.resolve("right")
    val name = if first.layer == -1 then s"$weight.weight" else s"blk.${first.layer}.$weight.weight"
    try
      capture(file, left, CpuBackend())
      capture(file, right, Missing(name, lastRow))
      val report = LayerTrace.compare(left, right).getOrElse(fail(s"missing $name went unnoticed"))
      println(s"Without $name the first difference is at $report")
      assert(report.startsWith(s"$first index "), report)
    finally
      Files.deleteIfExists(left): Unit
      Files.deleteIfExists(right): Unit
      Files.delete(dir)

  // With only one key the query has no effect, so a missing query first shows on the next token.
  for (weight, first) <- Seq(
    "attn_k"   -> Point(0, 1, 2, 2, "attention", "key"),
    "attn_v"   -> Point(0, 1, 2, 2, "attention", "value"),
    "attn_q"   -> Point(1, 4, 2, 2, "attention", "residual"),
    "ffn_down" -> Point(0, 1, 2, 2, "ffn", "residual"),
  ) do test(s"a dense decoder first differs at ${first.block} ${first.state} without $weight") {
    SlidingWindowFixture.modelFile(31, everywhere = true, family = "qwen3")(check(_, weight, first))
  }

  test("a missing router first changes the experts' residual behind Flint's two dense layers") {
    val model = FlintPassSuite.ModelFixture(Random(17))
    MadeUpGguf.withFile(model.metadata, model.tensors)(check(_, "ffn_gate_inp", Point(0, 1, 2, 2, "experts", "residual")))
  }

  test("a missing delta update rate changes the second recurrent matrix before the residual") {
    RecurrentModelFile.file(delta = true)(check(_, "ssm_beta", Point(0, 1, 2, 2, "recurrent", "matrix")))
  }

  test("a missing delta output projection leaves the matrix intact and changes the residual") {
    RecurrentModelFile.file(delta = true)(check(_, "ssm_out", Point(0, 1, 2, 2, "recurrent", "residual")))
  }

  test("a missing short convolution input changes the second recurrent window") {
    RecurrentModelFile.file(delta = false)(check(_, "shortconv.in_proj", Point(0, 1, 2, 2, "recurrent", "window")))
  }

  test("a missing Qwen4 n-gram value changes the convolution history") {
    Qwen4File(check(_, "ple_value", Point(0, 1, 1, 1, "recurrent", "history")))
  }

  test("a missing Qwen4 injection row first changes only the fourth stream") {
    Qwen4File(check(_, "hc_ffn_inject", Point(0, 1, 1, 1, "experts", "residual", stream = 3), lastRow = true))
  }

  test("Inkling 2 first uses the feed-forward message gate on the second visit to layer 2") {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      check(file, "loop_ffn_ctrl_gain", Point(0, 1, 2, 6, "experts", "window"))
    }
  }

  test("a faulty Inkling 2 output mix leaves even the final experts residual intact") {
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      check(file, "output_res_query", Point(0, 1, -1, -1, "output", "logits"))
    }
  }

  test("a wrong Qwen4 index key first appears where it is projected, before a block is selected") {
    Qwen4File { file =>
      val ids = Array.tabulate(36)(i => 1 + i)
      def keys(cpu: CpuBackend): Seq[LayerTrace.Record] =
        val seen = Vector.newBuilder[LayerTrace.Record]
        Using.resource(cpu) { backend =>
          LayerCapture.run(backend, file, ids) { row =>
            if row.at.block == "index" then seen += row: Unit
          }
        }
        seen.result()
      val clean = keys(CpuBackend())
      val changed = keys(Missing("blk.3.indexer.k_proj.weight", false))
      assertEquals(clean.count(_.at.state == "key"), 36)
      assertEquals(clean.filter(_.at.state == "pooled").map(_.at.position), (3 until 36 by 4).toSeq)
      assertEquals(clean.head.at, Point(0, 1, 3, 3, "index", "key"))
      assert(clean.head.values.exists(_ != 0f))
      assert(changed.head.values.forall(_ == 0f))
    }
  }
