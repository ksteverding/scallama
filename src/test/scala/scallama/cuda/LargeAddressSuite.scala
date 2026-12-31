package scallama.cuda

import java.io.RandomAccessFile
import java.lang.foreign.MemorySegment
import scala.util.Using
import scallama.backend.Span
import scallama.gguf.GgufFile
import scallama.model.{BigHeaders, ModelConfig, Transformer}

/** Host calculations and copies on the shapes in the large GGUF files. */
class LargeAddressSuite extends munit.FunSuite:
  test("Ultra's last expert starts more than 4 GiB into its down matrix") {
    BigHeaders.fixture("ultra3") { parts =>
      val name = "blk.107.ffn_down_exps.weight"
      // The tensors after this one fill the rest of the last part without gaps.
      val fromEnd = Using.resource(GgufFile.open(parts.head)) { file =>
        val down = file.tensor(name)
        val one = down.data.byteSize() / down.shape(0)
        assert(down.data.byteSize() - one > (1L << 32))
        val after = file.storedTensors.valuesIterator.dropWhile(_.name != name).drop(1)
        after.map(_.data.byteSize()).sum + one
      }
      val marker = Array[Byte](19, 83)
      Using.resource(new RandomAccessFile(parts.last.toFile, "rw")) { out =>
        out.seek(out.length() - fromEnd)
        out.write(marker)
      }
      Using.resource(GgufFile.open(parts.head)) { file =>
        val config = ModelConfig.fromGguf(file)
        val up = file.tensor("blk.107.ffn_up_exps.weight")
        val set = DevExperts(0, up, up, file.tensor(name), config.experts.get.used, ungated = true)
        val bytes = new Array[Byte](marker.length)
        val to = MemorySegment.ofArray(bytes)
        set.copyTo(set.count - 1, set.downAt, to)
        assertEquals(bytes.toSeq, marker.toSeq)
        set.copyTo(set.count - 2, set.downAt, to)
        assertEquals(bytes.toSeq, Seq[Byte](0, 0))
      }
    }
  }

  test("the last nine rows at Flash's full context need two pieces of index scores") {
    BigHeaders.open("flash") { file =>
      val c = ModelConfig.fromGguf(file)
      val span = Span(0, 9, c.trainedContext - 9)
      assertEquals(CudaStreams.scorePieces(span, c.indexer.get.block), Seq((0, 8, 1048575), (8, 1, 1048576)))
    }
  }

  test("even with memory to spare a staged pass keeps its residual in one array") {
    for (id, expected) <- Seq("llama405b" -> 131071, "devstral" -> 174762) do
      BigHeaders.open(id) { file =>
        val c = ModelConfig.fromGguf(file)
        val rows = DenseBudget.residualRows(Transformer.DefaultBatch, c.trainedContext, c.dim, 1L << 20, Long.MaxValue)((_, _) => true)
        assertEquals(rows, expected, id)
        assert(rows < c.trainedContext && rows.toLong * c.dim <= Int.MaxValue)
        assert((rows + 1L) * c.dim > Int.MaxValue)
      }
  }
