package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.util.{Random, Using}
import scallama.{Fixtures, loop}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

/** Rows of a table in host memory as the card decodes them, against the host's decoder. */
class TableRowsSuite extends munit.FunSuite:
  private val (tableRows, cols) = (300, 512)

  /** A table of random bytes: every scale, code and offset a format can hold, NaN and infinite scales among them. */
  private def table(tpe: GgmlType)(using arena: Arena): TensorInfo =
    val bytes = new Array[Byte](Math.toIntExact(tpe.byteSize(tableRows.toLong * cols)))
    Random(tpe.id).nextBytes(bytes)
    val native = arena.allocate(bytes.length, 32)
    MemorySegment.copy(bytes, 0, native, ValueLayout.JAVA_BYTE, 0, bytes.length)
    TensorInfo(s"table of $tpe", scala.IArray(tableRows, cols), tpe, native)

  private def expected(t: TensorInfo, rows: Array[Int]): Array[Float] =
    val values = new Array[Float](rows.length * cols)
    loop(rows.length)(i => Dequant.row(t, rows(i), values, i * cols))
    values

  private def assertSame(found: Array[Float], wanted: Array[Float], what: String): Unit =
    val wrong = found.indices.find(i => java.lang.Float.compare(found(i), wanted(i)) != 0 && !(found(i).isNaN && wanted(i).isNaN))
    assertEquals(wrong.map(i => (i, found(i), wanted(i))), None, what)

  // More rows than one piece of the staging buffer holds in the wider formats, in no order and some twice.
  private val many = Array.tabulate(3000)(i => (i * 7919 + i / 5) % tableRows)

  test("the card decodes the rows of a table to the values of the host's decoder") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Arena.ofShared()) { arena =>
      Using.resource(CudaBackend()) { backend =>
        val out = backend.alloc(many.length * cols)
        for tpe <- TableRows.Decoded do
          val t = table(tpe)(using arena)
          backend.write(out, new Array[Float](many.length * cols), many.length * cols)
          backend.lookUp(t, many, many.length, out)
          val found = new Array[Float](many.length * cols)
          backend.read(out, 0, found)
          assertSame(found, expected(t, many), tpe.toString)
      }
    }
  }

  test("a few rows, and rows of a format the card does not decode, are the host's") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Arena.ofShared()) { arena =>
      Using.resource(CudaBackend()) { backend =>
        for (tpe, rows) <- Seq(GgmlType.Q4_K -> many.take(3), GgmlType.Q2_K -> many) do
          val t = table(tpe)(using arena)
          val out = backend.alloc(rows.length * cols)
          backend.lookUp(t, rows, rows.length, out)
          val found = new Array[Float](rows.length * cols)
          backend.read(out, 0, found)
          assertSame(found, expected(t, rows), tpe.toString)
      }
    }
  }
