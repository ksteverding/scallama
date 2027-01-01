package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.concurrent.duration.*
import scala.util.{Random, Using}
import scallama.{CardSuite, Fixtures, loop}
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

/** Rows of a table in host memory as the card decodes them, against the host's decoder. */
class TableRowsSuite extends CardSuite:
  // The first run on a card compiles its kernels.
  override val cardLimit = 2.minutes
  private val tableRows = 300

  /** A table of random bytes: every scale, code and offset a format can hold, NaN and infinite scales among them. */
  private def table(tpe: GgmlType, cols: Int)(using arena: Arena): TensorInfo =
    val bytes = new Array[Byte](Math.toIntExact(tpe.byteSize(tableRows.toLong * cols)))
    Random(tpe.id).nextBytes(bytes)
    val native = arena.allocate(bytes.length, 32)
    MemorySegment.copy(bytes, 0, native, ValueLayout.JAVA_BYTE, 0, bytes.length)
    TensorInfo(s"table of $tpe", scala.IArray(tableRows, cols), tpe, native)

  private def expected(t: TensorInfo, rows: Array[Int]): Array[Float] =
    val cols = t.cols
    val values = new Array[Float](rows.length * cols)
    loop(rows.length)(i => Dequant.row(t, rows(i), values, i * cols))
    values

  private def assertSame(found: Array[Float], wanted: Array[Float], what: String): Unit =
    val wrong = found.indices.find(i => java.lang.Float.compare(found(i), wanted(i)) != 0 && !(found(i).isNaN && wanted(i).isNaN))
    assertEquals(wrong.map(i => (i, found(i), wanted(i))), None, what)

  // More rows than one piece of the staging buffer holds in the wider formats, in no order and some twice.
  private val many = Array.tabulate(3000)(i => (i * 7919 + i / 5) % tableRows)

  private val formats =
    import GgmlType.*
    Set(F16, BF16, Q4_0, IQ4_NL, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS)

  test("large table lookups have device decoders for every supported format") {
    assertEquals(TableRows.Decoded, formats)
  }

  private val flashNext = Set(GgmlType.Q4_0, GgmlType.IQ4_NL, GgmlType.Q5_0, GgmlType.Q8_0)

  for (cols, types) <- Seq(512 -> formats, 160 -> flashNext) do
    test(s"the card decodes rows of $cols values to the values of the host's decoder") {
      assume(Fixtures.hasCuda, "no CUDA device")
      Using.resource(Arena.ofShared()) { arena =>
        Using.resource(CudaBackend()) { backend =>
          val out = backend.alloc(many.length * cols)
          for tpe <- types do
            val t = table(tpe, cols)(using arena)
            backend.write(out, new Array[Float](many.length * cols), many.length * cols)
            val launches = scala.collection.mutable.Map.empty[String, Int]
            EncoderCounters.counting(launches)(backend.lookUp(t, many, many.length, out))
            assert(launches.getOrElse("table_rows", 0) > 0, clues(tpe, launches))
            val found = new Array[Float](many.length * cols)
            backend.read(out, 0, found)
            assertSame(found, expected(t, many), tpe.toString)
        }
      }
    }

  test("large FP8 table lookups send the scaled rows from the host") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Arena.ofShared()) { arena =>
      Using.resource(CudaBackend()) { backend =>
        val cols = 160
        val t = scallama.ExpertFixture.quantized("per_layer_token_embd.weight", IArray(tableRows, cols), GgmlType.F8_E4M3, 19, arena)
        val found = new Array[Float](many.length * cols)
        val out = backend.alloc(found.length)
        backend.lookUp(t, many, many.length, out)
        backend.read(out, 0, found)
        assertSame(found, expected(t, many), "F8_E4M3")
      }
    }
  }

  test("the card divides rows by their root mean square to the bits of the host") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { backend =>
      // Widths that leave nothing and something over for the first of the four sums, and the width of a large model;
      // rows for one, two, four and eight to a warp on cards of 48 and of 128 multiprocessors, the last warp not full.
      for (width, rows) <- Seq(1 -> 70, 3 -> 1, 4 -> 100, 7 -> 300, 512 -> 803, 96 -> 2051, 6656 -> 300); eps <- Seq(1e-5f, 0f) do
        val random = Random(width)
        val values = Array.fill(rows * width)((random.nextGaussian() * Math.pow(10.0, random.nextInt(9) - 4)).toFloat)
        // A row of nothing, which only the epsilon keeps finite, and one whose squares leave single precision.
        loop(width)(i => values(i) = 0f)
        if rows > 1 then loop(width)(i => values(width + i) *= 1e25f)
        val out = backend.alloc(rows * width)
        backend.write(out, values, values.length)
        backend.normalizeRows(out, rows, width, eps)
        val found = new Array[Float](values.length)
        backend.read(out, 0, found)
        loop(rows)(i => scallama.unitRms(values, i * width, width, eps))
        assertSame(found, values, s"$rows rows of $width, epsilon $eps")
    }
  }

  test("a few rows, and rows of a format the card does not decode, are the host's") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(Arena.ofShared()) { arena =>
      Using.resource(CudaBackend()) { backend =>
        for (tpe, rows) <- Seq(GgmlType.Q4_K -> many.take(3), GgmlType.Q2_K -> many) do
          val cols = 512
          val t = table(tpe, cols)(using arena)
          val out = backend.alloc(rows.length * cols)
          backend.lookUp(t, rows, rows.length, out)
          val found = new Array[Float](rows.length * cols)
          backend.read(out, 0, found)
          assertSame(found, expected(t, rows), tpe.toString)
      }
    }
  }
