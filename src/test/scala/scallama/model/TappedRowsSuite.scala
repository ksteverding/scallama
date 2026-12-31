package scallama.model

import scallama.{sumOf, Fixtures}
import scallama.backend.CpuBackend
import scala.util.Using

/** The projection of several target layers that is added up a layer at a time, against the whole sum. */
class TappedRowsSuite extends munit.FunSuite:
  test("the rows of a pass are projected, whatever the pass before was") {
    val (dim, taps, most) = (6, 3, 11)
    val columns = Vector.tabulate(taps)(k => Fixtures.randomVector(dim * dim, seed = k + 1L))
    Using.resource(CpuBackend()) { cpu =>
      val parts  = columns.map(values => cpu.weight(Fixtures.f32Tensor("columns", dim, dim, values)))
      val tapped = TappedRows[cpu.type](cpu, dim, most, batch = 4)
      for rows <- Seq(3, 11, 8, 1, 7) do
        val layers = Vector.tabulate(taps)(k => Fixtures.randomVector(rows * dim, seed = 100L * rows + k))
        for k <- 0 until taps do tapped.add(parts(k), begins = k == 0, Fixtures.upload(cpu, layers(k)), rows)
        for at <- 0 until rows; n <- 1 to rows - at do
          val seen = cpu.alloc(n * dim)
          tapped.copy(at, n, seen)
          val expected = Array.tabulate(n * dim) { i =>
            val (row, out) = (at + i / dim, i % dim)
            sumOf(taps)(k => sumOf(dim)(c => layers(k)(row * dim + c).toDouble * columns(k)(out * dim + c))).toFloat
          }
          val apart = Fixtures.relativeError(cpu.readArray(seen, 0, n * dim), expected)
          assert(apart < 1e-6, s"rows $at until ${at + n} of $rows: $apart apart")
        intercept[IllegalArgumentException](tapped.copy(rows - 1, 2, cpu.alloc(2 * dim))): Unit
      intercept[IllegalArgumentException](tapped.add(parts.head, begins = true, cpu.alloc((most + 1) * dim), most + 1)): Unit
    }
  }
