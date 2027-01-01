package scallama.backend

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.Tensor
import scallama.cuda.CudaBackend
import scallama.gguf.{Dequant, GgmlType}

class StoredProductsSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val (rows, cols) = (48, 64)

  private def matrix(tpe: GgmlType): Tensor =
    Using.resource(Arena.ofConfined()) { scope =>
      val t = ExpertFixture.quantized("m", IArray(rows, cols), tpe, 7, scope)
      Tensor("m", Seq(rows, cols), tpe, raw = t.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE).toSeq)
    }

  test("a Q4_1 matrix is the same numbers as levels of Q4_0 and an offset a block") {
    MadeUpGguf.withFile(Nil, Seq(matrix(GgmlType.Q4_1))) { file =>
      val stored = file.tensor("m")
      val parts  = StoredProducts.split(stored)
      val levels = Dequant.all(parts.levels)
      Dequant.all(stored).zipWithIndex.foreach((value, i) => assertEqualsFloat(levels(i) + parts.offsets(i / 32), value, 1e-5f, s"weight $i"))
    }
  }

  test("products with stored matrices agree with the processor's, over more rows than a strip") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend()) { gpu =>
      for tpe <- Seq(GgmlType.Q4_1, GgmlType.Q8_0); n <- Seq(1, 5, 37) do
        MadeUpGguf.withFile(Nil, Seq(matrix(tpe))) { file =>
          val t = file.tensor("m")
          val x = Array.tabulate(n * cols)(i => Math.sin(i * 0.37).toFloat + 0.3f)
          val (in, out) = (gpu.alloc(x.length), gpu.alloc(n * rows))
          gpu.write(in, x, x.length)
          StoredProducts[gpu.type](gpu, file, strip = 16)(t)(in, n, out)
          val made = new Array[Float](n * rows)
          gpu.read(out, 0, made)
          val cpu = CpuBackend()
          val right = new Array[Float](n * rows)
          cpu.matmul(x, n)(cpu.weight(t) -> right)
          val most = right.map(Math.abs).max
          made.indices.foreach(i => assertEqualsFloat(made(i), right(i), 0.01f * most, s"$tpe, $n rows, value $i"))
        }
    }
  }
