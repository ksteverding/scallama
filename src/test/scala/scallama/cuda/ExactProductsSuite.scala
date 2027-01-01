package scallama.cuda

import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.{JAVA_BYTE, JAVA_FLOAT, JAVA_SHORT}
import java.lang.Float.{floatToFloat16, floatToRawIntBits}
import scallama.{CardSuite, Fixtures}
import scallama.backend.Activation
import scallama.gguf.{GgmlType, TensorInfo}
import scala.util.{Try, Using}

class ExactProductsSuite extends CardSuite:
  test("CUDA copies handle overlapping and empty ranges") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val n = 2048
      val shift = 256
      val original = Array.tabulate(n + shift)(_.toFloat)
      val buffer = gpu.alloc(original.length)
      val copies = for (from, to) <- Seq(0 -> shift, shift -> 0) yield
        val expected = original.clone()
        System.arraycopy(original, from, expected, to, n)
        gpu.write(buffer, original, original.length)
        gpu.copy(buffer, from, buffer, to, n)
        val actual = new Array[Float](original.length)
        gpu.read(buffer, 0, actual)
        (from, to, actual.sameElements(expected))
      val empty = Try(gpu.copy(buffer, 0, buffer, shift, 0))
      for (from, to, matches) <- copies do
        assert(matches, s"copy from $from to $to did not preserve the source values")
      empty.get
    }
  }

  private val cols = 256
  private val rows = 16
  private val eps = 1e-6f
  private enum Product:
    case Plain, Residual, Normalized

  test("G14-012 normalized matmul rejects a weight wider than the normalized input") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(productsBy = Some("float16"), foresight = false)) { gpu =>
      val n = 9
      val wide = 64
      val narrow = 32
      val w = gpu.weight(Fixtures.f32Tensor("wide", 1, wide, Array.fill(wide)(1f)))
      val wideGain = gpu.weight(Fixtures.f32Tensor("wide gain", 1, wide, Array.fill(wide)(1f)))
      val narrowGain = gpu.weight(Fixtures.f32Tensor("narrow gain", 1, narrow, Array.fill(narrow)(1f)))
      val x = gpu.alloc(n * wide)
      val normalized = gpu.alloc(n * wide)
      val out = gpu.alloc(n)
      gpu.write(x, Array.fill(n * wide)(1f), n * wide)
      // Leave a wide scratch operand allocated so the old call is safe to execute.
      gpu.normalizedMatmul(x, wideGain, n, wide, eps, normalized)(w -> out)
      val before = Array.fill(n)(-1f)
      gpu.write(out, before, n)
      intercept[IllegalArgumentException] {
        gpu.normalizedMatmul(x, narrowGain, n, narrow, eps, normalized)(w -> out)
      }
      val after = new Array[Float](n)
      gpu.read(out, 0, after)
      assertEquals(after.toVector, before.toVector)
    }
  }

  test("G14-012 gated products reject a weight wider than the gated input") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(productsBy = Some("float16"), foresight = false)) { gpu =>
      val n = 9
      val wide = 64
      val dim = 32
      val wider = gpu.weight(Fixtures.f32Tensor("wide", 1, wide, Array.fill(wide)(1f)))
      val matching = gpu.weight(Fixtures.f32Tensor("matching", 1, dim, Array.fill(dim)(1f)))
      val gate = gpu.alloc(n * wide)
      val up = gpu.alloc(n * wide)
      val out = gpu.alloc(n)
      val via = gpu.alloc(n)
      gpu.write(gate, Array.fill(n * wide)(1f), n * wide)
      gpu.write(up, Array.fill(n * wide)(1f), n * wide)
      // Size the scratch operand for the wider weight before exercising mismatched calls.
      gpu.gatedMatmul(gate, up, n, wide, Activation.Silu)(wider -> out)
      val before = Array.fill(n)(-1f)
      gpu.write(out, before, n)
      intercept[IllegalArgumentException] {
        gpu.gatedMatmul(gate, up, n, dim, Activation.Silu)(matching -> out, wider -> via)
      }
      intercept[IllegalArgumentException] {
        gpu.gatedMatmulAdding(gate, up, n, dim, Activation.Silu)(wider, 1, out, via)
      }
      val after = new Array[Float](n)
      gpu.read(out, 0, after)
      assertEquals(after.toVector, before.toVector)
    }
  }

  test("G14-016 exact float products write every row across the grid Y limit") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val w = gpu.weight(Fixtures.f32Tensor("double", 1, 1, Array(2f)))
      val inputs = Array.tabulate(65537)(i => (i + 1) / 8f)
      val x = gpu.alloc(inputs.length)
      val out = gpu.alloc(inputs.length)
      gpu.write(x, inputs, inputs.length)
      for n <- Seq(65535, 65536, inputs.length) do
        gpu.write(out, Array.fill(n)(Float.NaN), n)
        gpu.matmul(x, n)(w -> out)
        val result = new Array[Float](n)
        gpu.read(out, 0, result)
        assert(result.indices.forall(i => floatToRawIntBits(result(i)) == floatToRawIntBits(2f * inputs(i))))
    }
  }

  // Output zero copies the rounding probe. The other outputs sum signed terms across blocks.
  private def coefficient(r: Int, c: Int): Int =
    if r == 0 then if c == 0 then 1 else 0
    else (c + 7 * r) % 37 match
      case 0 => 1
      case 1 => -1
      case 2 => 2
      case _ => 0

  private def matrix(arena: Arena, tpe: GgmlType): TensorInfo =
    val data = arena.allocate(rows * cols / tpe.blockElems * tpe.blockBytes, 4)
    for r <- 0 until rows; c <- 0 until cols do
      val i = r * cols + c
      val v = coefficient(r, c)
      tpe match
        case GgmlType.F32 => data.set(JAVA_FLOAT, i * 4L, v.toFloat)
        case GgmlType.F16 => data.set(JAVA_SHORT, i * 2L, floatToFloat16(v.toFloat))
        case GgmlType.Q8_0 =>
          val block = (i / 32) * tpe.blockBytes.toLong
          if c % 32 == 0 then data.set(JAVA_SHORT, block, floatToFloat16(1f))
          data.set(JAVA_BYTE, block + 2 + c % 32, v.toByte)
        case other => fail(s"no test matrix for $other")
    TensorInfo(tpe.toString, IArray(rows, cols), tpe, data)

  test("exact CUDA plain, residual and normalized products preserve each row's bits across batch widths") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val inputs = Vector.tabulate(9)(b => Array.tabulate(cols) { c =>
      if c == 0 then 1.0002f + b / 32f else ((31 * b + 17 * c) % 83 - 41) / 53f
    })
    val gain = Array.tabulate(cols)(c => 0.75f + (c % 5) / 8f)
    def residual(b: Int, r: Int): Float = (1 + b + r) / 16f

    Using.resources(Arena.ofConfined(), CudaBackend(exact = true, gemmMinBatch = 9)) { (arena, gpu) =>
      val g = gpu.weight(Fixtures.f32Tensor("gain", 1, cols, gain))
      val x = gpu.alloc(inputs.size * cols)
      val normalized = gpu.alloc(inputs.size * cols)
      val out = gpu.alloc(inputs.size * rows)
      val via = gpu.alloc(inputs.size * rows)
      for tpe <- Seq(GgmlType.F32, GgmlType.F16, GgmlType.Q8_0) do
        val w = gpu.weight(matrix(arena, tpe))
        for route <- Product.values do
          def run(batch: Seq[Int]): Array[Float] =
            val n = batch.size
            gpu.write(x, batch.iterator.flatMap(inputs(_)).toArray, n * cols)
            val initial = Array.tabulate(n * rows) { i =>
              if route == Product.Residual then residual(batch(i / rows), i % rows) else Float.NaN
            }
            gpu.write(out, initial, initial.length)
            route match
              case Product.Plain      => gpu.matmul(x, n)(w -> out)
              case Product.Residual   => gpu.matmulAdding(x, n)(w, rows, out, via)
              case Product.Normalized => gpu.normalizedMatmul(x, g, n, cols, eps, normalized)(w -> out)
            val result = new Array[Float](n * rows)
            gpu.read(out, 0, result)
            result

          val solo = inputs.indices.map { b =>
            val result = run(Seq(b))
            val xRow = inputs(b)
            val rms = math.sqrt(xRow.iterator.map(v => v.toDouble * v).sum / cols + eps)
            for r <- result.indices do
              val dot = xRow.indices.iterator.map { c =>
                val v = if route == Product.Normalized then xRow(c).toDouble * gain(c) / rms else xRow(c).toDouble
                v * coefficient(r, c)
              }.sum
              val expected = if route == Product.Residual then dot + residual(b, r) else dot
              assert(result(r).isFinite && math.abs(result(r) - expected) < 1e-5, s"$tpe $route solo $b output $r: ${result(r)} vs $expected")
            result
          }
          val mixed = Vector(6, 2, 7, 4, 1, 8, 5, 3, 0)
          for batch <- Seq(mixed.take(8), mixed) do
            val expected = batch.flatMap(b => solo(b).map(floatToRawIntBits))
            assertEquals(run(batch).map(floatToRawIntBits).toVector, expected, s"$tpe $route batch $batch")
    }
  }
