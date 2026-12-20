package scallama.cpu

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.util.Using
import scallama.{ExpertFixture, Fixtures, MulAdd}
import scallama.backend.{Activation, Routes}
import scallama.backend.CpuBackend.ExpertSet
import scallama.gguf.{Dequant, GgmlType, TensorInfo}

class ExpertIntegerSuite extends munit.FunSuite:
  private val kinds = Seq(GgmlType.Q4_K, GgmlType.Q6_K)
  private def byte(s: MemorySegment, at: Long): Int = s.get(ValueLayout.JAVA_BYTE, at) & 255

  // Decode one code at a time, directly from the file layout. These sums never
  // pass through floating point or use the vector kernel's scale or level decoder.
  private def scalar(t: TensorInfo, b: Long, g: Int, x: Array[Int], at: Int): (Int, Int) =
    def u(i: Int) = byte(t.data, b + i)
    if t.tpe == GgmlType.Q4_K then
      val scale = if g < 4 then u(4 + g) & 63 else (u(8 + g) & 15) | ((u(g) >>> 6) << 4)
      val min = if g < 4 then u(8 + g) & 63 else (u(8 + g) >>> 4) | ((u(4 + g) >>> 6) << 4)
      val levels = (0 until 32).map(i => ((u(16 + (g / 2) * 32 + i) >>> (4 * (g % 2))) & 15) * x(at + i)).sum
      (scale * levels, min * (0 until 32).map(i => x(at + i)).sum)
    else
      val dot = (0 until 32).map { i =>
        val low = (u((g / 4) * 64 + (g % 2) * 32 + i) >>> (4 * ((g / 2) % 2))) & 15
        val high = (u(128 + (g / 4) * 32 + i) >>> (2 * (g % 4))) & 3
        u(192 + g * 2 + i / 16).toByte * ((high * 16 + low) - 32) * x(at + i)
      }.sum
      (dot, 0)

  private def codes(input: Array[Float], cols: Int, size: Int): Array[Int] =
    input.slice(7, 7 + cols).grouped(size).flatMap { values =>
      val value = values.maxBy(Math.abs(_))
      val divisor = if size == 32 then Math.abs(value) else -value
      val multiplier = if divisor == 0 then 0f else 127f / divisor
      values.map(v => Math.rint(if multiplier.isInfinite then v.toDouble * 127.0 / divisor else (v * multiplier).toDouble).toInt)
    }.toArray

  for kind <- kinds do test(s"$kind scaled integer sums are exact in every lane of both layouts") {
    Using.resource(Arena.ofShared()) { arena =>
      for cols <- Seq(256, 512, 768, 1536, 2048, 4096) do
        val rows = 5
        val blocks = cols / 256
        val sample = ExpertFixture.quantized("rows", IArray(1, rows, cols), kind, cols, arena)
        val source = arena.allocate(sample.data.byteSize() + 1, 64).asSlice(1)
        source.copyFrom(sample.data)
        val t = sample.copy(data = source)
        // Scales cross -128/+127. All-high and all-low levels exercise the signed-short
        // boundaries; remaining rows contain independent fields in every bit position.
        for r <- 0 until 2; block <- 0 until blocks do
          val b = (r * blocks + block).toLong * kind.blockBytes
          if kind == GgmlType.Q4_K then
            source.asSlice(b + 4, 12).fill(-1)
            source.asSlice(b + 16, 128).fill(if r == 0 then -1 else 0)
          else
            source.asSlice(b, 192).fill(if r == 0 then 0 else -1)
            for g <- 0 until 16 do source.set(ValueLayout.JAVA_BYTE, b + 192 + g, (if g % 2 == 0 then -128 else 127).toByte)
        val stride = ExpertPacking.stride(kind)
        val dest = arena.allocate(rows.toLong * blocks * stride + 3, 64).asSlice(3)
        ExpertPacking.blocks(t, 0, rows.toLong * blocks, dest)
        for size <- Seq(32, 256) do
          val raw = Q8VectorRow(cols, size)
          val packed = Q8LaneRow(cols, size)
          val inputs = Seq(Array.fill(cols + 7)(127f), Fixtures.randomVector(cols + 7, 11, 19f),
            Array.tabulate(cols + 7)(i => (i % 5 - 2) * java.lang.Float.MIN_VALUE), new Array[Float](cols + 7))
          inputs(1)(7) = -127f
          inputs(1)(8) = 127f
          for input <- inputs do
            raw.pack(input, 7)
            packed.pack(input, 7)
            val x = codes(input, cols, size)
            for r <- 0 until rows; k <- 0 until blocks do
              val b = (r * blocks + k).toLong * kind.blockBytes
              val to = (r * blocks + k).toLong * stride
              val at = k * 256
              val expected = (0 until 8).map(g => scalar(t, b, g, x, at + g * 32))
              val lanes = packed.blocks(k)
              if kind == GgmlType.Q4_K then
                assertEquals(lanes.levels4(dest.asSlice(to, stride.toLong), lanes.data).toArray.toSeq, expected.map(_._1))
                assertEquals(LaneBlock.minimum4(dest.asSlice(to, stride.toLong), lanes.data).toArray.toSeq, expected.map(_._2))
                assertEquals(raw.levels4(source, b, at), expected.map(_._1).sum)
                assertEquals(raw.minimum4(source, b, at), expected.map(_._2).sum)
                assertEquals(expected.indices.map(g => raw.group4(source, b, at + g * 32, g)), expected.map(_._1))
              else
                assertEquals(lanes.levels6(dest.asSlice(to, stride.toLong), lanes.data).toArray.toSeq, expected.map(_._1))
                assertEquals(raw.levels6(source, b, at), expected.map(_._1).sum)
                assertEquals(expected.indices.map(g => raw.group6(source, b, at, g)), expected.map(_._1))
    }
  }

  test("prepared experts use the selected precision, shared slots and aliased output") {
    Using.resource(Arena.ofShared()) { arena =>
      val w = 256
      def matrix(t: GgmlType, seed: Int) = ExpertFixture.quantized("m", IArray(3, w, w), t, seed, arena)
      val set = ExpertSet(matrix(kinds.head, 51), matrix(kinds.last, 52), matrix(kinds.head, 53))
      val x = Fixtures.randomVector(2 * w, 123, 0.1f)
      val routes = Routes(Array(2, 0, 1, 2), Array(0.25f, 0.75f, 0.6f, 0.4f))
      for weights <- Seq(set, set.copy(up = matrix(GgmlType.Q8_0, 54))) do
        val prepared = PreparedExperts(weights, arena)
        assertEquals(prepared.packed.isDefined, weights.up.tpe == GgmlType.Q6_K)
        for mode <- ExpertArithmetic.values do Using.resource(ExpertKernel(weights, 2, 2, 5, arithmetic = mode)) { kernel =>
          val direct = x.clone()
          val result = x.clone()
          kernel.layer(weights, direct, 2, routes, Activation.Gelu, direct)
          kernel.layer(prepared, result, 2, routes, Activation.Gelu, result)
          assert(Fixtures.relativeError(direct, result) < 1e-5, clues(mode, weights.up.tpe))
          val one = new Array[Float](w)
          val two = new Array[Float](w)
          kernel.add(prepared, 1, 0.7f, x, Activation.Silu, one)
          kernel.add(weights, 1, 0.7f, x, Activation.Silu, two)
          assert(Fixtures.relativeError(one, two) < 1e-5)
        }
    }
  }

  test("an MXFP4 workspace falls back to the original GGUF layout for prepared K weights") {
    Using.resource(Arena.ofShared()) { arena =>
      val width = 256
      val shape = IArray(1, width, width)
      val mx = ExpertFixture.quantized("mx", shape, GgmlType.MXFP4, 1, arena)
      val k = ExpertFixture.quantized("k", shape, GgmlType.Q4_K, 2, arena)
      k.data.fill(0)
      for row <- 0 until width do
        val block = row.toLong * k.tpe.blockBytes
        k.data.set(ExpertPacking.i16, block, java.lang.Float.floatToFloat16(1f))
        k.data.set(ValueLayout.JAVA_BYTE, block + 4, 1.toByte)
        k.data.set(ValueLayout.JAVA_BYTE, block + 16, 1.toByte)
      val weights = ExpertSet(k, k, k)
      val prepared = PreparedExperts(weights, arena)
      val input = new Array[Float](width)
      input(0) = 1f
      Using.resource(ExpertKernel(ExpertSet(mx, mx, mx), 1, 1, 1, arithmetic = ExpertArithmetic.Q8)) { kernel =>
        val direct = new Array[Float](width)
        val actual = new Array[Float](width)
        kernel.add(weights, 0, 1f, input, Activation.Linear, direct)
        kernel.add(prepared, 0, 1f, input, Activation.Linear, actual)
        assert(direct.forall(_ == 1f), clues(direct(0)))
        assert(actual.sameElements(direct), clues(actual(0), direct(0)))
      }
    }
  }

  test("whole-block Q8 keeps zero Q6_K weights zero for large finite activations") {
    Using.resource(Arena.ofShared()) { arena =>
      val width = 256
      val t = ExpertFixture.quantized("zero", IArray(1, width, width), GgmlType.Q6_K, 1, arena)
      for row <- 0 until width do
        val block = row.toLong * t.tpe.blockBytes
        t.data.asSlice(block, 128).fill(0)
        t.data.asSlice(block + 128, 64).fill(0xaa.toByte)
        t.data.asSlice(block + 192, 16).fill(1)
        t.data.set(ExpertPacking.i16, block + 208, java.lang.Float.floatToFloat16(32768f))
      val weights = ExpertSet(t, t, t)
      val input = Array.fill(width)(Math.scalb(1f, 121))
      Using.resource(ExpertKernel(weights, 1, 1, 1, arithmetic = ExpertArithmetic.Q8)) { kernel =>
        val prepared = new Array[Float](width)
        val direct = new Array[Float](width)
        kernel.add(PreparedExperts(weights, arena), 0, 1f, input, Activation.Linear, prepared)
        kernel.add(weights, 0, 1f, input, Activation.Linear, direct)
        assert(prepared.forall(_ == 0f), clues(prepared(0)))
        assert(direct.forall(_ == 0f), clues(direct(0)))
      }
    }
  }

  test("integer selection preserves float precision on partial F16 rows and scheduling tails") {
    Using.resource(Arena.ofShared()) { arena =>
      def tensor(rows: Int, cols: Int, seed: Int) = ExpertFixture.quantized("m", IArray(1, rows, cols), GgmlType.F16, seed, arena)
      val set = ExpertSet(tensor(19, 37, 11), tensor(19, 37, 12), tensor(37, 19, 13))
      val prepared = PreparedExperts(set, arena)
      val x = Fixtures.randomVector(37, 4)
      val expected = new Array[Float](37)
      Using.resource(ExpertKernel(set, 1, 1, 3))(_.add(set, 0, 1f, x, Activation.Silu, expected))
      for mode <- Seq(ExpertArithmetic.Q8, ExpertArithmetic.Q8Per32) do
        val actual = new Array[Float](37)
        Using.resource(ExpertKernel(set, 1, 1, 3, arithmetic = mode))(_.add(prepared, 0, 1f, x, Activation.Silu, actual))
        assertEquals(actual.toSeq, expected.toSeq)
    }
  }

  test("K formats accept only complete weight blocks") {
    for width <- Seq(1, 31, 32, 255, 257, 511); group <- Seq(32, 256) do
      intercept[IllegalArgumentException](Q8VectorRow(width, group))
      intercept[IllegalArgumentException](Q8LaneRow(width, group))
  }

  test("decoded expert rows keep the reference lane order after the half kernel warms up") {
    val lanes = ExpertRows.lanes
    assume(Set(4, 8, 16)(lanes), "requires vector expert rows")
    Using.resource(Arena.ofConfined()) { arena =>
      val width = 2 * lanes + 5
      val blocks = width / lanes
      val t = ExpertFixture.quantized("half", IArray(41, width), GgmlType.F16, 11, arena)
      val x = Fixtures.randomVector(width, 4)
      val weights = Dequant.all(t)
      val expected = Vector.tabulate(t.rows) { r =>
        val base = r * width
        val partials = Array.tabulate(lanes) { lane =>
          (0 until blocks).foldLeft(0f) { (sum, block) =>
            val col = block * lanes + lane
            MulAdd(weights(base + col), x(col), sum)
          }
        }
        (blocks * lanes until width).foldLeft(partials.foldLeft(0f)(_ + _))((sum, i) => sum + weights(base + i) * x(i))
      }
      val row = ExpertRows(width, vectorized = true)
      // Compare a cold row and the same row after the JIT has seen thousands of dots.
      for pass <- 0 until 512 do
        val actual = Vector.tabulate(t.rows)(r => row.single(t, r, width, x, 0))
        assertEquals(actual, expected, clues(pass))
    }
  }
