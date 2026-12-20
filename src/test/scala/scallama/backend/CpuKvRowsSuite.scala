package scallama.backend

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.{Random, Using}

class CpuKvRowsSuite extends munit.FunSuite:
  /** What attention on the processor reads of a stored row: the float itself, or scale times code. */
  private def read(cache: CpuBackend.Kv, layer: Int, position: Int, width: Int): (Array[Float], Array[Float]) =
    CpuPagedKv.row(cache, cache.layout.layers(layer).slot(position)) { (block, slot) =>
      block.packed match
        case None => (block.k(layer).slice(slot * width, (slot + 1) * width), block.v(layer).slice(slot * width, (slot + 1) * width))
        case Some(packed) => (CpuQ8Kv.floats(packed.k(layer), slot, 1, width), CpuQ8Kv.floats(packed.v(layer), slot, 1, width))
    }

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); paged <- Seq(true, false) do
    test(s"$format rows of a ${if paged then "paged" else "plain"} cache are copied as they are stored, and read as attention reads them") {
      Using.resource(CpuBackend(format)) { cpu =>
        val rng    = Random(4711)
        val widths = Seq(34, 0, 65)
        val layout = KvLayout.dense(1300, widths)
        val cache  = if paged then cpu.pagedKvCache(layout) else cpu.kvCache(layout)
        cpu.prepareKvAppend(cache, 0, 1300)
        for layer <- Seq(0, 2); position <- 0 until 1300 by 5 do
          def plane = Array.fill(5 * widths(layer))(rng.nextFloat() * 8 - 4)
          cpu.kvStore(cache, layer, Span(0, 5, position), plane, plane)
        val arena  = Arena.ofAuto()
        val packed = format == KvCacheType.Q8
        // A row, a stretch across two pages, whole pages, and more pages than one core copies.
        for layer <- Seq(0, 2); (first, count) <- Seq((0, 150), (0, 1), (63, 2), (64, 64), (70, 1), (97, 53), (3, 1297), (1299, 1), (5, 0)) do
          val width = widths(layer)
          val row   = CpuKvRows.rowBytes(cache, layer, packed)
          assertEquals(row, if packed then KvCacheType.q8RowBytes(width) else width * 4L)
          val bytes = count * row
          val (keys, values) = (arena.allocate(bytes + 8), arena.allocate(bytes + 8))
          Seq(keys, values).foreach(_.fill(0x55.toByte))
          CpuKvRows.copy(cache, layer, first, count, keys.asSlice(0, bytes), values.asSlice(0, bytes))
          def floats(plane: java.lang.foreign.MemorySegment): Array[Float] =
            if packed then CpuQ8Kv.floats(plane.asSlice(0, bytes).toArray(ValueLayout.JAVA_BYTE), 0, count, width)
            else plane.asSlice(0, bytes).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)
          val (k, v) = (floats(keys), floats(values))
          for at <- 0 until count do
            val (wantK, wantV) = read(cache, layer, first + at, width)
            assertEquals(k.slice(at * width, (at + 1) * width).toList, wantK.toList, clues(layer, first, at))
            assertEquals(v.slice(at * width, (at + 1) * width).toList, wantV.toList, clues(layer, first, at))
          // Nothing is written behind the rows asked for.
          for plane <- Seq(keys, values); i <- 0 until 8 do assertEquals(plane.get(ValueLayout.JAVA_BYTE, bytes + i), 0x55.toByte)
      }
    }

  test("a plane too small for the rows is refused before anything is copied") {
    Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
      val cache = cpu.kvCache(KvLayout.dense(8, Seq(4)))
      val arena = Arena.ofAuto()
      val keys  = arena.allocate(127).fill(0x55.toByte)
      intercept[IllegalArgumentException](CpuKvRows.copy(cache, 0, 0, 8, keys, arena.allocate(128)))
      assert(keys.toArray(ValueLayout.JAVA_BYTE).forall(_ == 0x55.toByte))
    }
  }
