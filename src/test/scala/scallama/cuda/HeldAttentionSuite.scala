package scallama.cuda

import scallama.Fixtures
import scallama.backend.{Backend, CpuBackend, CpuKvRows, CpuQ8Kv, Heads, HeldRows, KvCacheType, KvLayout, Span}
import java.lang.foreign.{Arena, ValueLayout}
import scala.collection.mutable
import scala.util.{Random, Using}

/** Attention on the card to rows a processor cache holds (`Backend.overRows`), against the
  * card's attention to the same rows in a cache of its own.
  */
class HeldAttentionSuite extends munit.FunSuite:
  private val (heads, kvHeads, headDim) = (4, 2, 64)
  private val width = kvHeads * headDim
  private val shape = Heads(heads, kvHeads, headDim, Int.MaxValue)
  private val scale = (1 / Math.sqrt(headDim)).toFloat

  private def upload(b: Backend)(data: Array[Float]): b.Buf =
    val buf = b.alloc(data.length)
    b.write(buf, data, data.length)
    buf

  /** A paged processor cache of `stored` random rows, and the rows as its attention reads them. */
  private def history(cpu: CpuBackend, positions: Int, stored: Int, rng: Random): (CpuBackend.Kv, Array[Float], Array[Float]) =
    val held = cpu.pagedKvCache(KvLayout.dense(positions, Seq(width)))
    cpu.prepareKvAppend(held, 0, stored)
    for at <- 0 until stored by 500 do
      val n = Math.min(500, stored - at)
      def plane = Array.fill(n * width)(rng.nextFloat() * 4 - 2)
      cpu.kvStore(held, 0, Span(0, n, at), plane, plane)
    val packed = cpu.kvFormat == KvCacheType.Q8
    val planes = Seq.fill(2)(Arena.ofAuto().allocate(stored * CpuKvRows.rowBytes(held, 0, packed)))
    CpuKvRows.copy(held, 0, 0, stored, planes(0), planes(1))
    val Seq(keys, values) = planes.map { plane =>
      if packed then CpuQ8Kv.floats(plane.toArray(ValueLayout.JAVA_BYTE), 0, stored, width) else plane.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)
    }
    (held, keys, values)

  private final class Fixture(val gpu: CudaBackend, cpu: CpuBackend, positions: Int, stored: Int, rows: Int):
    private val rng = Random(977)
    private val (processor, keys, values) = history(cpu, positions, stored, rng)
    private val cache = gpu.kvCache(KvLayout.dense(positions, Seq(width)))
    gpu.kvStore(cache, 0, Span(0, stored, 0), upload(gpu)(keys), upload(gpu)(values))
    private val q = upload(gpu)(Array.fill(rows * heads * headDim)(rng.nextFloat() * 2 - 1))
    private val out = Seq.fill(2)(gpu.alloc(rows * heads * headDim))
    private val over = gpu.overRows.getOrElse(fail("the card attends to held rows"))
    /** The rows the processor was asked for, as first row and count. */
    val copied = mutable.ArrayBuffer.empty[(Int, Int)]

    def rowsOf(of: HeldRows.Of): HeldRows = HeldRows(of, width, positions, cpu.kvFormat == KvCacheType.Q8, (first, count, k, v) =>
      copied += ((first, count))
      CpuKvRows.copy(processor, 0, first, count, k, v))

    private def result(buf: gpu.Buf, span: Span): Array[Float] =
      val all = new Array[Float](rows * heads * headDim)
      gpu.read(buf, 0, all)
      all.slice(span.row0 * heads * headDim, (span.row0 + span.n) * heads * headDim)

    def own(span: Span): Array[Float] =
      gpu.attention(q, cache, 0, span, heads, kvHeads, headDim, scale, Int.MaxValue, out(0))
      result(out(0), span)

    def held(span: Span, of: HeldRows.Of): Array[Float] =
      over.attend(q, rowsOf(of), span, shape, scale, out(1), None)
      result(out(1), span)

  private val cards = Seq[(String, () => CudaBackend)](
    "float16" -> (() => CudaBackend(kvCacheType = KvCacheType.Native)),
    "float32" -> (() => CudaBackend(exact = true, kvCacheType = KvCacheType.Native)),
    "Q8" -> (() => CudaBackend(kvCacheType = KvCacheType.Q8)))

  test("an exact card does not take 8-bit rows, nor any card another cap of scores; heads with a window it takes") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for exact <- Seq(true, false) do Using.resource(CudaBackend(exact = exact, kvCacheType = KvCacheType.Native)) { gpu =>
      val over = gpu.overRows.getOrElse(fail("the card attends to held rows"))
      assertEquals(over.supports(shape, None, packed = false), true)
      assertEquals(over.supports(shape, None, packed = true), !exact)
      assertEquals(over.supports(shape.copy(window = 64), None, packed = false), true)
      assertEquals(over.supports(shape, Some(50f), packed = false), false)
      assertEquals(over.supports(shape.copy(heads = 3), None, packed = false), false)
    }
  }

  for (card, make) <- cards; host <- Seq(KvCacheType.Native, KvCacheType.Q8) if card != "float32" || host != KvCacheType.Q8 do
    test(s"a $card card attends to rows a $host processor cache holds as to those rows in its own cache, and takes each row once in a walk") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(make()) { gpu =>
        Using.resource(CpuBackend(host)) { cpu =>
          val f = Fixture(gpu, cpu, positions = 200, stored = 190, rows = 16)
          assert(gpu.overRows.exists(_.supports(shape, None, host == KvCacheType.Q8)))
          // The card's own 8-bit cache rounds float32 rows once more than the float16 copy does.
          val bound = if card == "Q8" && host == KvCacheType.Native then 0.02 else 2e-5
          def same(span: Span, of: HeldRows.Of, want: Array[Float]): Unit =
            val error = Fixtures.relativeError(f.held(span, of), want)
            assert(error < bound, clues(span, error))
          val batches = (0 until 96 by 16).map(Span(0, 16, _))
          val wanted = batches.map(f.own)
          val walk = HeldRows.Of(new Object, 0, cpu)
          batches.lazyZip(wanted).foreach(same(_, walk, _))
          // Each batch of a walk brings its own rows only.
          assertEquals(f.copied.toList, batches.map(s => (s.pos0, s.n)).toList)
          f.copied.clear()
          // Rows of a batch that begin behind others in the buffers, as a second sequence's do.
          val behind = Span(5, 7, 96)
          same(behind, walk, f.own(behind))
          // Another layer's rows, a batch that does not follow the last, and a later pass: all anew.
          same(Span(0, 16, 103), HeldRows.Of(walk.pass, 1, cpu), f.own(Span(0, 16, 103)))
          same(Span(0, 16, 140), HeldRows.Of(walk.pass, 1, cpu), f.own(Span(0, 16, 140)))
          same(Span(0, 16, 156), HeldRows.Of(new Object, 1, cpu), f.own(Span(0, 16, 156)))
          same(Span(0, 16, 172), HeldRows.Of(walk.pass, 1, cpu.toString), f.own(Span(0, 16, 172)))
          // Where the card's own attention gathers rows into the same block, the copy is gone.
          val gathers = card == "Q8"
          assertEquals(f.copied.toList, List((if gathers then 0 else 96, if gathers then 103 else 7), (0, 119), (0, 156), (0, 172), (0, 188)))
          intercept[IllegalArgumentException](f.held(Span(0, 16, 190), walk))
          intercept[IllegalArgumentException](f.held(Span(0, 4, 0, causal = false), walk))
        }
      }
    }

  for (card, make) <- cards; host <- Seq(KvCacheType.Native, KvCacheType.Q8) if card != "float32" || host != KvCacheType.Q8 do
    test(s"a $card card attends with a window to the ring of a $host processor cache, alone and between batches of a layer over every row") {
      assume(Fixtures.hasCuda, "needs CUDA")
      val (window, batch, positions) = (40, 16, 200)
      Using.resource(make()) { gpu =>
        Using.resource(CpuBackend(host)) { cpu =>
          val packed = host == KvCacheType.Q8
          val over = gpu.overRows.getOrElse(fail("the card attends to held rows"))
          /** Batches of 16 rows through the layers `order`, each against the card's own attention:
            * the rows the windowed layer 0 was asked for, as first row and count.
            */
          def walk(order: Seq[Int]): List[(Int, Int)] =
            val rng = Random(31)
            // Layer 0 keeps a ring of the window and a batch; layer 1 keeps every row.
            val ring = cpu.kvCache(KvLayout.windowed(positions, IndexedSeq(width, width), IndexedSeq(window, Int.MaxValue))(_ => batch))
            assertEquals(ring.layout.layers.map(_.capacity), IndexedSeq(window - 1 + batch, positions))
            val own = gpu.kvCache(KvLayout.dense(positions, Seq(width, width)))
            val q = upload(gpu)(Array.fill(batch * heads * headDim)(rng.nextFloat() * 2 - 1))
            val out = Seq.fill(2)(gpu.alloc(batch * heads * headDim))
            val pass = new Object
            val copied = mutable.ArrayBuffer.empty[(Int, Int)]
            def read(buf: gpu.Buf) =
              val all = new Array[Float](batch * heads * headDim)
              gpu.read(buf, 0, all)
              all
            for at <- 0 until 160 by batch; layer <- order do
              val span = Span(0, batch, at)
              def plane = Array.fill(batch * width)(rng.nextFloat() * 4 - 2)
              cpu.kvStore(ring, layer, span, plane, plane)
              // The card's own cache takes the rows as the processor's holds them.
              val planes = Seq.fill(2)(Arena.ofAuto().allocate(batch * CpuKvRows.rowBytes(ring, layer, packed)))
              CpuKvRows.copy(ring, layer, at, batch, planes(0), planes(1))
              val Seq(k, v) = planes.map { p =>
                if packed then CpuQ8Kv.floats(p.toArray(ValueLayout.JAVA_BYTE), 0, batch, width) else p.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)
              }
              gpu.kvStore(own, layer, span, upload(gpu)(k), upload(gpu)(v))
              val seen = if layer == 0 then window else Int.MaxValue
              gpu.attention(q, own, layer, span, heads, kvHeads, headDim, scale, seen, out(0))
              val rows = HeldRows(HeldRows.Of(pass, layer, cpu), width, positions, packed, (first, count, keys, values) =>
                if layer == 0 then copied += ((first, count))
                CpuKvRows.copy(ring, layer, first, count, keys, values))
              over.attend(q, rows, span, shape.copy(window = seen), scale, out(1), None)
              val error = Fixtures.relativeError(read(out(1)), read(out(0)))
              // cuBLAS sees a shorter matrix for the shifted window. A different FP32 sum
              // can round a softmax weight to the adjacent half (1.49e-4 output error here).
              val bound = if card == "Q8" && !packed then 0.02
                          else if card == "float16" && span.pos0 >= seen then 2e-4
                          else 2e-5
              assert(error < bound, clues(order, layer, span, error))
            copied.toList
          // Between batches of the other layer the block holds that layer's rows: all anew. So it
          // does where the card's own 8-bit attention, the reference here, gathers into the block.
          val anew = List((0, 16), (0, 32), (0, 48), (9, 55))
          // Alone, a batch whose window reaches the first row brings its own rows only; then the
          // rows its first row sees and its own.
          val alone = walk(Seq(0))
          assertEquals(alone.take(4), if card == "Q8" then anew else List((0, 16), (16, 16), (32, 16), (9, 55)))
          val between = walk(Seq(1, 0))
          assertEquals(between.take(4), anew)
          assert((alone.drop(3) ++ between.drop(3)).forall(_._2 == window - 1 + batch), (alone, between))
        }
      }
    }

  test("a history larger than what is on its way at once reaches the card in pieces") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true, kvCacheType = KvCacheType.Native)) { gpu =>
      Using.resource(CpuBackend(KvCacheType.Native)) { cpu =>
        val piece = ((HeldAttention.StagingBytes - 16) / (2 * width * 4L)).toInt
        val stored = piece + 1500
        val f = Fixture(gpu, cpu, positions = stored, stored = stored, rows = 4)
        val span = Span(0, 4, stored - 4)
        val error = Fixtures.relativeError(f.held(span, HeldRows.Of(new Object, 0, cpu)), f.own(span))
        assert(error < 2e-5, clues(error))
        assertEquals(f.copied.toList, List((0, piece), (piece, 1500)))
      }
    }
  }
