package scallama.model

import scallama.backend.{CpuBackend, Span}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Count operations of the real drafter, without timing the processor. */
class DSparkWorkSuite extends munit.FunSuite:
  private val pair = TinyDSpark()

  private final class Counting extends CpuBackend():
    val spans = ArrayBuffer.empty[(Int, Span, Int)]
    val writes = ArrayBuffer.empty[Int]
    val reads = ArrayBuffer.empty[Int]
    override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int,
        scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
      spans += ((layer, span, window))
      super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)
    override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
      writes += elems
      super.write(dst, src, elems)
    override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
      reads += dst.length
      super.read(src, offset, dst)

  private def draft(position: Int, length: Int)(inspect: Counting => Unit): Unit =
    pair.withFiles { (target, file) =>
      Using.resource(Counting()) { cpu =>
        val model = Transformer(cpu, target, maxBatch = 16)
        val config = DSparkConfig.from(file, target, model.config)
        val block = DSparkBlock[model.type](model, file, config, pair.blockSize - 1, 16, pair.context)
        val cache = block.newCache()
        for at <- 0 until position by 16 do
          val n = (position - at).min(16)
          block.takeBefore(config.taps.head, n)
          block.takeAfter(model.config.layers - 1, n)
          block.append(cache, at, 0, n)
        cpu.writes.clear()
        cpu.reads.clear()
        block.propose(cache, position, 3, length, None)(_ => Some(4))
        inspect(cpu)
      }
    }

  test("one attention call per layer with a common left edge before and after the ring wraps") {
    for p <- Seq(pair.preceding + 1, 42) do
      draft(p, 4) { cpu =>
        assertEquals(cpu.spans.size, pair.layers)
        for (layer, span, window) <- cpu.spans do
          assertEquals(span.n, 5)
          for row <- 0 until span.n do
            assertEquals(span.firstKey(row, window), if pair.windowed(layer) then p - pair.preceding else 0)
            assertEquals(span.untilKey(row, window), p + 5)
      }
  }

  test("the Markov correction stays with the logits and the last step needs no new state") {
    draft(13, 7) { cpu =>
      assertEquals(cpu.writes.toList, List.fill(7)(2 * pair.rank))
      assertEquals(cpu.reads.sorted.toList, (List.fill(6)(2 * pair.rank) ++ List.fill(7)(pair.vocab)).sorted)
    }
  }
