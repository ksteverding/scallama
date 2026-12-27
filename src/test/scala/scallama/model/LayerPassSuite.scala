package scallama.model

import scallama.backend.{CpuBackend, KvCacheType, KvLayout, Span}
import scala.util.Using

/** A pass reads the rows it is given. A caller only allocates the residual stream: zeros on
  * the processor, on a card whatever the driver's memory held, and neither may reach a result.
  */
class LayerPassSuite extends munit.FunSuite:
  import SlidingWindowFixture.{batch, context, modelFile, tokens}

  test("a pass whole on one device starts from its embedded rows, whatever the stream held before") {
    modelFile(31, everywhere = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights[cpu.type](cpu, file, config)
        val stack = Layers[cpu.type](weights, config, batch)
        val walk = LayerPass[cpu.type](stack, config, file, batch, batch, None)
        val ids = tokens(batch, 3)
        val embedded = new Array[Float](batch * config.dim)
        ids.indices.foreach(i => weights.embed(ids(i), embedded, i * config.dim))
        val layout = KvLayout.windowed(context, config.kvWidths.toIndexedSeq, config.attention.map(_.window).toIndexedSeq)(_ => batch)

        /** The stream after all layers, where it held `before` in every element when the pass began. */
        def states(before: Float): Seq[Float] =
          val cache = cpu.kvCache(layout)
          val x = cpu.alloc(batch * config.dim)
          java.util.Arrays.fill(x, before)
          cpu.prepareKvAppend(cache, 0, batch)
          walk(x, embedded, batch, Seq(walk.Run(cache, None, Span(0, batch, 0), None, None, None)), false, at => Some(ids(at)), _ => None, None)
          x.toSeq

        val fresh = states(0f)
        assert(fresh.exists(_ != 0f), "the pass left a stream of zeros as it was")
        assertEquals(states(1.5f), fresh, "what the stream held before the pass reached its result")
      }
    }
  }

  test("a streamed Q8 prompt divides the store into independent rows with the same bytes as serial appends") {
    val largestStore = new java.util.concurrent.atomic.AtomicInteger
    class Processor extends CpuBackend(KvCacheType.Q8):
      override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
        largestStore.accumulateAndGet(span.n, Math.max)
        super.kvStore(cache, layer, span, k, v)

    val span = Span(row0 = 3, n = 253, pos0 = 61)
    val positions = 320
    modelFile(17, everywhere = true, trained = positions, family = "qwen3", attentionShape = Some(2 -> 34)) { file =>
      Using.resource(new Processor) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val stack = Layers[cpu.type](Weights[cpu.type](cpu, file, config), config, span.row0 + span.n)
        val layout = KvLayout.dense(positions, config.kvWidths.toIndexedSeq)
        val random = new scala.util.Random(474)
        def plane = Array.fill((span.row0 + span.n) * config.kvWidths.head)(random.nextFloat() * 8f - 4f)
        val (keys, values) = (plane, plane)
        def store(spans: Seq[Span]) =
          val cache = cpu.pagedKvCache(layout)
          cpu.prepareKvAppend(cache, 0, positions)
          val (k, v) = (keys.clone(), values.clone())
          stack.keep(0, spans.map(s => stack.Run(cache, None, s, None)), k, v)
          cache.paging.get.table.pages.flatMap { page =>
            val packed = page.packed.get
            Seq(packed.k(0).toIndexedSeq, packed.v(0).toIndexedSeq)
          }
        val serial = store((0 until span.n).map(i => Span(span.row0 + i, 1, span.pos0 + i)))
        assertEquals(store(Seq(span)), serial)
        if Runtime.getRuntime.availableProcessors() > 1 then
          assert(largestStore.get() < span.n, s"one store handled all ${largestStore.get()} prompt rows")
      }
    }
  }

  test("marking a dense prompt inside one batch needs no recurrent state") {
    modelFile(31, everywhere = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8)
        assert(model.multipliesAlike)
        val text = Input.tokens(tokens(3, 3))
        val question = Input.tokens(tokens(2, 5))
        Using.resources(model.newSession(context), model.newSession(context)) { (marked, plain) =>
          val first = marked.evalMarking(text, question).toList
          assertEquals(first, plain.eval(text ++ question).toList)
          assertEquals(marked.truncate(text.length), text.length)
          assertEquals(marked.eval(question).toList, first)
        }
      }
    }
  }
