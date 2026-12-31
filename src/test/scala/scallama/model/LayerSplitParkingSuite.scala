package scallama.model

import scala.util.Using
import scallama.*
import scallama.backend.{CpuBackend, KvCacheType}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

class LayerSplitParkingSuite extends munit.FunSuite:
  import ParkedStore.Rows
  import SlidingWindowFixture.{batch, modelFile, tokens}

  private def bits(row: Array[Float]): List[Int] =
    assert(row.forall(_.isFinite))
    row.map(java.lang.Float.floatToRawIntBits).toList

  for format <- Seq(KvCacheType.Native, KvCacheType.Q8); paged <- Seq(false, true) do
    val layout = if paged then "shared pages" else "a plain cache"
    test(s"$format with $layout restores both layer ranges under one salt and one budget"):
      val context = 3 * Rows
      val prefix = 2 * Rows
      // Pooling code zero adds the fixture's tokenizer and keeps the decoder unpooled.
      modelFile(41, family = "qwen3", everywhere = true, trained = context, pooling = Some(0)) { file =>
        Using.Manager { use =>
          val split = LayerSplit(file, use(CpuBackend(format)), use(CpuBackend(format)), cut = 2, batch = batch, context = context)
          val whole = Transformer(use(CpuBackend(format)), file, maxBatch = batch, positions = context)
          val budget = 2 * whole.cacheBytes(Rows)
          val options = EngineOptions(device = Device.Cpu, contextSize = context, kvCacheType = format, parkedBytes = Some(budget), adapting = false)
          val tokenizer = Tokenizer.fromGguf(file)
          def slot() = use(split.newSession(context, paged, first = batch, cuts = false, pages = false))
          val source = slot()
          val reader = slot()
          val parking = Parking.of[split.type](split, options, "qwen3", drafting = false, sharing = paged)
            .getOrElse(fail("parking disabled")).fold(fail(_), identity)

          def read(seed: Int): Array[Input] =
            val text = Input.tokens(tokens(prefix + 3, seed))
            parking.arrives("a", text.take(Rows))
            parking.arrives("a", text)
            assertEquals(source.truncate(0), 0)
            source.history.cacheSalt = "a"
            source.eval(text)
            text

          def restore(text: Array[Input], salt: String): Option[Int] =
            val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 1, cacheSalt = salt)
            val command = Command.Generate(Job(request, Encoded(text, Nil), _ => (), Metrics(), tokenizer))
            val held = reader.history.cacheSalt
            reader.history.cacheSalt = salt
            parking.bringBack(reader, command, held, kept = 0, take = Parking.RestoreLimit.All)

          def check(text: Array[Input]): Unit =
            assertEquals(restore(text, "a"), Some(prefix))
            assertEquals(reader.commonPrefix(text), prefix)
            val reference = use(whole.newSession(context))
            reference.eval(text.take(prefix))
            for part <- Seq(text.drop(prefix), Array(Input.token(4))) do
              assertEquals(bits(reader.eval(part)), bits(reference.eval(part)))
            assertEquals(reader.truncate(0), 0)

          try
            val first = read(1)
            parking.park(source)
            val full = ParkedUse(bytes = budget, budget = budget, pages = 2, parked = prefix)
            assertEquals(parking.use, full)
            // Reuse the original slot before restoring, so neither range can refer to its old cache.
            val second = read(7)
            assertEquals(restore(first, "b"), None)
            assertEquals(reader.position, 0)
            check(first)
            parking.park(source)
            assertEquals(restore(first, "a"), None)
            assertEquals(reader.position, 0)
            check(second)
            assertEquals(parking.use, full.copy(lookups = 4, hits = 2, restored = 2L * prefix, parked = 2L * prefix, evicted = 2))
          finally parking.close()
          assertEquals(parking.use.bytes, 0L)
        }.get
      }
