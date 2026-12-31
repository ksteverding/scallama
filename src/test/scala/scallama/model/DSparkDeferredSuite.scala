package scallama.model

import scallama.{Inkling2Fixtures, Top}
import scallama.backend.{CpuBackend, Rotation, Span}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class DSparkDeferredSuite extends munit.FunSuite, DSparkChecks:
  test("plain steps share the context projections when the next block is requested") {
    val pair = TinyDSpark()
    val stores = ArrayBuffer.empty[Int]
    val counting = new CpuBackend():
      override def storeKeysValues(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf, kvHeads: Int, headDim: Int,
          keyNorm: Option[Weight], valueNorm: Option[Weight], eps: Float, rotation: Rotation): Unit =
        stores += span.n
        super.storeKeysValues(cache, layer, span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)
    pair.withFiles { (target, file) =>
      Using.resource(counting) { cpu =>
        val model = Transformer(cpu, target, maxBatch = 8, longPasses = Some(false))
        val config = DSparkConfig.from(file, target, model.config)
        val drafter = DSparkDrafter[model.type](model, file, config, 7, pair.context, initialPositions = 16)
        val tokens = Array.tabulate(48)(i => (i * 11 + 9) % pair.vocab)
        val w = Inkling2Fixtures.withTiny((_, weights) => weights)
        Using.resource(model.newSession(pair.context)) { session =>
          def read(n: Int): Unit =
            session.eval(Input.tokens(tokens.slice(session.position, session.position + n))): Unit
            drafter.follow(session, n, None)
          def check(): Unit =
            val p = session.position
            val features = targetTaps(w, pair.targetLayers, tokens.take(p))
            val ref = DSparkReference(pair, w, features, tokens(p), 4)
            val rows = ArrayBuffer.empty[Array[Float]]
            drafter.draftBatch(Seq(drafter.Start(session, 0, tokens(p))), 4, None) {
              case (_, scores: Array[Float]) =>
                rows += scores
                Some(scallama.argMax(scores))
              case (_, _: Top) => fail("expected full logits")
            }
            assertEquals(rows.size, 4)
            rows.zip(ref.logits).foreach((got, expected) => near(got, expected, s"after $p inputs"))
          read(8)
          stores.clear()
          for _ <- 1 to 5 do read(1)
          assertEquals(stores.toList, Nil)
          check()
          assertEquals(stores.toList, List.fill(3)(5) ++ List.fill(3)(5))
          // More steps than fit in the tap buffers, cache growth and a multi-row pass.
          for _ <- 1 to 13 do read(1)
          read(7)
          check()
          session.mark()
          for _ <- 1 to 4 do read(1)
          assertEquals(session.truncate(33), 33)
          read(1)
          check()
        }
      }
    }
  }
