package scallama.model

import scallama.SoftCard
import scallama.backend.KvCacheType
import scallama.cuda.CudaBackend

import scala.util.{Failure, Success, Try, Using}

/** A sequence is made of many allocations. Whichever of them the card refuses, none of those before it may stay: nobody
  * has their addresses, and on a small card the next sequence would not fit.
  */
class SessionShortageSuite extends TinyRecurrentFiles:
  private val models = files :+ ("sliding windows" -> (SlidingWindowFixture.modelFile(7L)(_)))

  for (name, file) <- models; packed <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    test(s"a sequence of $name ($packed) that gets no memory, at whichever allocation, leaves the card as it was") {
      assume(SoftCard.present, "only the software card refuses a chosen allocation")
      file { gguf =>
        Using.resource(CudaBackend(kvCacheType = packed)) { card =>
          val model = Transformer(card, gguf, maxBatch = 32)
          def made() = model.newSession(64, paged = false, first = 16, cuts = false, pages = false)
          made().release()
          val before = SoftCard.held
          def refusedAt(allocation: Int): Boolean =
            Try(SoftCard.refusing(allocation, Long.MaxValue)(made())) match
              case Failure(_) =>
                assert(SoftCard.held <= before, s"${SoftCard.held - before} left after allocation $allocation was refused")
                true
              case Success(session) =>
                session.release()
                false
          val refusals = Iterator.from(0).takeWhile(refusedAt).size
          assert(refusals > 1, refusals)
          Using.resource(made())(_.eval(Array.tabulate(20)(i => Input.token(1 + i % 3))).foreach(x => assert(!x.isNaN)))
        }
      }
    }
