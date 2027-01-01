package scallama.model

import scala.util.Using
import scallama.{CardSuite, Fixtures, withValue}
import scallama.backend.{Backend, CpuBackend, CpuStateParking, KvPages, StateParking}
import scallama.cuda.CudaBackend

class Qwen4IndexParkingSuite extends CardSuite:
  private def backendOf(card: Boolean): Backend =
    if card then CudaBackend()
    else new CpuBackend:
      override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
        Right(CpuStateParking(shape, budget.get))

  // The marks keep one, two and three keys of an open block. By the time they go out the sequence has completed all three blocks.
  private val ends = Seq(45, 86, 123, 182)
  private val prompt = Array.tabulate(ends.last)(i => Input.token((17 * i + i / 7) % 61))

  private def read(session: Transformer#Session, until: Int, mark: Boolean): Unit =
    for at <- ends.takeWhile(_ <= until) do
      session.eval(prompt.slice(session.position, at)): Unit
      if mark && at < until then session.mark()

  private def continuation(session: Transformer#Session) =
    Vector.tabulate(16)(i => session.eval(Array(Input.token((13 * i + 5) % 61))).map(java.lang.Float.floatToRawIntBits).toSeq)

  for (device, card) <- Seq("the processor" -> false, "a card" -> true) do
    test(s"Qwen4 restored at an old mark or at its last row gives the logits of the full index on $device") {
      assume(!card || (Fixtures.hasCuda && Fixtures.parksOnHost), "needs CUDA and host memory to park in")
      Qwen4File { file =>
        Using.Manager { use =>
          val backend = use(backendOf(card))
          val expected = Indexing.fullIndex.withValue(true) {
            val full = Transformer(backend, file, maxBatch = 64)
            ends.map { at =>
              at -> Using.resource(full.newSession(256)) { session =>
                read(session, at, mark = false)
                continuation(session)
              }
            }.toMap
          }

          val model = Transformer(backend, file, maxBatch = 64)
          val via = use(model.backend.stateParking(ParkedStates.shape(model, 256), 0L, Some(1L << 30)).fold(fail(_), identity))(using _.close())
          val rows = ParkedStates[model.type](model)(via)
          def pages(n: Int) = IndexedSeq.fill(n)(use(rows.via.allocate().get)(using rows.via.free(_)))
          val whole = pages(prompt.length / KvPages.BlockSize)
          val states = ends.map(at => at -> pages(rows.via.pages(at))).toMap
          Using.resource(model.newSession(256)) { source =>
            read(source, prompt.length, mark = true)
            assertEquals(rows.markPositions(source, 1), ends)
            try
              whole.indices.foreach(page => rows.out(source, page, whole(page)))
              states.foreach((at, state) => rows.out(source, at, state))
            finally rows.via.finish()
          }
          for at <- ends do Using.resource(model.newSession(256)) { fresh =>
            assertEquals(rows.back(fresh, prompt, at)(Some((whole.take(at / KvPages.BlockSize), states(at)))), at)
            assertEquals(continuation(fresh), expected(at), clues(at))
          }
        }.get
      }
    }
