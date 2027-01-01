package scallama.model

import scallama.{CardSuite, Fixtures, Lfm2MoeFixture}
import scallama.backend.{Backend, CpuBackend, CpuStateParking, KvPages, StateParking}
import scallama.cuda.CudaBackend
import scala.util.Using
import scala.util.control.NonFatal

/** A partial page and a convolution window must follow the right branch of a shared text. */
class Lfm2MoeStateSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(3, "min")
  import Lfm2MoeFixture.{Context, Vocabulary}

  private def processor = new CpuBackend():
    override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
      Right(CpuStateParking(shape, budget.get))

  private def withModel(card: Boolean, cap: Option[Long])(run: Transformer => Unit): Unit =
    Lfm2MoeFixture().withFile { file =>
      // The card is told the model, as by the engine: its recurrent kernels are there before the memory is planned.
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch = 64, positions = Context, slots = 2)
      val backend: Backend = if card then CudaBackend(exact = true, expertCacheBytes = cap, dense = Some(request)) else processor
      Using.resource(backend) { b =>
        val model = Transformer(b, file, maxBatch = 64, positions = Context)
        b.prefetch(0L)
        b.servingReady()
        run(model)
        for bytes <- cap do
          val use = b.expertCache.get
          assertEquals(use.cachedBytes, bytes)
          assert(use.streamedUses > 0 && use.residentUses > 0, clues(use))
      }
    }

  private val prefix = Input.tokens(Array.tabulate(KvPages.BlockSize + 3)(i => (i * 13 + i / 4) % Vocabulary))
  private val left = Input.tokens(Array(1, 4, 2, 7, 3, 5, 0, 9, 6, 8, 11))
  private val right = Input.tokens(Array(2, 9, 0, 6, 1, 8, 4, 7, 5, 3, 13))

  private def steps(session: Transformer#Session, suffix: Array[Input]): Seq[List[Float]] =
    suffix.iterator.map(token => session.eval(Array(token)).toList).toList

  private def fresh(model: Transformer, suffix: Array[Input]): Seq[List[Float]] =
    Using.resource(model.newSession(Context)) { session =>
      session.eval(prefix): Unit
      steps(session, suffix)
    }

  for (device, card, cap) <- Seq(("the processor", false, None), ("the card", true, None),
      ("the card with six expert slots", true, Some(6 * Lfm2MoeFixture.ExpertBytes))) do
    test(s"two LFM2.5 sessions share a mark, reject different suffixes and go on as fresh sessions on $device"):
      assume(!card || Fixtures.hasCuda, "needs CUDA")
      withModel(card, cap) { model =>
        val (first, second) = (fresh(model, left), fresh(model, right))
        assert(first != second)
        val kept = 5
        def reject(session: model.Session, accepted: Array[Input], rejected: Array[Input]): Unit =
          // A check of seven proposals keeps a state after the pending token and four winners.
          // The processor can mark the same place explicitly.
          if card then
            val inputs = accepted.take(kept) ++ rejected.take(3)
            model.evalRows(Seq(session -> inputs), _ => Sources.none, LogitRows(Seq(inputs.length)), None, () => (),
              retryable = true, decode = false, scheduled = false): Unit
          else
            steps(session, accepted.take(kept))
            session.mark()
            session.eval(rejected.take(3)): Unit
          assertEquals(session.truncate(prefix.length + kept), prefix.length + kept)

        Using.resource(model.newSession(Context)) { fork =>
          Using.resource(model.newSession(Context)) { source =>
            source.eval(prefix): Unit
            source.mark()
            assertEquals(Fork(model)(source, fork, prefix ++ right, prefix.length), prefix.length)
            reject(source, left, right)
            reject(fork, right, left)
            for i <- kept until left.length do
              val together = model.evalTogether(Seq(source -> Array(left(i)), fork -> Array(right(i))))
              assertEquals(together.map(_.toList).toList, List(first(i), second(i)), clues(i))
          }
          // The second session still owns the shared mark after the first has been released.
          assertEquals(fork.truncate(prefix.length), prefix.length)
          assertEquals(steps(fork, right), second)
        }
      }

    test(s"an LFM2.5 session restored behind a full page and a partial page continues as a fresh session on $device"):
      assume(!card || (Fixtures.hasCuda && Fixtures.parksOnHost), "needs CUDA and host memory to park in")
      withModel(card, cap) { model =>
        val rows = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, Context), 0L, Some(1L << 30)).fold(fail(_), identity))
        val kept = 5
        val position = prefix.length + kept
        val allocated = scala.collection.mutable.ArrayBuffer.empty[rows.via.Page]
        def page() =
          val p = rows.via.allocate().getOrElse(fail("no page to park the session"))
          allocated += p
          p
        try
          val expected = fresh(model, right).drop(kept)
          val pages = IndexedSeq.fill(position / KvPages.BlockSize)(page())
          val state = IndexedSeq.fill(rows.via.pages(position))(page())
          Using.resource(model.newSession(Context)) { source =>
            source.eval(prefix): Unit
            source.mark()
            steps(source, right.take(kept))
            assertEquals(rows.markPositions(source, 1), Seq(prefix.length, position))
            try
              for i <- pages.indices do rows.out(source, i, pages(i))
              rows.out(source, position, state)
              rows.via.finish()
            catch case NonFatal(error) =>
              rows.via.abandon(error)
              throw error
          }
          Using.resource(model.newSession(Context)) { back =>
            back.eval(prefix.reverse ++ left): Unit
            assertEquals(back.truncate(0), 0)
            assertEquals(rows.back(back, prefix ++ right, position)(Some(pages -> state)), position)
            assertEquals(steps(back, right.drop(kept)), expected)
          }
        finally
          allocated.foreach(rows.via.free)
          rows.via.close()
      }
