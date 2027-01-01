package scallama.model

import scallama.CardSuite
import scala.util.Using
import scallama.backend.{Backend, CpuBackend, CpuStateParking, KvCacheType, KvPages, StateParking}
import scallama.cuda.CudaBackend

/** A sequence of a model with recurrent state that comes back from host memory into another slot, no copy of it left where it was,
  * goes on as it would have without that, to the bit.
  */
class ParkedStatesSuite extends CardSuite with TinyRecurrentFiles:
  private def cpu(kv: KvCacheType) = new CpuBackend(kv):
    override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
      Right(CpuStateParking(shape, budget.get))
  private val backends = Seq[(String, Boolean, () => Backend)](
    ("the processor", false, () => cpu(KvCacheType.Native)),
    ("the processor in 8 bits", false, () => cpu(KvCacheType.Q8)),
    ("a card in 16 bits", true, () => CudaBackend()),
    ("a card in 32 bits", true, () => CudaBackend(exact = true)),
    ("a card in 8 bits", true, () => CudaBackend(kvCacheType = KvCacheType.Q8)),
  )

  // A place before the first whole page, one on the border of two pages, and one behind two pages in the middle of a block.
  for (kind, file) <- files; (device, card, backendOf) <- backends do
    test(s"a sequence of $kind comes back from host memory to a place where it was marked, and to where it stood, on $device") {
      assume(!card || (scallama.Fixtures.hasCuda && scallama.Fixtures.parksOnHost), "needs CUDA and host memory to park in")
      file { gguf =>
        Using.resource(backendOf()) { backend =>
          val model = Transformer(backend, gguf, maxBatch = 64)
          val rows  = ParkedStates[model.type](model)(model.backend.stateParking(ParkedStates.shape(model, 256), 0L, Some(1L << 30)).fold(fail(_), identity))
          def session() = model.newSession(256, paged = false, first = 32, cuts = false, pages = false)
          for at <- Seq(43, 128, 134) do
            val prompt = said(1, at) ++ said(4, 30)
            val ends   = Seq(17, at / 2 + 9, at).distinct.sorted
            def begun() =
              val made = session()
              read(made, prompt.take(at))(ends*)
              made.mark()
              read(made, prompt.drop(at))(9, 30)
              read(made, said(6, 3))(1, 2, 3)
              made
            val (gone, stays) = (begun(), begun())
            val stood = prompt ++ said(6, 3)
            assertEquals(rows.markPositions(gone, 1), Seq(at, stood.length))
            assertEquals(rows.markPositions(gone, at + 1), Seq(stood.length))
            val pages = (0 until stood.length / KvPages.BlockSize).map { page =>
              val to = rows.via.allocate().get
              rows.out(gone, page, to)
              to
            }
            val states = rows.markPositions(gone, 1).map { place =>
              val to = IndexedSeq.fill(rows.via.pages(place))(rows.via.allocate().get)
              rows.out(gone, place, to)
              place -> to
            }.toMap
            rows.via.finish()
            gone.close()

            def back(to: model.Session, text: Array[Input], place: Int): Unit =
              assertEquals(rows.back(to, text, place)(Some((pages.take(place / KvPages.BlockSize), states(place)))), place)
              assertEquals(to.position -> to.commonPrefix(text), place -> place)
            // Where it stood: the next turn goes on behind the answer.
            val next = stood ++ said(8, 20)
            def goesOn(of: model.Session, text: Array[Input], from: Int) = read(of, text.drop(from))(3, text.length - from) ++ read(of, said(9, 3))(1, 2, 3)
            val whole = session()
            back(whole, next, stood.length)
            assertEquals(goesOn(whole, next, stood.length), goesOn(stays, next, stood.length))
            // Where it was marked, into a slot that holds a beginning of the text with a mark of its own.
            val other = prompt.take(at) ++ said(5, 25)
            val partly = session()
            read(partly, prompt.take(17))(17)
            partly.mark()
            back(partly, other, at)
            assertEquals(stays.truncate(at), at)
            val expected = goesOn(stays, other, at)
            assertEquals(goesOn(partly, other, at), expected)
            // The place is there again, and so is its own mark before it.
            assertEquals(partly.truncate(at), at)
            assertEquals(goesOn(partly, other, at), expected)
            assertEquals(partly.truncate(at - 1), 17)
            // What is gone in the meantime does not come back.
            assertEquals(rows.back(partly, other, at)(None), 17)
            (pages ++ states.values.flatten).foreach(rows.via.free)
            Seq(stays, whole, partly).foreach(_.close())
        }
      }
    }
