package scallama.model

import scallama.{CardSuite, Fixtures, PromptBlocks, Top}
import scallama.cuda.CudaBackend
import scala.util.Using

/** Compare the whole prompt score row so that a stable first sampled token cannot hide a difference. */
class FixedPrefillCudaSuite extends CardSuite:
  test("packed lanes and a sibling replay have the same prompt scores as isolated fixed blocks") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda)
    Using.resource(CudaBackend()) { gpu =>
      val model = Transformer(gpu, Fixtures.quantized.get, maxBatch = 128)
      assume(model.canSharePrefixes)
      val schedule = PromptBlocks(model.maxBatch)
      val prefix = Input.tokens(Array.tabulate(64)(i => 11 + i % 29))
      val tail = Input.tokens(Array.tabulate(25)(i => 100 + i))
      val sibling = tail.take(24) ++ Input.tokens(Array(220))
      val other = Input.tokens(Array.tabulate(7)(i => 75 + i))
      for paged <- Seq(false, true) do
        def slot() = model.newSession(192, paged, SessionCache.First, cuts = false, pages = false)
        def pass(parts: (model.Session, Array[Input])*): Seq[Array[Float]] =
          model.evalPromptBlock(parts, schedule.rows(0, 64), None, () => ()).map {
            case scores: Array[Float] => scores.clone()
            case _: Top => fail("expected the complete score row")
          }
        def same(row: Array[Float], reference: Array[Float]): Unit =
          val diff = row.indices.find(i => java.lang.Float.floatToRawIntBits(row(i)) != java.lang.Float.floatToRawIntBits(reference(i)))
          assertEquals(diff, None, s"first differing vocabulary index with paged=$paged")
        val cold = slot()
        pass(cold -> prefix)
        val reference = pass(cold -> tail).head
        assert(reference.forall(_.isFinite))
        val donor = slot()
        val first = slot()
        // Change the physical start of the donor's rows in both passes.
        pass(first -> other, donor -> prefix)
        donor.certifyPrefix(64)
        val firstRef = pass(first -> other, donor -> sibling).head
        val reader = if paged then
          val s = slot()
          s.borrow(donor, prefix ++ tail, 64)
          assertEquals(s.fixedPrefix, 64)
          s
        else
          assertEquals(donor.truncate(64), 64)
          donor
        val mate = slot()
        pass(mate -> other)
        val packed = pass(mate -> other, reader -> tail)
        same(packed.head, firstRef)
        same(packed.last, reference)
    }
  }
