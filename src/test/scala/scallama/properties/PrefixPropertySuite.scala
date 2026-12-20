package scallama.properties

import scallama.PrefixReuse
import scallama.backend.{CpuBackend, KvPages}
import scallama.model.{Input, SlidingWindowFixture, Transformer}
import scala.util.Using

/** Sharing of whole pages between the slots of the CPU backend (no card). */
class PrefixPropertySuite extends PropertySuite:
  test("every property of borrowed prefixes, in one pass over the cases") {
    SlidingWindowFixture.modelFile(42, everywhere = true, trained = 4 * KvPages.BlockSize, assistant = true) { file =>
      runProperties(PrefixTarget(file), PrefixTarget.titles, 100, 4, 24)
    }
  }

  test("the generated cases did borrow pages and did make a request wait (the properties above are not vacuous)") {
    println(s"borrows that gained pages: ${PrefixTarget.borrows.get}, requests made to wait: ${PrefixTarget.waits.get}")
    assert(PrefixTarget.borrows.get > 0 && PrefixTarget.waits.get > 0)
  }

  test("a reader appends with dense replay logits after its donor rewrites a borrowed page") {
    val page = KvPages.BlockSize
    val context = 2 * page
    SlidingWindowFixture.modelFile(42, everywhere = true, trained = context) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = page)
        def slot() = model.newSession(context, paged = true, first = context, cuts = false, pages = false)
        val donor = slot()
        val reader = slot()
        val dense = model.newSession(context)
        try
          val prompt = Input.tokens(SlidingWindowFixture.tokens(page + 1, 1))
          donor.eval(prompt.take(page))
          val kept = PrefixReuse[model.type](model).borrow(reader, prompt, 0, Seq(donor, reader))
          assertEquals(kept, page)
          assertEquals(donor.truncate(page / 2), page / 2)
          donor.eval(Input.tokens(Array.fill(page / 2)(2)))
          val logits = reader.eval(prompt.drop(kept))
          assertEquals(PrefixTarget.replayMismatch(logits, dense.eval(prompt)), None)
        finally Seq(dense, reader, donor).foreach(_.release())
      }
    }
  }
