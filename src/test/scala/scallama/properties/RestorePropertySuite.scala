package scallama.properties

import scallama.backend.KvPages
import scallama.model.SlidingWindowFixture

/** Parking whole pages of a slot and bringing them back, on the CPU backend (no card). */
class RestorePropertySuite extends PropertySuite:
  for ample <- Seq(true, false) do
    test(s"every property of a restore, in one pass over the cases (${if ample then "room for every page" else "a small store"})") {
      SlidingWindowFixture.modelFile(42, everywhere = true, trained = 4 * KvPages.BlockSize, assistant = true) { file =>
        runProperties(RestoreTarget(file, ample), RestoreTarget.titles, 40, 4, 24)
      }
    }

  test("the generated cases did bring pages back (the properties above are not vacuous)") {
    println(s"restores that brought pages back: ${RestoreTarget.restored.get}")
    assert(RestoreTarget.restored.get > 0)
  }
