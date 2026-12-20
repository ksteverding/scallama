package scallama

import java.util.concurrent.CancellationException
import scallama.tokenizer.BoundedJson

class ScopedSuite extends munit.FunSuite:
  test("an inner reader returns its result and restores the caller's limit") {
    val original = BoundedJson.depth
    val inner = BoundedJson.atDepth(19) {
      val limit = BoundedJson.atDepth(3)(BoundedJson.depth)
      assertEquals(BoundedJson.depth, 19)
      limit
    }
    assertEquals(inner, 3)
    assertEquals(BoundedJson.depth, original)
  }

  test("a cancelled embedding unwinds only its own scope") {
    val result = EmbeddingCancellation.during(() => false) {
      intercept[CancellationException] {
        EmbeddingCancellation.during(() => true)(EmbeddingCancellation.check())
      }
      EmbeddingCancellation.check()
      "done"
    }
    assertEquals(result, "done")
    EmbeddingCancellation.check()
  }
