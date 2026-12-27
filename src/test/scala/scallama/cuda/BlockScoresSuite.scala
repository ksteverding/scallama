package scallama.cuda

import scallama.backend.Span
import scallama.withValue

class BlockScoresSuite extends munit.FunSuite:
  test("score buffers cover each row once within the byte limit") {
    val pieces = CudaStreams.scoreBytes.withValue(java.lang.Long.valueOf(180L)) {
      CudaStreams.scorePieces(Span(7, 59, 1), 4)
    }
    assertEquals(pieces.flatMap((start, n, _) => start until start + n), 0 until 59)
    for (start, n, blocks) <- pieces do
      assert(n > 0 && 4L * n * blocks <= 180, clues(start, n, blocks))
      assertEquals(blocks, (1 + start + n) / 4)

    // At 262,144 blocks a row takes one MiB. Row 33 needs a second buffer.
    val last = (1 << 20) + 1
    assertEquals(CudaStreams.scorePieces(Span(0, 33, last - 33), 4),
      Seq((0, 32, 262144), (32, 1, 262144)))
  }
