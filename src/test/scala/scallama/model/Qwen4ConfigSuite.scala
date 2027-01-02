package scallama.model

import java.nio.file.Files
import scallama.Fixtures
import scala.util.Using
import scallama.gguf.GgufFile

/** What the engine reads of a Qwen4 file (docs/internal/qwen4-design.md): checks of the
  * reading alone; `Qwen4PassSuite` has those of the pass.
  */
class Qwen4ConfigSuite extends munit.FunSuite:
  // The published constants of qwen4:35b-a3b, and rows computed from them apart from the engine.
  private val multipliers = IArray(23703573157769L, 20109073645365L, 8052911324071L)
  private val moduli = IArray(10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)
  private val offsets = moduli.scanLeft(0)(_ + _).take(16)
  private val published = NgramShape(layer = 1, size = 3, headsPerSize = 8, width = 128, kernel = 4, endToken = 248044, imageToken = 248056, videoToken = 248057,
    multipliers, offsets, moduli)

  test("an index budget covering every possible context cannot request an index"):
    assertEquals(IndexerShape(1, 64, Int.MaxValue - 1, 3).exactUntil, Int.MaxValue)

  test("an indexer's plane size cannot wrap for a large layer count"):
    intercept[ArithmeticException](IndexerShape(1, 1, 1, 1).planes(Int.MaxValue, Int.MaxValue, raw = false))

  test("dilated convolution history cannot wrap"):
    intercept[ArithmeticException](published.copy(kernel = 1431655767).history)

  test("residual stream width cannot wrap"):
    intercept[ArithmeticException](scallama.backend.StreamSize(65536, 65536).width)

  test("a token and the two before it choose sixteen rows of the n-gram table") {
    assertEquals(published.rowsOf(IndexedSeq(198, 151644, 248045)).toSeq, Seq(2917962, 13964192, 29763633, 32130703, 44227128, 52344676,
      61563603, 70233835, 80405380, 94909205, 103975243, 118849317, 129380697, 139026171, 140284582, 153595640))
    assertEquals((published.heads, published.history, published.rows), (16, 9, 160003086))
  }

  test("a table is read only as rows of the hash's width, enough of them, with nothing between") {
    assert(published.reads(IArray(160003584, 128)))
    assert(published.reads(IArray(published.rows, 128)))
    assert(!published.reads(IArray(published.rows - 1, 128)))
    assert(!published.reads(IArray(160003584, 64)))
    // A third dimension between would have every row read from another's place.
    assert(!published.reads(IArray(160003584, 2, 128)))
    // A further dimension after the width is one only the count of dimensions tells apart.
    assert(!published.reads(IArray(160003584, 128, 2)))
  }

  test("an end token before a token cuts the window: what lies before it counts as end tokens") {
    val cut = Seq(9523262, 16009435, 21064418, 35028076, 41282008, 57303662, 63461276, 71410829, 87758833, 92117979, 104630130, 118612641,
      124886859, 139994191, 145909958, 158108534)
    assertEquals(published.rowsOf(IndexedSeq(198, 248044, 5)).toSeq, cut)
    assertEquals(published.rowsOf(IndexedSeq(198, 248044, 248044)).toSeq, cut)
    // The end token as the token itself cuts nothing.
    assertNotEquals(published.rowsOf(IndexedSeq(248044, 198, 5)).toSeq, published.rowsOf(IndexedSeq(248044, 198, 248044)).toSeq)
  }

  test("the header of qwen4:35b-a3b is read as four streams, an indexer and an n-gram layer") {
    val path = Fixtures.qwen4Header
    assume(Files.isRegularFile(path), s"$path is not here")
    Using.resource(GgufFile.open(path)) { f =>
      val c = ModelConfig.fromGguf(f)
      assertEquals((c.architecture, c.architecture.runnable), (Architecture.Qwen4, true))
      assertEquals((c.layers, c.dim, c.heads, c.vocabSize, c.trainedContext, c.ffnDim), (40, 2048, 16, 248320, 1048576, 512))
      assertEquals(c.experts, Some(ExpertShape(256, 8, 512)))
      assertEquals(c.streams, Some(StreamShape(4, 256)))
      assertEquals(c.indexer, Some(IndexerShape(4, 128, 2048, 4)))
      assertEquals(c.indexer.map(_.exactUntil), Some(2051))
      // The engine's own context stops short of the file's million.
      assertEquals(c.automaticContext, 32768)
      assertEquals(c.perLayerInput, None)
      assertEquals(c.recurrent.toSeq, Seq.tabulate(40)(l => l % 4 != 3))
      val attention = c.attention(3)
      assertEquals((attention.headDim, attention.kvHeads, attention.rotated, attention.ropeBase), (256, 2, Some(64), 1e7f))
      assertEquals(c.delta.map(d => (d.keyHeads, d.valueHeads, d.headDim, d.kernel)), Some((16, 32, 128, 4)))
      val n = c.ngrams.get
      assertEquals((n.layer, n.size, n.headsPerSize, n.width, n.kernel, n.endToken), (1, 3, 8, 128, 4, 248044))
      assertEquals((n.imageToken, n.videoToken), (248056, 248057))
      assertEquals((n.multipliers.toSeq, n.offsets.toSeq, n.moduli.toSeq), (multipliers.toSeq, offsets.toSeq, moduli.toSeq))
    }
  }
