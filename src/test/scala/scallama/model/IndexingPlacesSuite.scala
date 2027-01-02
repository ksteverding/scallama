package scallama.model

import scallama.{CardSuite, Fixtures}
import scallama.backend.{AxisPositions, Backend, CpuBackend, KvLayout, RopePairing, Rotation, Span}
import scallama.cuda.CudaBackend
import scala.util.Using

/** The places that rows with positions of their own have in the indexer (the rows after a picture of Qwen4). Rows at twice
  * their place in the sequence turn as rows at their place do with twice the frequencies, and so do the keys of their blocks:
  * both choose the same blocks and read the same.
  */
class IndexingPlacesSuite extends CardSuite:
  private val (heads, width, rows) = (2, 16, 96)
  private val shape                = IndexerShape(heads, width, budget = 16, block = 4)
  private val axes                 = new Array[Int](width / 2)
  private val frequencies          = Array.tabulate(width / 2)(i => Math.pow(100.0, -2.0 * i / width))

  /** The blocks that each row after `cut` chooses, and what it reads of them. */
  private def read(b: Backend, seed: Long, cut: Int, rotation: Span => Rotation, firsts: Span => Option[Array[Int]]): (Seq[Float], Array[Float]) =
    val ix = Indexing[b.type](b, shape, rows, Some(axes))
    def filled(buf: b.Buf, of: Int, by: Long): b.Buf =
      b.write(buf, Fixtures.randomVector(rows * of, seed + by), rows * of)
      buf
    filled(ix.keys, width, 1L): Unit
    filled(ix.queries, heads * width, 2L): Unit
    val one    = b.weight(Fixtures.f32Tensor("gain", 1, width, Array.fill(width)(1f)))
    val gains  = Indexing.Gains(None, None, one, one)
    val cache  = b.kvCache(KvLayout.dense(rows, Seq(width)))
    val memory = b.memory(1, shape.memory(rows, raw = true))
    val out    = b.alloc(rows * heads * width)
    val (k, v) = (filled(b.alloc(rows * width), width, 3L), filled(b.alloc(rows * width), width, 4L))
    val q      = filled(b.alloc(rows * heads * width), heads * width, 5L)
    // The first rows only leave their keys, as a pass that reads every block does.
    val (before, after) = (Span(0, cut, 0), Span(cut, rows - cut, cut))
    b.storeKeysValues(cache, 0, before, k, v, 1, width, None, None, 1e-6f, rotation(before))
    ix.keep(0, rotation(before), one, memory, before, 1e-6f, firsts(before))
    ix.attend(0, 0, rotation(after), gains)(cache, memory, after)(heads, 1, width, None, 1e-6f, 0.25f)(q, k, v, out, firsts(after))
    val blocks = new Array[Float](rows * ix.choice.most)
    val answer = new Array[Float](rows * heads * width)
    b.read(ix.chosen, 0, blocks)
    b.read(out, 0, answer)
    (blocks.drop(cut * ix.choice.most).toSeq, answer.drop(cut * heads * width))

  private def check(b: Backend): Unit =
    for (seed, cut) <- Seq(11L -> 24, 12L -> 37, 13L -> 50) do
      def twice(span: Span) = Rotation(frequencies, RopePairing.SplitHalf, Some(AxisPositions(Array.tabulate(3 * span.n)(i => 2 * (span.pos0 + i / 3)), axes)))
      def firsts(span: Span) = Some((span.pos0 / shape.block until (span.pos0 + span.n) / shape.block).toArray.flatMap(at => Array.fill(3)(2 * at * shape.block)))
      val (blocks, answer)     = read(b, seed, cut, twice, firsts)
      val (expected, same)     = read(b, seed, cut, _ => Rotation(frequencies.map(_ * 2), RopePairing.SplitHalf), _ => None)
      val (elsewhere, _)       = read(b, seed, cut, _ => Rotation(frequencies, RopePairing.SplitHalf), _ => None)
      assertEquals(blocks, expected, clues(seed, cut))
      assertNotEquals(blocks, elsewhere, clues("the places change no choice: the check sees nothing", seed, cut))
      assert(Fixtures.relativeError(answer, same) < 1e-4, clues(seed, cut))

  test("rows and blocks with positions of their own turn by those, on the processor")(check(CpuBackend()))

  test("rows and blocks with positions of their own turn by those, on a card") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend())(check)
  }
