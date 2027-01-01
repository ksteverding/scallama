package scallama.simulation

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, SoftCard}
import scallama.properties.Draw
import scallama.Fixtures.{f32Tensor, randomVector, relativeError}
import scallama.backend.*
import scallama.cuda.CudaBackend

/** Attention that reads chosen blocks of a sequence, as Qwen4 has it, in shapes drawn at random: which blocks a row
  * chooses and what it reads from them, on the card and on the processor. Some queries, keys and values are near the
  * ends of what a float can hold, where a sum of finite numbers passes through infinity.
  */
class DrawnBlocksSuite extends CardSuite, DrawnCases:
  // The first case with a shape compiles its kernels.
  override val cardLimit = 10.minutes

  /** Which numbers are large.
    * @param asked   the power of two of some of the queries, of the indexer's and of the layer's, and of the indexer's keys
    * @param kept    the same for the values that the cache keeps
    * @param keys    the same for its keys: with loud queries, scores beyond any float
    * @param columns whether whole columns are loud, whose sums over rows then pass through infinity, or single values
    */
  private final case class Loud(asked: Option[Int], kept: Option[Int], keys: Option[Int], columns: Boolean)

  /** @param rows of the last pass; the rows before it are read in one pass too
    * @param tries each of these with the same kernels, whose compilation is what takes time
    */
  private final case class Blocks(choice: BlockChoice, kvHeads: Int, headDim: Int, before: Int, rows: Int, tries: Seq[Loud], exact: Boolean, seed: Long):
    import choice.{block, dim, heads, most}
    private val positions = before + rows
    private val width     = kvHeads * headDim

    /** Rows of `wide` values of which some are larger by `power`. */
    private def some(b: Backend, count: Int, wide: Int, id: Int, power: Option[Int], columns: Boolean, unsigned: Boolean = false): b.Buf =
      val values = randomVector(count, seed + id)
      for by <- power; i <- 0 until count if (if columns then i % wide % 29 == 3 else i % 97 == 5) do values(i) = Math.scalb(Math.signum(values(i)) * (1 + values(i).abs % 1), by)
      if unsigned then values.mapInPlace(_.abs): Unit
      val buf = b.alloc(count); b.write(buf, values, count); buf

    /** The blocks each row of the last pass has chosen, in ascending order. Whole columns are loud here: beside single loud
      * values the scores of most blocks are nothing, and which of those is chosen hangs on their last bit.
      */
    def chosen(b: Backend, loud: Loud): Array[Float] =
      import loud.*
      val memory = b.memory(1, MemorySize(Math.multiplyExact(positions, dim), positions / block * dim))
      val gain   = b.weight(f32Tensor("gain", 1, dim, randomVector(dim, seed + 1, 0.1f).map(_ + 1f)))
      val turn   = BlockRotation(Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim)), Array.tabulate(dim / 2)(i => math.pow(10000, -2.0 * i / dim)), RopePairing.SplitHalf)
      val out    = b.alloc(positions * most)
      for (from, n) <- Seq((0, before), (before, rows)) if n > 0 do
        val span = Span(0, n, from)
        b.chooseBlocks(some(b, n * dim, dim, 2 + from, asked, columns = true), some(b, n * heads * dim, dim, 3 + from, asked, columns = true), b.Continued(memory, span), 0, choice, gain, gain, 1e-6f, turn, out)
      val got = new Array[Float](rows * most)
      b.read(out, 0, got)
      b.releaseMemory(memory)
      got

    /** What the last pass reads from the blocks in `list`, or from the magnitudes of their values. */
    def read(b: Backend, list: Array[Float], loud: Loud, unsigned: Boolean = false): Array[Float] =
      import loud.*
      val cache = b.kvCache(KvLayout.dense(positions, Seq(width)))
      b.kvStore(cache, 0, Span(0, positions, 0), some(b, positions * width, headDim, 4, keys, columns), some(b, positions * width, headDim, 5, kept, columns, unsigned))
      val picked = b.alloc(list.length); b.write(picked, list, list.length)
      val out    = b.alloc(rows * heads * headDim)
      b.attendChosen(some(b, rows * heads * headDim, headDim, 6, asked, columns), cache, 0, Span(0, rows, before), heads, kvHeads, headDim, (1 / math.sqrt(headDim)).toFloat, picked, choice, out)
      val got = new Array[Float](rows * heads * headDim)
      b.read(out, 0, got)
      b.releaseKv(cache)
      got

    def wrong(card: Backend, processor: Backend): Option[String] =
      tries.iterator.flatMap(loud => wrong(card, processor, loud).map(why => s"$loud: $why")).nextOption()

    private def wrong(card: Backend, processor: Backend, loud: Loud): Option[String] =
      val list = chosen(processor, loud)
      val here = chosen(card, loud)
      val other = list.indices.find(i => list(i) != here(i)).map(i => s"row ${i / most} chooses block ${here(i)} and not ${list(i)}")
      other.orElse {
        val (got, expected) = (read(card, list, loud), read(processor, list, loud))
        if exact then
          // Value by value, or a large one would hide what is wrong with the small ones beside it. A sum in
          // which large values cancel is as exact as what went into it.
          val sizes = read(processor, list, loud, unsigned = true)
          got.indices.find(i => !((got(i).toDouble - expected(i)).abs <= 1e-3 * sizes(i) + 1e-6))
            .map(i => s"value $i is ${got(i)} and not ${expected(i)}, of values that come to ${sizes(i)}")
        else
          val perRow = heads * headDim
          (got.grouped(perRow) zip expected.grouped(perRow)).map(relativeError(_, _)).zipWithIndex.collectFirst { case (off, row) if !(off <= 5e-3) => s"row $row is $off off" }
      }

  /** @param alike whether card and processor keep the same keys: under loud queries one key takes all, and which one hangs on its last bit */
  private def blocks(exact: Boolean, alike: Boolean)(number: Int, draw: Draw): Blocks =
    // Small shapes in exact mode, whose tries are many: what goes wrong there hangs on the numbers.
    val (widest, longest) = if exact then (1024, 130) else (4096, 900)
    val headDims = Seq(64, 128, 256, 512).filter(_ <= widest / 4)
    val headDim  = headDims(number % headDims.size)
    val kvHeads = draw.between(1, 4)
    val group   = draw.pick((1 to 8).filter(_ * kvHeads * headDim <= widest))
    val choice  = BlockChoice(kvHeads * group, draw.pick(Seq(32, 64, 128)), draw.pick(Seq(1, 7, 32, 64, 200, 512)), draw.pick(Seq(1, 2, 4, 8, 16)))
    // Queries of 2^7 give scores so far apart that a weight is less than any float; the largest, sums beyond one. The
    // tensor cores round the keys of a packed cache to float16, which such weights show. Both caches end at 65,504 (docs/tuning.md).
    val asked = if exact then Seq(None, Some(5), Some(7), Some(60), Some(126), Some(126)) else Seq(None, Some(60), Some(126))
    val tries = Loud(None, None, None, columns = false) +: Seq.fill(if !alike then 0 else if exact then 15 else 5)(
      Loud(draw.pick(asked), Option.when(draw.chance(60))(if exact then 126 else 14), Option.when(exact && draw.chance(30))(126), columns = draw.chance(50)))
    Blocks(choice, kvHeads, headDim, draw.nearSeam(0, longest, Seq(4, 64, 128, 512).filter(_ < longest)), draw.pick(Seq(1, 1, 2, 5, 17, 40, 70)), tries, exact, number * 1000L)

  for
    (name, exact, format) <- Seq(("as the engine keeps them", false, KvCacheType.Native), ("exact", true, KvCacheType.Native), ("of a packed cache", false, KvCacheType.Q8))
    // Each kind of card for what the engine takes by itself.
    kind <- if exact || format == KvCacheType.Q8 then SoftCard.kinds.take(1) else SoftCard.kinds
  do
    test(s"chosen blocks $name are the processor's${kind.fold("")(k => s", card $k")}") {
      SoftCard.as(kind) {
        Using.resources(CudaBackend(exact = exact, kvCacheType = format), CpuBackend(kvCacheType = format))((card, processor) => check(24)(blocks(exact, alike = exact || format == KvCacheType.Q8))(_.wrong(card, processor)))
      }
    }
