package scallama.cuda

import java.lang.foreign.MemorySegment
import scallama.Sizes.aligned
import scallama.gguf.{Dequant, GgmlType, Recode, TensorInfo}
import scallama.loop
import scallama.model.DeviceNeeds

/** The down matrices of a layer's experts where the card's products cannot take them as the
  * file has them. That happens when they are in a format the products do not read, or when
  * each has a factor of what it puts out (Gemma 4 26B's are Q5_1, with such a factor). An
  * expert comes to its slot as stored. The card then writes its down matrix anew as Q8_0,
  * with the factor in it (`DownRewriter`). Where a decoder needs codebook tables, the
  * processor writes the matrix instead, as 0.2.0 did.
  *
  * Q8_0 has a scale per block of 32 and no offset, so Q5_1's `d·q + m` is rounded once
  * more: each value by at most 1/254 of the largest in its block, a fraction of Q5_1's own
  * step.
  */
private[cuda] final class RewrittenDown(source: TensorInfo, factors: Option[IArray[Float]]):
  import RewrittenDown.*
  private val count = source.shape(0)
  private val elems = Math.toIntExact(source.elems / count)
  require(factors.forall(_.length == count), s"${source.name}: one factor per expert")
  require(elems % GgmlType.Q8_0.blockElems == 0 && elems % source.tpe.blockElems == 0, s"${source.name}: a matrix of $elems weights is not whole blocks")

  /** The format's number in the kernel, or -1 where the processor writes it. */
  val stored: Int = Stored.indexOf(source.tpe)
  val onCard: Boolean = stored >= 0
  require(onCard || Hosted.contains(source.tpe), s"${source.name}: no CUDA kernel writes experts' down matrices of ${source.tpe} anew")

  /** What the card holds: the source's shape in Q8_0. It has no memory on the host. */
  val tensor: TensorInfo = TensorInfo(source.name, source.shape, GgmlType.Q8_0, MemorySegment.NULL)

  val blocks: Int = elems / GgmlType.Q8_0.blockElems
  /** Bytes of one matrix as the file stores it. */
  val storedBytes: Long = source.tpe.byteSize(elems.toLong)
  /** The factor of expert `e`, and the one that its NVFP4 matrix has in the file. */
  def factor(e: Int): Float = factors.fold(1f)(_(e))
  def own(e: Int): Float    = source.factor(e.toLong * elems)

  // A processor tile for the codebook formats, reused under the layer's lock.
  private val tile = elems.min(4096)
  private val tileBytes = GgmlType.Q8_0.byteSize(tile.toLong)
  private val hostValues = new Array[Float](tile)
  private val hostLevels = new Array[Byte](source.tpe.blockElems)
  private val hostOut = new Array[Byte](tileBytes.toInt)

  /** Writes `length` bytes of expert `e`'s Q8_0 matrix from `offset` into `dst` at `at`. */
  def write(e: Int, offset: Long, dst: MemorySegment, at: Long, length: Long): Unit = synchronized {
    val out = MemorySegment.ofArray(hostOut)
    val first = (offset / tileBytes).toInt
    val end = offset + length
    loop(Math.ceilDiv(end, tileBytes).toInt - first) { i =>
      val start = (first + i) * tile
      val n = tile.min(elems - start)
      Dequant.blocks(source, e.toLong * elems + start, n, hostValues, 0, hostLevels)
      Recode.eightBit(hostValues, n, factor(e), out)
      val from = (first + i) * tileBytes
      val lo = from.max(offset)
      MemorySegment.copy(out, lo - from, dst, at + (lo - offset), end.min(from + tileBytes) - lo)
    }
  }

private[cuda] object RewrittenDown:
  /** Whether the down matrices of `t` have to be written anew to be read on the card. */
  def needed(t: TensorInfo, factors: Option[IArray[Float]]): Boolean = DeviceNeeds.rewrittenDown(t.tpe, factors.isDefined)

  /** The formats that `expert_down.cu` reads, in its order. */
  val Stored: IndexedSeq[GgmlType] = IndexedSeq(GgmlType.Q8_0, GgmlType.Q5_1, GgmlType.Q5_0, GgmlType.Q4_1, GgmlType.Q4_0,
    GgmlType.IQ4_NL, GgmlType.MXFP4, GgmlType.NVFP4, GgmlType.BF16, GgmlType.F16, GgmlType.F32,
    GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ4_XS, GgmlType.Q1_0, GgmlType.Q2_0)

  /** The formats whose decoders need the codebook tables, written on the processor as 0.2.0 did. */
  val Hosted: IndexedSeq[GgmlType] = IndexedSeq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS,
    GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S)

/** Has the card write down matrices anew after they have just come to their slots as stored.
  * It runs behind their copy on the same stream. The matrix goes from the slot to memory of
  * the stream's own and from there back, because the rewritten matrix is larger. The
  * processor took 12 ms for one of Gemma 4 26B's; the card takes 0.04 ms.
  *
  * @param kernel compiled when the first such layer is registered, on the engine thread
  */
private[cuda] final class DownRewriter(driver: Driver, memory: DeviceMemory, kernel: => Driver#Kernel):
  import DownRewriter.*
  import WeightSlabs.Alignment
  private lazy val rewrite = kernel
  private val copies = memory.scratch(cached = true)
  private def each: Long = copies.capacity / Streams.values.length

  /** Takes the memory for the matrices of `down` on the engine thread, before anything is
    * planned. The streams' threads cannot ask the driver for memory.
    */
  def register(down: RewrittenDown): Unit =
    if down.onCard then
      val bytes = aligned(down.storedBytes, Alignment)
      if bytes > each then copies(bytes * Streams.values.length, retirePrevious = true): Unit
      rewrite: Unit

  /** Queued behind the copies already given to `stream`, which brought expert `e` of `set` to `slot`. */
  def arrived(of: Streams, stream: Driver#Beside)(set: DevExperts, e: Int, slot: DevPtr): Unit = set.rewritten.filter(_.onCard).foreach { down =>
    val (at, copy) = (slot + set.downAt, copies(0L) + of.ordinal * each) // no growth: what `register` took
    stream.copy(copy, at, down.storedBytes)
    stream.launch(rewrite, Kernels.blocks(down.blocks, Threads), Threads)(copy, at, down.factor(e), down.own(e), down.blocks, down.stored)
  }

private[cuda] object DownRewriter:
  /** The streams that bring experts, each used by one thread at a time. */
  enum Streams:
    case Uploads, Promotions

  private val Threads = 256
