package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.atomic.AtomicReference
import scallama.Sizes.aligned
import scallama.backend.{CpuBackend, ExpertBias}
import scallama.gguf.{GgmlType, Recode, TensorInfo}

/** The experts of one layer, in the mapped file. On the device an expert consists of its
  * optional gate, then its up and down matrices.
  *
  * @param stored    the down matrices as the file has them. Where the card cannot take them
  *                  as they are (`DownRewrite`), `down` is the matrix that it takes instead.
  * @param fused     `gate` and `up` are one tensor. In it every expert has its gate rows and
  *                  then its up rows (Gemma 4).
  * @param downScale per expert, a factor applied to the output of its down matrix
  * @param choice    per expert, the value added to its sigmoid gate value when a row chooses
  *                  (Inkling 2)
  * @param ungated   only up and down are stored; `gate` refers to `up`
  * @param uncapped  the square of its positive up product has no bound, so it is not multiplied
  *                  in float16
  */
final class DevExperts private[cuda] (val id: Int, storedGate: TensorInfo, storedUp: TensorInfo, stored: TensorInfo, val used: Int,
    val bias: Option[ExpertBias[TensorInfo]] = None, val routerBias: DevPtr = DevPtr.Null, val fused: Boolean = false,
    downScale: Option[IArray[Float]] = None, val choice: Option[DevExperts.Choice] = None, val ungated: Boolean = false,
    val uncapped: Boolean = false):
  import DevExperts.*
  require(!ungated || (!fused && storedGate.eq(storedUp) && bias.isEmpty && downScale.isEmpty))
  // Lightning's Q5_0 stacks stay mapped. Only the requested part of a slot expands,
  // with the file's own scale and integer levels. Both products then use Q8_0.
  private[cuda] def expands: Boolean = ungated && uncapped && storedUp.tpe == GgmlType.Q5_0
  private def expanded(t: TensorInfo): TensorInfo =
    if expands && t.tpe == GgmlType.Q5_0 then TensorInfo(t.name, t.shape, GgmlType.Q8_0, MemorySegment.NULL)
    else t
  val up: TensorInfo = expanded(storedUp)
  val gate: TensorInfo = if ungated then up else storedGate
  private val halves = if fused then 2 else 1
  require(!fused || gate.shape.length == 3 && gate.shape(1) % 2 == 0, s"$gate: a fused gate and up tensor has as many up rows as gate rows")
  // The MXFP4 products and trials treat an expert's matrix as the rows of its `gate`, both halves.
  require(!fused || gate.tpe != GgmlType.MXFP4, s"$gate: fused gate and up matrices in MXFP4 are not read on the card yet")
  require(
    gate.shape.length == 3 && up.shape.sameElements(gate.shape) && (!fused || (gate.eq(up) && bias.isEmpty)) &&
      stored.shape.sameElements(Seq(gate.shape(0), gate.shape(2), gate.shape(1) / halves)),
    s"unexpected expert tensor shapes: $gate, $up, $stored",
  )
  /** How the card rewrites its down matrices, once they are in their expert slots as stored. */
  private[cuda] val rewritten: Option[DownRewrite] = Option.when(!expands && DownRewrite.needed(stored, downScale))(DownRewrite(stored, downScale))
  val down: TensorInfo = rewritten.fold(expanded(stored))(_.tensor)
  val count: Int      = gate.shape(0)
  require(used > 0 && used <= count, s"a row uses $used of $count experts")
  val hidden: Int     = gate.shape(1) / halves
  val dim: Int        = gate.shape(2)
  val gateBytes: Long = if ungated then 0L else held(gate)
  val upBytes: Long   = held(up)
  val downBytes: Long = held(down)
  // What is sent to the expert slot for the down matrix. A rewrite on the card sends the
  // stored matrix; a rewrite on the processor sends the Q8_0 matrix itself.
  private val downSent: Long = rewritten.fold(downBytes)(r => if r.onCard then r.storedBytes else downBytes)

  /** Bytes of one expert's part of `t` in the file, and the same bytes with what the card has in front of it. */
  private def filed(t: TensorInfo): Long = t.tpe.byteSize(hidden.toLong * dim)
  private def held(t: TensorInfo): Long  = WeightUpload.head(t.tpe) + filed(t)

  private def alignOf(tpe: GgmlType): Long = tpe match
    case GgmlType.Q4_K | GgmlType.Q5_K => LoadBoundary
    case GgmlType.IQ4_XS               => 8L
    case GgmlType.F32 | GgmlType.NVFP4 => 4L
    case GgmlType.MXFP4                => 1L
    case _                             => 2L

  /** Bytes of one expert, and where its up and down matrices start within it. Each matrix and
    * each expert slot starts on its format's load boundary, so that vector and half loads stay
    * aligned after any earlier matrix of an odd size or a size that is not a multiple of 16 bytes.
    */
  val upAt: Long      = aligned(gateBytes, alignOf(up.tpe))
  val downAt: Long    = aligned(upAt + upBytes, alignOf(down.tpe))

  private def matrixBytes = downAt + downBytes.max(downSent)
  val gateBiasAt: Long = aligned(matrixBytes, 4L)
  val upBiasAt: Long = gateBiasAt + 4L * hidden
  val downBiasAt: Long = upBiasAt + 4L * hidden
  /** Whole load boundaries: a product may read to the end of the word that the last matrix ends in. */
  val slotBytes: Long = aligned(bias.fold(matrixBytes)(_ => downBiasAt + 4L * dim), LoadBoundary)
  /** How many bytes of an expert slot come from the host, from its start on. Biases lie behind the matrices. */
  private[cuda] val sentBytes: Long = rewritten.fold(slotBytes)(r => if r.onCard && bias.isEmpty then downAt + downSent else slotBytes)
  bias.foreach { b =>
    require(Seq(b.router, b.gate, b.up, b.down).forall(_.tpe == GgmlType.F32), "expert biases must be F32")
    require(b.router.elems == count && b.gate.elems == count.toLong * hidden &&
      b.up.elems == b.gate.elems && b.down.elems == count.toLong * dim, "expert bias shape differs from its matrix")
  }

  private lazy val mapped = CpuBackend.ExpertSet(storedGate, storedUp, stored, bias.map(_.map(CpuBackend.Matrix.mapped)), fused, downScale, choice.map(_.host), ungated, uncapped)
  // The layer in pinned host memory as the file stores it, and the same layer as the processor reads it.
  private val pinned = AtomicReference(Option.empty[Pinned])

  /** The experts as the processor reads them: the down matrices as stored, with their scale factors. */
  private[cuda] def onHost: CpuBackend.ExpertSet = pinned.get().fold(mapped)(_.host)

  private[cuda] def storedBytes: Long = mapped.matrices.map(_.data.byteSize()).sum
  /** The tensors that experts are made of, each once. */
  private[cuda] def direct: Seq[TensorInfo] =
    mapped.matrices ++ bias.toSeq.flatMap(b => Seq(b.gate, b.up, b.down))

  /** Reads the layer from now on from what `pin` makes of each tensor in `direct`: the same
    * bytes in pinned memory. Any thread may call it while other threads assemble experts or
    * compute with them.
    */
  private[cuda] def pin(pin: MemorySegment => MemorySegment): Unit =
    val g = storedGate.copy(data = pin(storedGate.data))
    val u = if fused || ungated then g else storedUp.copy(data = pin(storedUp.data))
    val d = stored.copy(data = pin(stored.data))
    pinned.set(Some(Pinned(g.data, u.data, d.data, bias.map(b => ExpertBias(b.router.data, pin(b.gate.data), pin(b.up.data), pin(b.down.data))),
      CpuBackend.ExpertSet(g, u, d, mapped.bias, fused, downScale, mapped.choice, ungated, uncapped))))

  private[cuda] def isPinned: Boolean = pinned.get().isDefined

  /** Where each piece of `expert` goes in its expert slot, if all of them lie in pinned memory
    * as they come to the card. A factor in front of a matrix (NVFP4) does not lie in pinned
    * memory.
    */
  private[cuda] def pieces(expert: Int): Option[Seq[Piece]] =
    pinned.get().filter(_ => !expands && rewritten.forall(_.onCard) && Seq(gate, up, down).forall(t => WeightUpload.head(t.tpe) == 0)).map { p =>
      def of(data: MemorySegment, from: Long, at: Long, bytes: Long) = Piece(at, data.asSlice(from, bytes))
      Option.unless(ungated)(of(p.gate, gateFrom(expert), 0L, gateBytes)).toSeq ++ Seq(of(p.up, upFrom(expert), upAt, upBytes),
        of(p.down, expert * downSent, downAt, downSent)) ++
        p.bias.toSeq.flatMap(b => Seq(of(b.gate, expert * hidden * 4L, gateBiasAt, hidden * 4L), of(b.up, expert * hidden * 4L, upBiasAt, hidden * 4L),
          of(b.down, expert * dim * 4L, downBiasAt, dim * 4L)))
    }

  /** CPU trials and their disk records use bytes of the stored matrices. This expresses the
    * same time per expert in bytes of a device expert slot, including padding, biases and
    * rewrites.
    */
  private[cuda] def slotRate(storedRate: Double): Double =
    val storedBytes = onHost.matrices.map(_.data.byteSize() / count).sum
    storedRate * slotBytes / storedBytes

  /** Where expert `e`'s gate and up matrices begin in its tensor's memory. */
  private def gateFrom(e: Int): Long = e * halves * filed(gate)
  private def upFrom(e: Int): Long   = if fused then gateFrom(e) + filed(gate) else e * filed(storedUp)

  // Where the matrices are read from now. The three agree, because an upload allocates nothing.
  private def gateData: MemorySegment = pinned.get() match
    case Some(p) => p.gate
    case None    => gate.data
  private def upData: MemorySegment = pinned.get() match
    case Some(p) => p.up
    case None    => storedUp.data
  private def downData: MemorySegment = pinned.get() match
    case Some(p) => p.down
    case None    => stored.data

  /** Assembles any contiguous piece of an expert slot, including one that crosses a matrix
    * boundary, with the down matrix as stored (`rewritten`).
    */
  private[cuda] def copyTo(expert: Int, offset: Long, dst: MemorySegment): Unit =
    def overlaps(start: Long, bytes: Long) = (offset + dst.byteSize()).min(start + bytes) > offset.max(start)
    def part(data: MemorySegment, from: Long, start: Long, bytes: Long): Unit =
      if overlaps(start, bytes) then
        val first = offset.max(start)
        MemorySegment.copy(data, from + first - start, dst, first - offset, (offset + dst.byteSize()).min(start + bytes) - first)
    def matrix(t: TensorInfo, data: MemorySegment, from: Long, start: Long): Unit =
      if expands && t.tpe == GgmlType.Q5_0 then
        val first = offset.max(start)
        val end = (offset + dst.byteSize()).min(start + upBytes)
        if end > first then Recode.q5ToQ8(data, from, first - start, dst.asSlice(first - offset, end - first))
      else
        val head = WeightUpload.head(t.tpe)
        if head > 0 && overlaps(start, head) then part(MemorySegment.ofArray(Array(t.factor(expert * (t.elems / count)))), 0L, start, head)
        part(data, from, start + head, filed(t))
    if !ungated then matrix(gate, gateData, gateFrom(expert), 0L)
    matrix(storedUp, upData, upFrom(expert), upAt)
    rewritten match
      case Some(r) if r.onCard => part(downData, expert * downSent, downAt, downSent)
      case Some(r) =>
        val first = offset.max(downAt)
        val end = (offset + dst.byteSize()).min(downAt + downBytes)
        if end > first then r.write(expert, first - downAt, dst, first - offset, end - first)
      case None => matrix(stored, downData, expert * filed(stored), downAt)
    if bias.nonEmpty then
      val b = bias.get
      part(b.gate.data, expert * hidden * 4L, gateBiasAt, hidden * 4L)
      part(b.up.data, expert * hidden * 4L, upBiasAt, hidden * 4L)
      part(b.down.data, expert * dim * 4L, downBiasAt, dim * 4L)

  /** Brings the file's pages of `expert` into memory, so that copying it measures the link. */
  private[cuda] def load(expert: Int): Unit =
    for t <- mapped.matrices if t.data.isMapped do
      val bytes = t.data.byteSize() / count
      t.data.asSlice(expert * bytes, bytes).load()

  private[cuda] def key(expert: Int): Long = id.toLong << 32 | expert

private[cuda] object DevExperts:
  /** The strictest load boundary any format has: an expert slot and the stage round up to it. */
  val LoadBoundary: Long = 16L

  /** A part of an expert as it lies in host memory, and where it begins in the expert slot. */
  final case class Piece(at: Long, data: MemorySegment)

  /** What is added to the sigmoid gate value of each expert where a row chooses, on the host and on the card. */
  final case class Choice(host: IArray[Float], card: DevPtr)
  object Choice:
    def of(t: TensorInfo, card: CudaBackend.DevWeight): Choice = Choice(IArray.unsafeFromArray(scallama.gguf.Dequant.all(t)), card.ptr)

  private final case class Pinned(gate: MemorySegment, up: MemorySegment, down: MemorySegment, bias: Option[ExpertBias[MemorySegment]], host: CpuBackend.ExpertSet)
