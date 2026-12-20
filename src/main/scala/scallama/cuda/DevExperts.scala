package scallama.cuda

import java.lang.foreign.MemorySegment
import scallama.backend.{CpuBackend, ExpertBias}
import scallama.gguf.{GgmlType, TensorInfo}

/** The experts of one layer, in the mapped file. On the device an expert is its gate, up and
  * down matrices one after the other.
  *
  * @param stored    the down matrices as the file has them; where the card cannot take them so
  *                  (`RewrittenDown`), `down` is what it takes instead
  * @param fused     `gate` and `up` are one tensor in which every expert has its gate rows and
  *                  then its up rows (Gemma 4)
  * @param downScale per expert, a factor of what its down matrix puts out
  */
final class DevExperts private[cuda] (val id: Int, val gate: TensorInfo, val up: TensorInfo, stored: TensorInfo, val used: Int,
    val bias: Option[ExpertBias[TensorInfo]] = None, val routerBias: DevPtr = DevPtr.Null, val fused: Boolean = false,
    downScale: Option[IArray[Float]] = None, assembly: Option[scallama.cpu.ExpertTeam] = None):
  private val halves = if fused then 2 else 1
  require(!fused || gate.shape.length == 3 && gate.shape(1) % 2 == 0, s"$gate: a fused gate and up tensor has as many up rows as gate rows")
  // The MXFP4 products and trials take an expert's matrix as its rows of `gate`, both halves.
  require(!fused || gate.tpe != GgmlType.MXFP4, s"$gate: fused gate and up matrices in MXFP4 are not read on the card yet")
  require(
    gate.shape.length == 3 && up.shape.sameElements(gate.shape) && (!fused || (gate.eq(up) && bias.isEmpty)) &&
      stored.shape.sameElements(Seq(gate.shape(0), gate.shape(2), gate.shape(1) / halves)),
    s"unexpected expert tensor shapes: $gate, $up, $stored",
  )
  private val rewritten = Option.when(RewrittenDown.needed(stored, downScale))(RewrittenDown(stored, downScale, assembly))
  val down: TensorInfo = rewritten.fold(stored)(_.tensor)
  val count: Int      = gate.shape(0)
  require(used > 0 && used <= count, s"a row uses $used of $count experts")
  val hidden: Int     = gate.shape(1) / halves
  val dim: Int        = gate.shape(2)
  val gateBytes: Long = gate.tpe.byteSize(hidden.toLong * dim)
  val upBytes: Long   = up.tpe.byteSize(hidden.toLong * dim)
  val downBytes: Long = down.tpe.byteSize(hidden.toLong * dim)

  private def alignOf(tpe: GgmlType): Long = tpe match
    case GgmlType.Q4_K | GgmlType.Q5_K => 16L
    case GgmlType.F32                  => 4L
    case GgmlType.MXFP4                => 1L
    case _                             => 2L

  private def alignTo(bytes: Long, boundary: Long): Long = Math.ceilDiv(bytes, boundary) * boundary

  /** Bytes of one expert, and where its second and third matrix start within it. Each matrix
    * and slot starts on its format's load boundary so vector/half loads stay aligned after any
    * earlier odd- or non-16-byte-sized matrix.
    */
  val upAt: Long      = alignTo(gateBytes, alignOf(up.tpe))
  val downAt: Long    = alignTo(upAt + upBytes, alignOf(down.tpe))

  private val matrixBytes = downAt + downBytes
  val gateBiasAt: Long = alignTo(matrixBytes, 4L)
  val upBiasAt: Long = gateBiasAt + 4L * hidden
  val downBiasAt: Long = upBiasAt + 4L * hidden
  private val slotAlign: Long = Seq(alignOf(gate.tpe), alignOf(up.tpe), alignOf(down.tpe), if bias.isDefined then 4L else 1L).max
  val slotBytes: Long = alignTo(bias.fold(matrixBytes)(_ => downBiasAt + 4L * dim), slotAlign)
  bias.foreach { b =>
    require(Seq(b.router, b.gate, b.up, b.down).forall(_.tpe == GgmlType.F32), "expert biases must be F32")
    require(b.router.elems == count && b.gate.elems == count.toLong * hidden &&
      b.up.elems == b.gate.elems && b.down.elems == count.toLong * dim, "expert bias shape differs from its matrix")
  }

  /** The experts as the processor reads them: the down matrices as stored, with their factors. */
  private[cuda] lazy val onHost = CpuBackend.ExpertSet(gate, up, stored, bias.map(_.map(CpuBackend.Matrix.mapped)), fused, downScale)

  /** CPU trials and their disk records use stored matrix bytes. Express the same
    * time per expert in device slot bytes, including padding, biases and rewrites.
    */
  private[cuda] def slotRate(storedRate: Double): Double =
    val storedBytes = onHost.matrices.map(_.data.byteSize() / count).sum
    storedRate * slotBytes / storedBytes

  /** Where in its tensor's memory expert `e`'s gate and up matrices begin. */
  private def gateFrom(e: Int): Long = e * (gateBytes + (halves - 1) * upBytes)
  private def upFrom(e: Int): Long   = if fused then gateFrom(e) + gateBytes else e * upBytes

  /** Assemble any contiguous piece of a slot, including one crossing a matrix boundary. */
  private[cuda] def copyTo(expert: Int, offset: Long, dst: MemorySegment): Unit =
    def overlaps(start: Long, bytes: Long) = (offset + dst.byteSize()).min(start + bytes) > offset.max(start)
    def part(data: MemorySegment, from: Long, start: Long, bytes: Long): Unit =
      if overlaps(start, bytes) then
        val first = offset.max(start)
        MemorySegment.copy(data, from + first - start, dst, first - offset, (offset + dst.byteSize()).min(start + bytes) - first)
    part(gate.data, gateFrom(expert), 0L, gateBytes)
    part(up.data, upFrom(expert), upAt, upBytes)
    rewritten match
      case Some(r) =>
        val first = offset.max(downAt)
        val end = (offset + dst.byteSize()).min(downAt + downBytes)
        if end > first then r.copy(expert, first - downAt, dst, first - offset, end - first)
      case None    => part(down.data, expert * downBytes, downAt, downBytes)
    if bias.nonEmpty then
      val b = bias.get
      part(b.gate.data, expert * hidden * 4L, gateBiasAt, hidden * 4L)
      part(b.up.data, expert * hidden * 4L, upBiasAt, hidden * 4L)
      part(b.down.data, expert * dim * 4L, downBiasAt, dim * 4L)

  /** Brings the file's pages of `expert` into memory, so that copying it measures the link. */
  private[cuda] def load(expert: Int): Unit =
    for (t, from, bytes) <- Seq((gate, gateFrom(expert), gateBytes), (up, upFrom(expert), upBytes)) if t.data.isMapped do
      t.data.asSlice(from, bytes).load()
    rewritten.fold(if down.data.isMapped then down.data.asSlice(expert * downBytes, downBytes).load())(_.load(expert))

  private[cuda] def key(expert: Int): Long = id.toLong << 32 | expert
