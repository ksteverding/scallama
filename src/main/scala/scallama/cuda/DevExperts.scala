package scallama.cuda

import java.lang.foreign.MemorySegment
import java.util.concurrent.atomic.AtomicReference
import scala.annotation.tailrec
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
  import DevExperts.*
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
  // Every down matrix as the card takes it, once they have been written (`write`).
  private val written = AtomicReference(Option.empty[MemorySegment])
  /** Whether its down matrices are written anew on their way to the card. */
  private[cuda] def rewrites: Boolean = rewritten.isDefined && written.get().isEmpty
  val count: Int      = gate.shape(0)
  require(used > 0 && used <= count, s"a row uses $used of $count experts")
  val hidden: Int     = gate.shape(1) / halves
  val dim: Int        = gate.shape(2)
  val gateBytes: Long = held(gate)
  val upBytes: Long   = held(up)
  val downBytes: Long = held(down)
  /** Bytes of all its down matrices as the card takes them. */
  private[cuda] def writtenBytes: Long = count * downBytes

  /** Writes all its down matrices anew into `all`, where every expert is taken from then on. As
    * many threads as `threads` run share the work, and this returns when they are done. The matrices
    * are taken only if every expert was written: not where it was `stopped` or a thread failed.
    * Others may assemble experts meanwhile.
    */
  private[cuda] def write(all: MemorySegment, threads: (() => Unit) => Unit, stopped: => Boolean): Unit = rewritten.foreach { r =>
    val next, done = java.util.concurrent.atomic.AtomicInteger()
    threads { () =>
      val writing = r.writer()
      @tailrec def experts(): Unit =
        val e = next.getAndIncrement()
        if e < count && !stopped then
          writing(e, all, e * downBytes)
          done.incrementAndGet(): Unit
          experts()
      experts()
    }
    if done.get() == count then written.set(Some(all))
  }

  /** What one expert's part of `t` takes in the file, and with what the card has before it. */
  private def filed(t: TensorInfo): Long = t.tpe.byteSize(hidden.toLong * dim)
  private def held(t: TensorInfo): Long  = WeightUpload.head(t.tpe) + filed(t)

  private def alignOf(tpe: GgmlType): Long = tpe match
    case GgmlType.Q4_K | GgmlType.Q5_K => LoadBoundary
    case GgmlType.IQ4_XS               => 8L
    case GgmlType.F32 | GgmlType.NVFP4 => 4L
    case GgmlType.MXFP4                => 1L
    case _                             => 2L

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

  private lazy val mapped = CpuBackend.ExpertSet(gate, up, stored, bias.map(_.map(CpuBackend.Matrix.mapped)), fused, downScale)
  // The layer in pinned host memory as the file stores it, and the same as the processor reads it.
  private val pinned = AtomicReference(Option.empty[Pinned])

  /** The experts as the processor reads them: the down matrices as stored, with their factors. */
  private[cuda] def onHost: CpuBackend.ExpertSet = pinned.get().fold(mapped)(_.host)

  private[cuda] def storedBytes: Long = mapped.matrices.map(_.data.byteSize()).sum
  private[cuda] def storedDownBytes: Long = stored.data.byteSize()
  /** The tensors that the card takes as they are, each once. */
  private[cuda] def direct: Seq[TensorInfo] =
    mapped.matrices.filterNot(t => rewritten.isDefined && t.eq(stored)) ++ bias.toSeq.flatMap(b => Seq(b.gate, b.up, b.down))

  /** Reads the layer from now on from what `pin` makes of each of the tensors in `direct`: the same
    * bytes in pinned memory. Any thread may call it while others assemble experts or compute
    * with them.
    */
  private[cuda] def pin(pin: MemorySegment => MemorySegment): Unit =
    val g = gate.copy(data = pin(gate.data))
    val u = if fused then g else up.copy(data = pin(up.data))
    val d = if rewritten.isDefined then stored else stored.copy(data = pin(stored.data))
    pinned.set(Some(Pinned(g.data, u.data, d.data, bias.map(b => ExpertBias(b.router.data, pin(b.gate.data), pin(b.up.data), pin(b.down.data))),
      CpuBackend.ExpertSet(g, u, d, mapped.bias, fused, downScale))))

  private[cuda] def isPinned: Boolean = pinned.get().isDefined

  /** Where in the slot each piece of `expert` goes, if all of them lie in pinned memory as the
    * card takes them. A factor in front of a matrix (NVFP4) does not.
    */
  private[cuda] def pieces(expert: Int): Option[Seq[Piece]] =
    pinned.get().filter(_ => !rewrites && Seq(gate, up, down).forall(t => WeightUpload.head(t.tpe) == 0)).map { p =>
      def of(data: MemorySegment, from: Long, at: Long, bytes: Long) = Piece(at, data.asSlice(from, bytes))
      Seq(of(p.gate, gateFrom(expert), 0L, gateBytes), of(p.up, upFrom(expert), upAt, upBytes),
        of(downData, expert * downBytes, downAt, downBytes)) ++
        p.bias.toSeq.flatMap(b => Seq(of(b.gate, expert * hidden * 4L, gateBiasAt, hidden * 4L), of(b.up, expert * hidden * 4L, upBiasAt, hidden * 4L),
          of(b.down, expert * dim * 4L, downBiasAt, dim * 4L)))
    }

  /** CPU trials and their disk records use stored matrix bytes. Express the same
    * time per expert in device slot bytes, including padding, biases and rewrites.
    */
  private[cuda] def slotRate(storedRate: Double): Double =
    val storedBytes = onHost.matrices.map(_.data.byteSize() / count).sum
    storedRate * slotBytes / storedBytes

  /** Where in its tensor's memory expert `e`'s gate and up matrices begin. */
  private def gateFrom(e: Int): Long = e * halves * filed(gate)
  private def upFrom(e: Int): Long   = if fused then gateFrom(e) + filed(gate) else e * filed(up)

  // Where the matrices are read from now. Matches, since an upload allocates nothing.
  private def gateData: MemorySegment = pinned.get() match
    case Some(p) => p.gate
    case None    => gate.data
  private def upData: MemorySegment = pinned.get() match
    case Some(p) => p.up
    case None    => up.data
  private def downData: MemorySegment = written.get() match
    case Some(all) => all
    case None      => pinned.get() match
      case Some(p) => p.down
      case None    => down.data

  /** Assemble any contiguous piece of a slot, including one crossing a matrix boundary. */
  private[cuda] def copyTo(expert: Int, offset: Long, dst: MemorySegment): Unit =
    def overlaps(start: Long, bytes: Long) = (offset + dst.byteSize()).min(start + bytes) > offset.max(start)
    def part(data: MemorySegment, from: Long, start: Long, bytes: Long): Unit =
      if overlaps(start, bytes) then
        val first = offset.max(start)
        MemorySegment.copy(data, from + first - start, dst, first - offset, (offset + dst.byteSize()).min(start + bytes) - first)
    def matrix(t: TensorInfo, data: MemorySegment, from: Long, start: Long): Unit =
      val head = WeightUpload.head(t.tpe)
      if head > 0 && overlaps(start, head) then part(MemorySegment.ofArray(Array(t.factor(expert * (t.elems / count)))), 0L, start, head)
      part(data, from, start + head, filed(t))
    matrix(gate, gateData, gateFrom(expert), 0L)
    matrix(up, upData, upFrom(expert), upAt)
    rewritten match
      case Some(r) if rewrites =>
        val first = offset.max(downAt)
        val end = (offset + dst.byteSize()).min(downAt + downBytes)
        if end > first then r.copy(expert, first - downAt, dst, first - offset, end - first)
      case _ => matrix(down, downData, expert * filed(down), downAt)
    if bias.nonEmpty then
      val b = bias.get
      part(b.gate.data, expert * hidden * 4L, gateBiasAt, hidden * 4L)
      part(b.up.data, expert * hidden * 4L, upBiasAt, hidden * 4L)
      part(b.down.data, expert * dim * 4L, downBiasAt, dim * 4L)

  /** Brings the file's pages of `expert` into memory, so that copying it measures the link. */
  private[cuda] def load(expert: Int): Unit =
    for (t, from, bytes) <- Seq((gate, gateFrom(expert), filed(gate)), (up, upFrom(expert), filed(up))) if t.data.isMapped do
      t.data.asSlice(from, bytes).load()
    rewritten.fold(if down.data.isMapped then down.data.asSlice(expert * filed(down), filed(down)).load())(_.load(expert))

  private[cuda] def key(expert: Int): Long = id.toLong << 32 | expert

private[cuda] object DevExperts:
  /** The strictest load boundary any format has: a slot and the stage round up to it. */
  val LoadBoundary: Long = 16L

  private[cuda] def alignTo(bytes: Long, boundary: Long): Long = Math.ceilDiv(bytes, boundary) * boundary

  /** A part of an expert as it lies in host memory, and where it begins in the slot. */
  final case class Piece(at: Long, data: MemorySegment)

  private final case class Pinned(gate: MemorySegment, up: MemorySegment, down: MemorySegment, bias: Option[ExpertBias[MemorySegment]], host: CpuBackend.ExpertSet)
