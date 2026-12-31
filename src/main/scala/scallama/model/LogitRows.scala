package scallama.model

import scallama.backend.Backend
import scala.collection.mutable

/** How many trailing rows each sequence asks for, and the offset of each sequence's rows in
  * the shared output.
  *
  * @param known the rows that a check of one sequence begins with. They belong to the
  *              sequence whatever the check says.
  */
private[scallama] final class LogitRows(val asked: Seq[Int], val known: Int = 0):
  val offsets = asked.scanLeft(0)(_ + _)
  val checking = asked.exists(_ > 1)

  def validate(parts: Seq[(Transformer#Session, Array[Input])]): Unit =
    require(asked.length == parts.length && offsets.last <= Transformer.MaxLogitRows &&
      parts.lazyZip(asked).forall((part, n) => n >= 1 && n <= part(1).length),
      s"a pass returns the logits of 1 to ${Transformer.MaxLogitRows} rows")

  def bySequence[A](rows: IndexedSeq[A]): IndexedSeq[IndexedSeq[A]] =
    if checking then asked.indices.map(i => rows.slice(offsets(i), offsets(i + 1)))
    else rows.map(IndexedSeq(_))

  /** The scheduler reserved each sequence's required inputs before optional drafts were appended. */
  def reserved(lane: Int, scheduled: Boolean): Boolean = scheduled && (asked.isEmpty || asked(lane) == 1)

private[scallama] object LogitRows:
  private val singles = Vector.tabulate(Transformer.MaxLogitRows + 1)(width => new LogitRows(Vector.fill(width)(1)))
  def last(lanes: Int): LogitRows = singles(lanes)

private[model] final class PassOutput[B <: Backend & Singleton](val stack: Layers[B], config: ModelConfig, maxPass: Int, timing: Option[DenseTiming]):
  val backend: stack.backend.type = stack.backend
  import backend.Buf
  import config.*
  import Transformer.MaxLogitRows

  val last: Buf = backend.alloc(stack.sized(MaxLogitRows, dim, "the final states"))
  val logits: Buf = backend.alloc(stack.sized(MaxLogitRows, vocabSize, "the logits"))
  private lazy val verified: Buf = backend.alloc(stack.sized(MaxLogitRows, dim, "the final states"))
  if backend.splitting && maxPass < MaxLogitRows then { val _ = verified }

  // Each published row belongs to a session until the next pass reuses the scratch.
  private val owners = mutable.ArrayBuffer.empty[AnyRef]
  def invalidate(): Unit = owners.clear()
  def publish(owner: AnyRef, count: Int): Unit = scallama.loop(count)(_ => owners += owner: Unit)

  def stateOf(index: Int): Array[Float] =
    require(index >= 0 && index < owners.size, s"hidden row $index is unavailable")
    backend.readArray(last, index * dim, dim)

  def lastOf(owner: AnyRef): Array[Float] = stateOf(owners.lastIndexOf(owner))

  def saveChunk(first: Int, count: Int): Unit = backend.copy(last, 0, verified, first * dim, count * dim)
  def finishChunks(count: Int): Unit = backend.copy(verified, 0, last, 0, count * dim)

  def projectLanes(x: Buf, ends: Seq[Int], asked: Seq[Int], fixed: Boolean): Unit =
    if asked.nonEmpty then project(x, ends.lazyZip(asked).flatMap((end, n) => end - n + 1 to end))
    else if !fixed then project(x, ends)
    else
      // Every sequence gets a vocabulary product of its own, of one row.
      for i <- ends.indices.reverse do
        project(x, Seq(ends(i)))
        if i > 0 then
          backend.copy(logits, 0, logits, i * vocabSize, vocabSize)
          backend.copy(last, 0, last, i * dim, dim)

  /** Final normalization and output projection of the given rows of the residual stream. */
  def project(x: Buf, rows: Seq[Int]): Unit =
    // In a step the last rows of all sequences lie side by side.
    if rows.last - rows.head == rows.length - 1 then backend.copy(x, rows.head * dim, last, 0, rows.length * dim)
    else for (row, i) <- rows.zipWithIndex do backend.copy(x, row * dim, last, i * dim, dim)
    // Once the rows are copied out, a wide vocabulary product can use the residual buffer as scratch.
    projectLast(rows.length, x)

  /** Final normalization and output projection of the first `n` rows of `last`, into the first
    * `n` rows of `logits`.
    */
  def projectLast(n: Int, wideScratch: => Buf = verified): Unit = DenseTiming(timing, "output", true) {
    stack.weights.outNorm.foreach(backend.rmsNorm(last, _, n, dim, normEps, last))
    stack.multiply(last, n, dim, wideScratch)(stack.weights.output -> logits)
    // This runs on the device. A vocabulary of a quarter of a million takes milliseconds per
    // token on the host.
    if logitScale != 1f then backend.scale(logits, logitScale, n * vocabSize)
    logitSoftCap.foreach(backend.softCap(logits, _, n * vocabSize))
  }
