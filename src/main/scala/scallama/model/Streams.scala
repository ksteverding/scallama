package scallama.model

import java.lang.foreign.ValueLayout
import java.util.concurrent.atomic.LongAdder
import scallama.Sizes
import scallama.loop
import scallama.backend.{Activation, AllCores, Backend, StreamMixer}
import scallama.gguf.{Dequant, TensorInfo}

/** The state of a pass through a model of several residual streams (Qwen4), and the two steps
  * that take the place of normalizing and adding in other families. A sub-block reads
  * `entered`, the streams joined by its mixer. What it puts out is added to each
  * stream by the share the mixer gave it. The state is kept here, all rows of a pass in
  * all streams, so the pass around the layers (`LayerPass`) sees rows of the model's
  * width before the first layer and after the last. With several batches, a
  * batch's rows are copied out for a layer and back (`batch`).
  */
private[model] final class Streams[B <: Backend & Singleton](val weights: StreamWeights[B], config: ModelConfig, maxBatch: Int, maxPass: Int):
  val backend: weights.backend.type = weights.backend
  import backend.Buf
  import config.{dim, normEps}
  import weights.size
  import Streams.{LookedUpAlone, WakeNanos}

  private val hashed      = config.ngrams.zip(weights.table)
  private var held        = Held(maxPass) // A pass can become longer before the first request.
  private[model] def state: Buf = held.state
  private val shares: Buf = backend.alloc(Sizes.elements(maxBatch, size.count))
  /** What the current sub-block reads. */
  val entered: Buf        = backend.alloc(Sizes.elements(maxBatch, dim))

  private var waited       = false // Whether the last lookup waited for the disk.
  private val gate: Buf    = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val up: Buf      = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val share: Buf   = backend.alloc(maxBatch)
  private val ofShared: Buf = backend.alloc(Sizes.elements(maxBatch, dim))

  /** What is kept of all rows of a pass, and of the current batch where a pass has several. */
  private final class Held(val rows: Int):
    private val batch = if rows > maxBatch then maxBatch else 0
    val lookedUp       = new Array[Float](if hashed.isEmpty then 0 else LookedUpAlone.min(rows) * dim)
    val state: Buf     = backend.alloc(Math.multiplyExact(rows, size.width))
    val part: Buf      = backend.alloc((batch * size.width).max(1))
    val ngrams: Buf    = backend.alloc(if hashed.isEmpty then 1 else rows * dim)
    val ngramPart: Buf = backend.alloc((if hashed.isEmpty then 0 else batch * dim).max(1))
    def buffers: Seq[Buf] = Seq(state, part, ngrams, ngramPart)

  /** Makes a pass hold `rows` rows from now on. Nothing of an earlier pass is kept. */
  def lengthen(rows: Int): Unit =
    held.buffers.foreach(backend.discardResidual)
    held = Held(rows)

  /** How many more values passes of `rows` rows take than now, by buffer. */
  def longer(rows: Int): Seq[Long] =
    val more = (rows - held.rows).toLong
    Seq(more * size.width, maxBatch.toLong * size.width) ++ (if hashed.isEmpty then Nil else Seq(more * dim, maxBatch.toLong * dim))

  /** Starts a pass from the `n` embedded rows of `x`. `rows` holds the n-gram table rows for
    * each of them, head after head (`NgramShape.rowsOf`).
    */
  def begin(x: Buf, n: Int, rows: => Array[Int]): Unit =
    val pass = held
    import pass.{lookedUp, ngrams}
    require(n <= pass.rows, s"a pass of $n rows, where the streams hold ${pass.rows}")
    backend.spread(x, n, size, state)
    for (shape, table) <- hashed do
      val chosen = rows
      if n > LookedUpAlone then backend.lookUp(table, chosen, n * shape.heads, ngrams)
      else
        def look(i: Int): Unit = Dequant.row(table, chosen(i), lookedUp, i * shape.width)
        // Rows are scattered across a table of 14 GB. The few of an answer's step are worth
        // waking the other cores only if the step before waited for the disk.
        val start = System.nanoTime()
        if waited then AllCores.each(n * shape.heads)(look) else loop(n * shape.heads)(look)
        waited = System.nanoTime() - start > WakeNanos
        backend.write(ngrams, lookedUp, n * dim)

  /** Reads what `begin` will look up for `coming`, the inputs of a sequence's next pass,
    * while the device works on this pass. The first rows' windows lack what comes before them.
    */
  def readAhead(coming: Array[Input]): Unit =
    for (shape, table) <- hashed do
      Streams.touch(table, shape.rowsOfPass(coming.length, Seq(NgramShape.Read(0, coming, _ => None)))): Unit

  /** Runs a layer on the state of `n` rows of the pass: all of it where the pass is one
    * batch, and with `first` a batch beginning at that row of the pass.
    */
  def batch(first: Option[Int], n: Int)(layer: Working => Unit): Unit =
    val pass = held
    import pass.{ngramPart, ngrams, part}
    first match
      case None      => layer(Working(state, ngrams, n))
      case Some(row) =>
        val values = n * size.width
        backend.copy(state, row * size.width, part, 0, values)
        if hashed.nonEmpty then backend.copy(ngrams, row * dim, ngramPart, 0, n * dim)
        layer(Working(part, ngramPart, n))
        backend.copy(part, 0, state, row * size.width, values)

  /** The first `n` rows of `state` and of their n-gram embeddings, on their way through a layer. */
  final class Working private[Streams] (state: Buf, ngrams: Buf, n: Int):
    /** The streams joined for the first sub-block of layer `l`, after its n-gram
      * embeddings, if it has them, were added to the streams.
      */
    def enter(l: Int, runs: Seq[backend.Continued]): Buf =
      for (shape, own) <- config.ngrams.zip(weights.layers(l).ngrams) do
        backend.ngramInput(state, ngrams, n, runs, size, normEps, own, shape.kernel, shape.size)
      join(weights.layers(l).beforeMixer)

    def enterFeedForward(l: Int): Buf = join(weights.layers(l).beforeFeedForward)

    private def join(mixer: StreamMixer[backend.Weight]): Buf =
      backend.mixStreams(state, n, size, normEps, mixer, entered, shares)
      entered

    /** Adds what the sub-block put out to the streams. */
    def leave(out: Buf): Unit = backend.addToStreams(state, n, size, out, shares)

    /** Joins the shared expert to routed experts before distributing the row to its streams. */
    def leaveFeedForward(l: Int, out: Buf): Unit =
      weights.layers(l).shared match
        case None => leave(out)
        case Some(expert) =>
          backend.matmul(entered, n)(expert.gate -> gate, expert.up -> up, expert.share -> share)
          backend.gatedMatmul(gate, up, n, expert.hidden, Activation.Silu)(expert.down -> ofShared)
          backend.addSharedToStreams(state, n, size, out, shares, ofShared, share)

    /** Joins the streams before the output into `x`, the model's final states. */
    def finish(x: Buf): Unit = backend.mixStreams(state, n, size, normEps, weights.beforeOutput, x, shares)

  /** Mixes `count` rows of `state` from `first` onwards through the output mixer into
    * `entered`, without changing `state`. Used by the logit lens on intermediate layers.
    */
  private[model] def mixOutput(first: Int, count: Int): Buf =
    val pass = held
    require(count >= 1 && count <= maxBatch && first >= 0 && first + count <= pass.rows)
    val src =
      if first == 0 then pass.state
      else backend.within(pass.state, first * size.width, count * size.width).getOrElse {
        val buf = if pass.rows > maxBatch then pass.part else backend.alloc(Sizes.elements(count, size.width))
        backend.copy(pass.state, first * size.width, buf, 0, count * size.width)
        buf
      }
    backend.mixStreams(src, count, size, normEps, weights.beforeOutput, entered, shares)
    entered

  /** The state after the current layer, read for a test: `n` rows of all streams. */
  private[model] def read(n: Int): Array[Float] =
    backend.readArray(state, 0, n * size.width)

private[model] object Streams:
  /** The most rows of a pass whose n-grams one thread looks up: an answer's steps. */
  private val LookedUpAlone = 32
  /** A lookup that took longer than this waited for the disk, and the next one is shared among the cores. */
  private val WakeNanos = 100_000L
  private val RowsPerTask = 256

  /** Reads the ends of some rows of a table that lies in a file, on all cores. They are all
    * over gigabytes, and a page that this process has not read before holds up whoever
    * reads it first, more so where the host does not have it in memory. Returns the sum of
    * the bytes read.
    */
  def touch(table: TensorInfo, rows: Array[Int]): Long =
    val width = table.tpe.byteSize(table.cols)
    val sum   = new LongAdder
    AllCores.each(Math.ceilDiv(rows.length, RowsPerTask)) { task =>
      for i <- task * RowsPerTask until Math.min(rows.length, (task + 1) * RowsPerTask) do
        sum.add(table.data.get(ValueLayout.JAVA_BYTE, rows(i) * width).toLong + table.data.get(ValueLayout.JAVA_BYTE, (rows(i) + 1) * width - 1))
    }
    sum.sum
