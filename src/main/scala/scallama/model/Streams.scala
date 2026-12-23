package scallama.model

import java.lang.foreign.ValueLayout
import java.util.concurrent.atomic.LongAdder
import scallama.loop
import scallama.backend.{Activation, AllCores, Backend}
import scallama.gguf.{Dequant, TensorInfo}

/** The state of a pass through a model of several residual streams (Qwen4), and what stands
  * where other families normalize and add: a sub-block reads `entered`, the streams joined by
  * its mixer, and what it puts out is added to every stream by the share the mixer gave it.
  * The state is kept here, the rows of a whole pass in all streams, so the pass around the layers
  * (`LayerPass`) sees rows of the model's width before the first layer and after the last.
  * Of a pass of several batches a batch's rows are copied out for a layer and back (`batch`).
  */
private[model] final class Streams[B <: Backend & Singleton](val weights: StreamWeights[B], config: ModelConfig, maxBatch: Int, maxPass: Int):
  val backend: weights.backend.type = weights.backend
  import backend.Buf
  import config.{dim, normEps}
  import weights.size
  import Streams.{LookedUpAlone, WakeNanos}

  private val hashed      = config.ngrams.zip(weights.table)
  private var held        = Held(maxPass) // before the first request a pass can become longer
  private[model] def state: Buf = held.state
  private val shares: Buf = backend.alloc(maxBatch * size.count)
  /** What the sub-block at hand reads. */
  val entered: Buf        = backend.alloc(maxBatch * dim)

  private var waited       = false // for the disk, at the last lookup
  private val gate: Buf    = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val up: Buf      = backend.alloc((maxBatch * weights.widestShared).max(1))
  private val share: Buf   = backend.alloc(maxBatch)
  private val ofShared: Buf = backend.alloc(maxBatch * dim)

  /** What is kept of all rows of a pass, and of the batch at hand where a pass has several. */
  private final class Held(val rows: Int):
    private val batch = if rows > maxBatch then maxBatch else 0
    val lookedUp       = new Array[Float](if hashed.isEmpty then 0 else LookedUpAlone.min(rows) * dim)
    val state: Buf     = backend.alloc(Math.multiplyExact(rows, size.width))
    val part: Buf      = backend.alloc((batch * size.width).max(1))
    val ngrams: Buf    = backend.alloc(if hashed.isEmpty then 1 else rows * dim)
    val ngramPart: Buf = backend.alloc((if hashed.isEmpty then 0 else batch * dim).max(1))
    def buffers: Seq[Buf] = Seq(state, part, ngrams, ngramPart)

  /** Has a pass hold `rows` rows from now on. Nothing of an earlier pass is kept. */
  def lengthen(rows: Int): Unit =
    held.buffers.foreach(backend.discardResidual)
    held = Held(rows)

  /** Values more that passes of `rows` rows take than those of now, by buffer. */
  def longer(rows: Int): Seq[Long] =
    val more = (rows - held.rows).toLong
    Seq(more * size.width, maxBatch.toLong * size.width) ++ (if hashed.isEmpty then Nil else Seq(more * dim, maxBatch.toLong * dim))

  /** Starts a pass from the `n` embedded rows of `x`. `rows` are the rows of the n-gram table
    * for each of them, head after head (`NgramShape.rowsOf`).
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
        // The rows lie all over a table of 14 GB. The few of an answer's step are worth waking the
        // other cores only where the step before had to wait for the disk.
        val start = System.nanoTime()
        if waited then AllCores.each(n * shape.heads)(look) else loop(n * shape.heads)(look)
        waited = System.nanoTime() - start > WakeNanos
        backend.write(ngrams, lookedUp, n * dim)

  /** Reads what `begin` will look up for `coming`, the inputs of a sequence's next pass, while the
    * device works on this one. The windows of the first of them lack what comes before them.
    */
  def readAhead(coming: Array[Input]): Unit =
    for (shape, table) <- hashed do
      Streams.touch(table, shape.rowsOfPass(coming.length, Seq(NgramShape.Read(0, coming, _ => None)))): Unit

  /** Runs a layer on the state of `n` rows of the pass: all of it where the pass is one batch,
    * and with `first` a batch that begins at that row of the pass.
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
    /** The streams joined for the first sub-block of layer `l`, after the layer's n-gram
      * embeddings, if it has them, were added to them.
      */
    def enter(l: Int, runs: Seq[backend.Continued]): Buf =
      for (shape, own) <- config.ngrams.zip(weights.layers(l).ngrams) do
        backend.ngramInput(state, ngrams, n, runs, size, normEps, own, shape.kernel, shape.size)
      join(weights.layers(l).beforeMixer)

    def enterFeedForward(l: Int): Buf = join(weights.layers(l).beforeFeedForward)

    private def join(mixer: scallama.backend.StreamMixer[backend.Weight]): Buf =
      backend.mixStreams(state, n, size, normEps, mixer, entered, shares)
      entered

    /** Adds what the sub-block put out to the streams. */
    def leave(out: Buf): Unit = backend.addToStreams(state, n, size, out, shares)

    /** Join the shared expert to the routed ones before distributing the row to its streams. */
    def leaveFeedForward(l: Int, out: Buf): Unit =
      weights.layers(l).shared match
        case None => leave(out)
        case Some(expert) =>
          backend.matmul(entered, n)(expert.gate -> gate, expert.up -> up, expert.share -> share)
          backend.gatedMatmul(gate, up, n, expert.hidden, Activation.Silu)(expert.down -> ofShared)
          backend.addSharedToStreams(state, n, size, out, shares, ofShared, share)

    /** The streams joined before the output, into `x`: the model's final states. */
    def finish(x: Buf): Unit = backend.mixStreams(state, n, size, normEps, weights.beforeOutput, x, shares)

  /** The state after the layer at hand, read for a test: `n` rows of all streams. */
  private[model] def read(n: Int): Array[Float] =
    val values = new Array[Float](n * size.width)
    backend.read(state, 0, values)
    values

private[model] object Streams:
  /** Most rows of a pass whose n-grams one thread looks up: the steps of an answer. */
  private val LookedUpAlone = 32
  /** What it takes to share a lookup among the cores, at the least. */
  private val WakeNanos = 100_000L
  private val RowsPerTask = 256

  /** Reads the ends of some rows of a table that lies in a file, on all cores. They are all over
    * gigabytes, and a page that this process has not read before holds up whoever reads it first,
    * more so where the host does not have it in memory. Returns the sum of the bytes read.
    */
  def touch(table: TensorInfo, rows: Array[Int]): Long =
    val width = table.tpe.byteSize(table.cols)
    val sum   = new LongAdder
    AllCores.each(Math.ceilDiv(rows.length, RowsPerTask)) { task =>
      for i <- task * RowsPerTask until Math.min(rows.length, (task + 1) * RowsPerTask) do
        sum.add(table.data.get(ValueLayout.JAVA_BYTE, rows(i) * width).toLong + table.data.get(ValueLayout.JAVA_BYTE, (rows(i) + 1) * width - 1))
    }
    sum.sum
