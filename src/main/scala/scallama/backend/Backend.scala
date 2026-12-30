package scallama.backend

import scallama.Top
import scallama.gguf.{Dequant, TensorInfo}

/** Arithmetic requested for the duration of a stable model pass. */
private[scallama] enum StablePass:
  case Decode, Prefill, Prediction
  /** The rows of one sequence: a token and the proposals after it. Each row is computed as if it
    * were alone in a pass. The weights are read once for all of them.
    */
  case Check
  /** The rows of a prompt that is scored. Each row is computed the same way however many rows
    * are read with it. So a question gets the same scores when it is read with the end of its
    * text and when it is read alone behind it, if that end was read alike too.
    */
  case Alike

/** Which components of a head vector rotary embedding rotates together. */
enum RopePairing:
  /** Component `i` with `i + headDim / 2` (GPT-NeoX convention; Qwen). */
  case SplitHalf

  /** Component `2i` with `2i + 1` (original convention; Llama, Granite). */
  case Adjacent

  /** Only the first `dims` components rotate. Component `i` rotates with `i + dims / 2`. The
    * rest of the vector stays as it is (Qwen3.5).
    */
  case SplitFront(dims: Int)

  /** The number of split pairs that rotate, or None when every adjacent pair rotates. */
  def splitPairs(headDim: Int): Option[Int] = this match
    case Adjacent         => None
    case SplitHalf        => Some(headDim / 2)
    case SplitFront(dims) =>
      require(dims >= 0 && dims <= headDim && dims % 2 == 0, s"$dims turning components in a head of $headDim")
      Some(dims / 2)

/** Linear attention by the gated delta rule and its geometry. Queries and keys are `headDim`
  * wide. Values have the same width unless `valueWidth` gives another width. Value head `h`
  * pairs with key head `h mod keyHeads`. Each token has one query and `updates` key-value
  * pairs per head. A negative `decayMin` sets a lower bound on the log decay.
  */
final case class DeltaShape(keyHeads: Int, valueHeads: Int, headDim: Int, kernel: Int, sigmoidGate: Boolean = false,
    @scala.annotation.unroll updates: Int = 1, valueWidth: Option[Int] = None, decayMin: Float = 0f):
  require(kernel > 0, s"linear attention needs a positive tap count, got $kernel")
  require(updates > 0 && valueWidth.forall(_ > 0), "linear attention needs a positive update count and value width")
  def keyDim: Int       = Math.multiplyExact(keyHeads, headDim)
  val valueHeadDim: Int = valueWidth.getOrElse(headDim)
  def valueDim: Int     = Math.multiplyExact(valueHeads, valueHeadDim)
  /** Width of queries, keys and values side by side, which is what the convolution runs over. */
  def mixedDim: Int =
    val keys = keyDim
    Math.addExact(keys, Math.multiplyExact(updates, Math.addExact(keys, valueDim)))
  /** What such a layer keeps of a sequence: a matrix per value head, and the convolution's last inputs. */
  def memory: MemorySize = MemorySize.convolution(kernel, mixedDim, Math.multiplyExact(valueDim, headDim))

/** Floats that a layer that remembers keeps of a sequence. `matrices` holds what the layer
  * has made of the sequence. `window` holds the last rows it was given. `history` floats more
  * are kept once for the sequence, not per layer: the last rows of Qwen4's n-gram convolution
  * and the indexer's open block.
  */
final case class MemorySize(matrices: Int, window: Int, history: Int = 0):
  /** CUDA stores two float arrays, and a third when there is a history. Even an empty plane has an address. */
  def devicePlanes(layers: Int): Seq[Long] = Seq(matrices, window).map(n => Math.multiplyExact(4L * layers, n.toLong).max(4L)) ++ Option.when(history > 0)(4L * history)

object MemorySize:
  /** Each convolution keeps the inputs preceding the current row under its taps. */
  private[scallama] def convolution(taps: Int, width: Int, matrices: Int = 0): MemorySize =
    MemorySize(matrices, Math.multiplyExact(taps - 1, width))

/** Where a pass leaves what its layers remember of a sequence, as it is once `rows` rows of the sequence were read. */
private[scallama] final case class KeptAfter[+M](rows: Int, state: M)

/** Positions on several axes (such as time, row and column) for rotary embedding, where the
  * pairs of a vector rotate by different axes.
  *
  * @param at   `at(3 * t + axis)` is the position of row `t` of the span on one axis. It is a
  *             new array for every pass.
  * @param axes the axis each pair rotates by, or a negative number for a pair that does not
  *             rotate. It is the same array object on every call for a given table.
  */
final case class AxisPositions(at: Array[Int], axes: Array[Int])

/** How position rotates the head vectors of a layer. It gives the rotary frequencies of the
  * pairs, how the pairs lie in a vector, and positions on several axes where a model has them.
  */
final case class Rotation(frequencies: Array[Double], pairing: RopePairing, positions: Option[AxisPositions] = None)

/** Free and total memory of a device, in bytes. */
final case class MemoryUse(free: Long, total: Long):
  /** The free memory on a device that shares the host's memory (a GB10) is what the host reports
    * as `available`, less `kept` for the host itself. CUDA there counts only memory that nothing
    * holds, not the file cache that the kernel drops on demand. With 61 GB of model files cached,
    * a GB10 reported 57 GB free and the host 117 GB available (11 Dec). NVIDIA advises reading
    * `MemAvailable` there: https://docs.nvidia.com/dgx/dgx-spark/known-issues.html. Going over
    * that limit brings no CUDA error there but the kernel's OOM killer, which is why `kept` is
    * subtracted.
    */
  def sharingHost(available: Option[Long], kept: Long): MemoryUse =
    available.fold(this)(host => copy(free = (host - kept).max(0L).min(total)))

/** A cache after `Backend.grownKv`: the cache to continue with, and the layout it has now if it
  * was made larger. The layout is None when there was no memory for more, and the cache is as
  * large as it was.
  */
final case class GrownKv[C](cache: C, layout: Option[KvLayout])

/** A cache was lost while it waited in host memory to be made larger. Another program took
  * its memory, and the sequence cannot continue. The cache that was given back for that must
  * not be used again.
  */
final class KvLost(message: String, cause: Throwable) extends RuntimeException(message, cause)

/** Query rows per layer read through a page table or gathered across a page boundary. */
final case class PagedAttentionUse(directRows: Long = 0L, gatheredRows: Long = 0L, batches: Long = 0L)

/** How a backend's device cache of experts has been used since startup.
  *
  * @param cachedBytes   the size of the cache
  * @param totalBytes    the size of all experts
  * @param found         experts that a pass needed and found in the cache
  * @param loaded        experts that a pass needed and uploaded into the cache
  * @param staged        experts uploaded for one batched pass only, because the cache was full
  * @param uploadedBytes bytes of expert data moved to the device, including link trials and
  *                      completed promotion pieces
  * @param chosen        of `found`, the expert uses that the device routed and served through
  *                      a layer's address table, including all-hit batches in a partial pool
  * @param cpuUses       expert uses served by the processor in partial pools
  * @param residentUses  expert uses served by resident experts in partial pools
  * @param streamedUses  expert uses served by foreground uploads in partial pools
  * @param admitted      complete experts that were synchronously admitted on a miss in automatic
  *                      partial pools
  * @param promotedBytes bytes of background transfers that completed in partial pools
  * @param decodeResident expert uses served by resident experts during decode passes
  * @param decodeUses     expert uses of decode passes in partial pools
  * @param early         of `staged`, the experts that arrived while the layer before theirs was
  *                      being computed
  * @param shared        of `admitted`, the experts that arrived for a few rows while the
  *                      processor computed other experts that those rows lack
  */
final case class ExpertCacheUse(cachedBytes: Long, totalBytes: Long, found: Long, loaded: Long, staged: Long, uploadedBytes: Long, chosen: Long = 0L,
    cpuUses: Long = 0L, residentUses: Long = 0L, streamedUses: Long = 0L, promotedBytes: Long = 0L, decodeResident: Long = 0L, decodeUses: Long = 0L, admitted: Long = 0L, early: Long = 0L, shared: Long = 0L):
  def splitUses: Long = residentUses + streamedUses + cpuUses
  def uses: Long = if splitUses > 0 then splitUses else found + loaded + staged
  def hitRatio: Double = (if splitUses > 0 then residentUses else found).toDouble / uses.max(1L)

/** Whether all the experts are loaded at startup, and why. */
private[scallama] enum ExpertLoad:
  case Fill(bytes: Long)
  case Hybrid(description: String)
  case NoRoom(reason: String)
  case Context, Scratch, CacheLimit, ByRequest

  def line(context: Int): String = this match
    case Hybrid(description) => description
    case NoRoom(reason) => s"experts by use: $reason"
    case Fill(_)    => s"experts at load: all fit with a context of $context per slot"
    case Context    => s"experts by use: all experts and a context of $context per slot do not fit together"
    case Scratch    => s"experts by use: all experts and a context of $context per slot fit, with too little memory left for scratch"
    case CacheLimit => "experts by use: all experts exceed the configured expert cache size"
    case ByRequest  => "experts by use: requested by the experts override"

/** Consecutive rows of a pass that belong to one sequence. Rows `row0 until row0 + n` of the
  * activation buffers are at positions `pos0 until pos0 + n`. A pass may carry several spans.
  *
  * @param causal whether a row attends only to positions up to its own. In a span that is not
  *               causal (an image), rows also attend to the later rows of the span.
  * @param textEnd the exclusive end of a whole embedding text, including keys beyond this query
  *                batch. Its local layers see half their GGUF window on either side.
  */
final case class Span(row0: Int, n: Int, pos0: Int, causal: Boolean = true, textEnd: Option[Int] = None):
  require(!causal || textEnd.isEmpty, "a text end requires a noncausal span")
  require(textEnd.forall(_ >= pos0.toLong + n), "the text must contain every query in the span")

  def lookback(window: Int): Int =
    if textEnd.isDefined && window != Int.MaxValue then window / 2 + 1 else window
  def firstKey(row: Int, window: Int): Int = Math.max(0, pos0 + row + 1 - lookback(window))
  def untilKey(row: Int, window: Int): Int = textEnd match
    case Some(end) if window != Int.MaxValue => Math.min(end.toLong, pos0.toLong + row + 1 + window / 2).toInt
    case Some(end) => end
    case None => pos0 + (if causal then row + 1 else n)

object Span:
  /** Whether the spans of `runs` follow each other in the rows of a pass, without a gap or an overlap. */
  def adjoin[A](runs: Seq[A])(span: A => Span): Boolean =
    runs.iterator.zip(runs.iterator.drop(1)).forall((left, right) => span(left).row0.toLong + span(left).n == span(right).row0)

/** The heads of an attention layer, as far as they decide how long its attention takes:
  * `heads` query heads on `kvHeads` key and value heads, each `headDim` wide. Each row sees
  * the last `window` positions.
  */
final case class Heads(heads: Int, kvHeads: Int, headDim: Int, window: Int)

/** Attention in which the distance between two rows counts (see `Backend.attendByDistance`).
  * A row attends to the `back` rows before it, to itself, and to the `ahead` rows after it, as
  * far as there are such rows.
  *
  * @param offset the row of the distances that stands for distance zero. A key `d` rows
  *               before its query is at row `offset + d`.
  * @param scale  what every score is multiplied by.
  * @param cap    the value that no score exceeds, where scores are bounded
  *               (`cap · tanh(score / cap)`)
  */
final case class ByDistance(heads: Int, headDim: Int, back: Int, ahead: Int, offset: Int, scale: Float, cap: Option[Float])

/** Passes launched early on the device, before the host reaches them, and how many of those had to be run again. */
final case class Foreseen(launched: Long, repeated: Long)

/** The numeric operations a transformer needs, over storage the backend owns.
  *
  * The model is written once against this trait; `Buf`, `Weight` and `KvCache` are opaque to it.
  * All activations are row-major 32-bit floats. Operations mutate their output buffer and never
  * allocate, so a forward pass runs in memory reserved in advance. `close()` releases
  * everything a backend allocates.
  */
trait Backend extends AutoCloseable:
  /** A mutable activation buffer. */
  type Buf

  /** A read-only model parameter, kept in its stored (possibly quantized) format. */
  type Weight

  /** Keys and values of every layer for one sequence. */
  type KvCache

  /** The experts of one mixture-of-experts layer. A backend may keep only some of them in its
    * own memory at any time.
    */
  type Experts

  /** What the layers that are not attention remember of one sequence. For each layer, it holds
    * a matrix for every value head of linear attention and the last few inputs of its
    * convolution. It has a fixed size however long the sequence is. It cannot be wound back;
    * it can only be copied and cleared.
    */
  type Memory

  def name: String
  private[scallama] def splitting: Boolean = false
  private[scallama] def prepareRotation(values: Array[Double] | Array[Int]): Unit = ()
  private[scallama] def servingReady(): Unit = ()
  /** The startup line on experts, as it is once the backend serves. */
  private[scallama] def servingLine(experts: String): String = experts
  private[scallama] def admissionFailure: Option[Throwable] = None
  private[scallama] def moreDenseLayers: Option[Int] = None
  private[scallama] def densePlacement(file: scallama.gguf.GgufFile): Option[scallama.model.DensePlacement] = None

  /** What the backend has to say about its device and the choices it made for it. */
  def describe: Seq[String] = Seq(name)

  /** What the backend found out while working that it could not report when it described itself.
    * It is kept for a report at the end.
    */
  def afterWork: Seq[String] = Seq.empty

  /** How many passes were launched early on the device, before the host reaches them, and how
    * many of those had to be run again. It is None where there is no device to count them
    * (`CpuBackend`).
    */
  def foreseenPasses: Option[Foreseen] = None

  /** The choices made at load that can be tried while serving; empty where there are none. */
  def tunables: Seq[Tunable] = Seq.empty

  /** Takes `way` as the choice for `what` with `rows` requests together, as `tunables` names
    * them. It replaces the current variant from the next pass on.
    */
  def take(what: String, rows: Int, way: String): Unit = ()

  /** Applies a public selection and returns whether the effective plan changed. A backend that
    * has several plans behind one displayed choice accounts for each plan it replaces.
    */
  private[scallama] def take(choice: Tunable, way: String): Boolean =
    if !choice.ways.contains(way) then false
    else
      take(choice.what, choice.rows, way, trial = false)
      !tunables.exists(c => c.what == choice.what && c.rows == choice.rows && c.chosen == choice.chosen)

  /** Tune uses a temporary way while counting; a confirmed winner is taken for the saved store. */
  private[scallama] def take(what: String, rows: Int, way: String, trial: Boolean): Unit = take(what, rows, way)

  /** Keeps what was taken for the next start on this device. */
  def keepTaken(): Unit = ()

  /** A single unseeded decode step may use the single-row product for the current card state. */
  private[scallama] def unseededStep[A](body: => A): A = body

  /** The scheduler has finished a pass with `sequences` sequences and `rows` rows in all, taking
    * `nanos` nanoseconds. It calls this on the scheduler's thread between two passes. A backend
    * that adapts its choices to the work it sees (`cuda/Adaptive`) uses it.
    */
  def passed(sequences: Int, rows: Int, nanos: Long): Unit = ()

  /** The temperature of the device in degrees Celsius, where it reports one. `Tune` uses it to
    * tell that a card is still heating while its rate does not show it yet.
    */
  def temperature: Option[Int] = None
  private[scallama] def trialReading: TrialReading = TrialReading.host

  /** A later comparison can depend on choices missing from this load. */
  private[scallama] def trialBasis: TrialReading.Result[Unit] = TrialReading.Result(())

  /** Tells the backend, once a model is loaded, which weights are multiplied with more than
    * a few rows at a time, and with how many rows at most. A backend with several ways to
    * multiply may measure them here and choose one. `measuring` says whether it measures
    * everything it could choose from, so `describe` can report that.
    */
  def calibrate(groups: Seq[Seq[(Weight, Int)]], measuring: Measuring = Measuring.AsKept): Unit = ()

  /** Whether a pass can multiply its rows by `weight` the same way for any number of rows (`StablePass.Alike`). */
  private[scallama] def multipliesAlike(weight: Weight): Boolean = true

  /** Tells the backend what kinds of heads a model's attention layers have, how many
    * positions their caches hold, and how many rows a batch has at most. A backend with
    * several ways to compute attention may measure them here and choose one. `measuring` asks
    * it to measure even the choices it remembers from an earlier run.
    */
  def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int, measuring: Measuring = Measuring.AsKept): Unit = ()

  private[scallama] def pagedQ8Tuning: Option[PagedQ8Tuning] = None

  /** Whether widening an ordinary causal target pass preserves its per-token arithmetic. */
  private[scallama] def widthIndependent: Boolean = false

  /** Runs a decode pass. Each sequence gets the same product and attention reductions as when
    * it advances alone. The scheduler sets the scope of this pass.
    */
  private[scallama] def stableDecode[A](body: => A): A = stablePass(StablePass.Decode)(body)

  /** Sets the scope of the arithmetic for this host launch sequence. Fixed prefill keeps its
    * product plan across changes to decoded-weight residency.
    */
  private[scallama] def stablePass[A](pass: StablePass)(body: => A): A = body

  /** Runs a pass that takes `batches` batches through each group of weights before it moves to
    * the next group. A backend may keep for the other batches what it prepared of the weights
    * for the first batch. It may choose its way of multiplying with that in mind.
    */
  def repeating[A](batches: Int)(pass: => A): A = pass

  /** Runs `pass`, which is one of a kind that comes again and again, as the steps of a
    * generation do. The same `sequences` (each cache and its position) come back each time,
    * each one position further than the time before, together with whatever else `of` says of
    * the kind. A backend with a device may then have launched the whole pass on the device
    * before the host reaches it. It may run the pass a second time if the host's launch
    * sequence asked for something else. So `pass` must overwrite every device location the
    * predicted pass could write, even when the prediction misses. If a caller chooses a
    * different destination from the one implied by the preceding steps, it must distinguish
    * that pass in `of` before it starts. The body must also tolerate repetition without
    * depending on its own host-side changes. A pass through layers that keep a memory of their
    * own is not such a pass.
    *
    * `meanwhile` is what the caller has to do that the pass does not wait for. It is run
    * once, before the pass. A backend that launches the pass early on its device runs
    * `meanwhile` when the device has the pass, so that the device is in use meanwhile. It must
    * not fail, and it must ask nothing of the backend but what the backend reports of itself.
    */
  def foreseen[A](of: Any, sequences: Seq[(KvCache, Int)], meanwhile: () => Unit)(pass: => A): A =
    meanwhile()
    pass

  private[scallama] def foreseen[A](of: Any, sequences: Seq[(KvCache, Int)], meanwhile: () => Unit, memories: Seq[Memory])(pass: => A): A =
    foreseen(of, sequences, meanwhile)(pass)

  /** Optional decoder-family embedding calibration has its own temporary scratch. */
  private[scallama] def embeddingTrials[A](run: => A): A = passScratch(run)
  /** A pass that may be given up and replayed keeps any growth of its scratch to itself. A
    * backend with device scratch releases that growth when `run` ends, however it ends.
    */
  private[scallama] def passScratch[A](run: => A): A = run

  /** A staged image can borrow the scratch of an idle text pass. The buffers and attention
    * cache are valid only during this call.
    */
  private[scallama] def imagePass[A](layout: KvLayout)(run: (Int => Buf, KvCache) => A): A =
    val cache = kvCache(layout)
    try run(alloc, cache)
    finally releaseKv(cache)

  /** Engines on this CUDA ordinal share a primary context and its terminal faults. */
  private[scallama] def cudaOrdinal: Option[Int] = None
  private[scallama] lazy val encoderOps: EncoderOps[Buf, Weight] = EncoderOps.reference(this)
  /** Attention to keys and values held in another backend's cache, where this backend has it.
    * It is how the streamed layers of a split attend on the card they project on.
    */
  private[scallama] def overRows: Option[OverRows[Buf, Weight]] = None

  def alloc(elems: Int): Buf
  private[scallama] final def allocRows(rows: Int, width: Int): Buf = alloc(Math.multiplyExact(rows, width))

  /** A split can discard its idle prompt buffer during admission. */
  private[scallama] def discardResidual(previous: Buf): Unit = ()

  def weight(t: TensorInfo): Weight

  /** A shared destination for the half and bfloat16 matrices of a vision encoder, where the
    * expert pool needs their space. Consume each weight before the next call. An encoder that
    * stages only inside `imagePass` can use temporary space. `total` is what its matrices take
    * where they stay on the device. `buffers` is what it then keeps next to its weights.
    */
  private[scallama] def imageStage(total: Long, largest: Long, temporary: Boolean = false, buffers: Long = 0L): Option[TensorInfo => Weight] = None

  /** Builds a session or a checkpoint. If the build fails, the device allocations made for it
    * are discarded. On the CPU those arrays become unreachable when construction unwinds.
    */
  def allocatingState[A](build: => A): A = build

  /** Builds something that can do without what it takes on the device before the backend is
    * closed. Its weights, buffers and caches are given back together; none of them can be given
    * back on its own.
    */
  private[scallama] def releasable[A](build: => A): Releasable[A] = Releasable(build)(())

  /** A cache of `positions` positions for layers whose keys and values are `widths(layer)` wide. */
  def kvCache(positions: Int, widths: Seq[Int]): KvCache = kvCache(KvLayout.dense(positions, widths))

  /** Backends with circular addressing may allocate the smaller per-layer capacities. */
  def kvCache(layout: KvLayout): KvCache

  /** The format the caches are made in, `Native` or `Q8`, never `Auto`. Where the engine
    * chooses, the backend has chosen by the time a cache is made (`KvWanted`). This is what
    * the backend says of its choice.
    */
  def kvChoice: KvChoice = KvChoice.Native
  final def kvFormat: KvCacheType = kvChoice.format

  def supportsPagedKv: Boolean = false

  /** How whole pages of caches of layers `widths` wide are parked in host memory and brought
    * back (`KvParking`). Where a `budget` in bytes is given, they stay within it. Otherwise
    * they stay within what the backend chooses from the host's memory. If it parks none, it
    * returns the reason instead.
    */
  def kvParking(widths: Seq[Int], budget: Option[Long]): Either[String, KvParking[KvCache]] =
    Left("a backend that copies no pages out of its caches")

  /** The same for a model with recurrent state. `reading` is the number of bytes of weights
    * that the processor reads from the model's file while it serves. They need the host's
    * memory more than parked pages do.
    */
  private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]): Either[String, StateParking[KvCache, Memory]] =
    Left("a backend that copies no pages out of its caches")
  def pagedAttentionUsage: PagedAttentionUse = PagedAttentionUse()

  /** Whether `grownKv` is there. A cache then begins small and is enlarged as its sequence
    * grows. So a context of a hundred thousand positions costs a short conversation nothing.
    */
  def growsKv: Boolean = false

  /** Whether the backend attends for a model that soft-caps its attention scores at `cap`, or
    * for one without a cap. Where the cap comes with each call, any cap is fine. On a card,
    * the cap is the one its kernels were compiled with. Two models that share a backend both
    * have to be served.
    */
  def capsScoresAt(cap: Option[Float]): Boolean = true

  /** Returns `cache` made larger: a cache of the first of the layouts `wanted` that the device
    * has memory for, with the first `rows` positions of `cache` in it, and `cache` given back.
    * The layouts are of the same model with more positions, the preferred one first. A layer
    * that was a ring before keeps its size, and a layer that was not has its rows in order
    * from the first. Where there is memory for none of them, the cache is as large as it was,
    * though it may lie elsewhere. The cache to continue with is what is returned, and it is
    * valid. Or `KvLost` is thrown, with the cache passed in already given back and not to be
    * used again. That happens where its rows had to wait in host memory and no cache could be
    * made after that. What fails before the old cache is given back (a download of its rows)
    * leaves it as it was and is thrown as it came.
    */
  def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
    throw UnsupportedOperationException("a KV cache that grows")

  /** Copies the first `rows` positions of `from` into `to`, as they are stored: two caches in
    * one piece, of the same model. `from` stays as it is, whatever is written behind its rows.
    * A layer with a window holds its first rows only until its sequence goes round it. Where
    * either cache has not room for so many of them in order, nothing of that layer is copied.
    * `to` then gets those rows from host memory (`windowRows`).
    */
  private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit = throw UnsupportedOperationException("rows copied from cache to cache")

  /** Copies to host memory what the layers of `cache` that have a window hold of the positions
    * before `end`. This is all of those positions that any position from `end` on reads, and
    * which the cache has to keep holding. It returns None where the host has no room for them,
    * or where the backend keeps none.
    */
  private[scallama] def windowRows(cache: KvCache, end: Int): Option[WindowRows[KvCache]] = None

  /** Whether `cutKv` and `turnKv` are there. Then a sequence that is longer than its cache holds
    * can continue, with rows taken out of the middle (`model.SessionCache`).
    */
  def cutsKv: Boolean = false

  /** Takes rows `keep until keep + drop` out of every layer of `cache`. The rows behind them,
    * up to row `used`, move down to begin at `keep`. A layer that holds every row so far moves
    * those rows. A ring that has gone round (more rows were written than it holds) moves the
    * rows it holds along with them: row `r` moves to where row `r - drop` was, and its first
    * rows are lost. A ring holds the newest rows only (`model.SessionCache` says why that is
    * enough).
    */
  def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = throw UnsupportedOperationException("a KV cache that is cut")

  /** Whether `poolKv` is there. A cache can then be given a pool where its rows can be cut.
    * Both need a plain cache whose rows lie in one plane per layer.
    */
  def poolsKv: Boolean = cutsKv

  def scoresPages(shape: Heads): Boolean = poolsKv

  /** Gives `cache` the pool `pool`, or takes its pool away where `pool` is None. No row moves.
    * The pool says which page each slot of a pooled layer holds. The sequence that owns the
    * cache gives it the same pool again when the cache is replaced by a larger one. While a
    * cache has a pool, every query of a pooled layer lies at or behind `pool.until`, and rows
    * are cut behind the pool only.
    */
  def poolKv(cache: KvCache, pool: Option[KvPool]): Unit =
    throw UnsupportedOperationException("a KV cache with a pool")

  /** The pages that a sequence with a pool has out of its cache, made where `poolsKv` is there.
    * Pages leave through it and come back through it (`KvOut`). `layout` is the sequence's
    * layout at its whole context. The sequence closes it when it is done.
    */
  def outKv(layout: KvLayout): KvOut[KvCache, Buf] = throw UnsupportedOperationException("pages out of a KV cache")

  private[scallama] def outKv(layout: KvLayout, maxPinnedBytes: Long): KvOut[KvCache, Buf] = outKv(layout)

  /** Rotates the keys of rows `row0 until row0 + rows` of `layer` by `by` positions. The
    * rotation is as if their tokens stood that much later in the sequence (`RotaryTurn`). The
    * keys must be in the coordinates written by `storeKeysValues`, including the Q8 transform.
    */
  def turnKv(cache: KvCache, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    throw UnsupportedOperationException("keys that are turned on")

  /** Creates a cache whose physical pages are acquired as the sequence grows. */
  def pagedKvCache(layout: KvLayout): KvCache = throw UnsupportedOperationException("paged KV cache")

  /** Makes [from, until) privately writable. A scheduler may prepare a pass before evaluation.
    * `optional` says that the sequence can do without these rows (the rows of a draft). To
    * make room for them, a backend then gives up nothing that the pass for the required rows
    * computes with.
    */
  def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean = false): Unit = ()

  /** Drops pages beyond the retained prefix. Ordinary storage stays allocated for reuse. */
  def truncateKv(cache: KvCache, keep: Int): Unit = ()

  /** Replaces the target's mappings with a whole-page prefix of the source. */
  def shareKvPrefix(source: KvCache, target: KvCache, tokens: Int): Unit =
    throw UnsupportedOperationException("shared KV prefix")

  /** Payload bytes of the mapped pages in these caches, counting a shared page once. */
  def physicalKvBytes(caches: Seq[KvCache]): Long = throw UnsupportedOperationException("physical paged KV bytes")

  /** Has `reclaim` give memory back after an allocation has failed and the callbacks named
    * before it did not help. `last` is for a callback that gives its memory back for good: it
    * runs after all others, and only for as much as is needed.
    */
  def onKvShortage(reclaim: () => Boolean, last: Boolean = false): Unit = ()

  /** Limits the caches in shared pages of `pageBytes` to `pages` pages at most, all sequences
    * together. Beyond that, a page is taken only after `reclaim` gave one back. Where `reclaim`
    * gives none, the page is refused as a full device refuses it.
    */
  def capKvPages(pageBytes: Long, pages: Long, reclaim: () => Boolean): Unit = ()

  /** Gives back the memory of a cache that is not used again. */
  def releaseKv(cache: KvCache): Unit = ()

  /** The memory of `layers` layers, each of `size`, for one sequence, cleared. */
  def memory(layers: Int, size: MemorySize): Memory

  /** Gives back a memory that is not used again. */
  def releaseMemory(memory: Memory): Unit = ()

  /** Forgets everything. */
  def clear(memory: Memory): Unit

  /** Makes `to` begin, in every layer, as `from` is; it may have room for more. */
  def remember(from: Memory, to: Memory): Unit

  /** The same for the first `part` of what each layer keeps, where the two may have room for
    * different lengths.
    */
  private[scallama] def remember(from: Memory, to: Memory, part: MemorySize): Unit

  /** `live` for one pass that checks proposals: it also leaves the state after the rows that `after` says, at most two. */
  private[scallama] def keepingAfter(live: Memory, after: Vector[KeptAfter[Memory]]): Memory = throw UnsupportedOperationException(s"$name cannot check proposed tokens")
  private[scallama] def keepsAfter: Boolean = false

  /** The experts of a layer. `gate` and `up` hold one matrix of `hidden × dim` per expert.
    * `down` holds one matrix of `dim × hidden` per expert, expert after expert.
    */
  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo): Experts

  /** The router needs `used` distinct experts for one token. */
  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int): Experts = experts(gate, up, down)

  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: Option[ExpertBias[Weight]]): Experts =
    require(bias.isEmpty, s"$name does not support expert biases")
    experts(gate, up, down, used)

  /** With `choice`, one F32 per expert, the router adds it to the sigmoid gate values only when
    * it chooses the experts. The chosen experts' weights come from the original gate values.
    */
  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int,
      bias: Option[ExpertBias[Weight]], choice: Option[TensorInfo]): Experts =
    require(choice.isEmpty, s"$name does not support a router selection bias")
    experts(gate, up, down, used, bias)

  protected final def choiceValues(t: TensorInfo): IArray[Float] = IArray.unsafeFromArray(Dequant.all(t))

  /** The experts of a layer whose gate and up matrices are one tensor (Gemma 4). That tensor is
    * `count × 2·hidden × dim`: each expert's `hidden` rows of its gate, then those of its up
    * matrix. `down` holds one matrix of `dim × hidden` per expert. Where `downScale(e)` is
    * given, what expert `e` puts out is multiplied by it. With `choice`, a number per expert in
    * F32, a row's experts are chosen by their sigmoid gate values plus that number, and their
    * weights come from those gate values alone (Inkling 2).
    */
  def fusedExperts(gateUp: TensorInfo, down: TensorInfo, used: Int, downScale: Option[IArray[Float]], choice: Option[TensorInfo] = None): Experts

  /** At load, the expert offsets still belong to the mapping. A split backend can move
    * individual bias rows along with the corresponding expert slot.
    */
  def mappedExperts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: ExpertBias[TensorInfo]): Experts =
    experts(gate, up, down, used, Some(bias.map(weight)))

  /** Announces `bytes` of memory that the caller will allocate later, so that a backend that
    * fills spare memory with experts leaves them free. Of those bytes, a cache that gives its
    * memory back at a shortage (decoded weights) leaves only `lending` free.
    */
  def reserve(bytes: Long, lending: Long): Unit = ()

  def reserve(bytes: Long): Unit = reserve(bytes, bytes)

  /** Whether the device has room for `bytes` with the scratch that grows later and a margin to
    * spare, before the weights are loaded (`LoadParts.largerPassNeeds`).
    */
  private[scallama] def spares(bytes: Long): Boolean = false

  /** Space charged for one allocation, including any device page rounding. */
  private[scallama] def allocationBytes(bytes: Long): Long = bytes

  /** Bytes of live recurrent state for slots the scheduler has yet to allocate. */
  private[scallama] def recurrentBytes(planes: Seq[Long], slots: Int): Long =
    if slots == 0 then 0L else Math.multiplyExact(planes.map(allocationBytes).sum, slots.toLong)

  /** Brings to the device now what the backend would otherwise bring when it is first needed
    * (the experts of mixture-of-experts layers), where all of it fits together with what was
    * reserved and `yetToCome` bytes more that the caller will still ask for. It is called once
    * the models are loaded. A backend that brings nothing early does nothing.
    */
  def prefetch(yetToCome: Long): Unit = ()

  /** Room for the target's KV and draft growth next to every registered expert, after other
    * reservations. `first` is the first slot's unrounded KV size before it is allocated.
    */
  private[scallama] def residentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] = None

  /** The same room where only part of the experts fits and those are unloaded as the KV grows. */
  private[scallama] def lentKvRoom(kvReserved: Long, first: Long, state: Seq[Long]): Option[Long] = None

  /** What `bytes` of device memory are worth to the experts that are not on the device. It is
    * None where experts do not use the memory of sequences; then the two operations below are
    * not asked for.
    */
  private[scallama] def lendingWorth(bytes: Long): Option[LendingWorth] = None

  /** Whether experts borrow unused conversation memory (`ExpertLending`). A sequence's cache
    * then starts small (`SessionCache.Small`) and trims back to that size.
    */
  private[scallama] def expertsBorrow: Boolean = lendingWorth(0L).isDefined

  /** Whether experts borrow, and none is away from the device. Then a sequence that takes more
    * than it needs would send some away.
    */
  private[scallama] def expertsLentWhole: Boolean = false

  /** Whether a partial expert placement can still lend memory to experts, once `yetToCome` bytes
    * more are taken. It is false where a cap on the expert cache leaves nothing to lend.
    */
  private[scallama] def canLendExperts(yetToCome: Long): Boolean = true

  /** Copies the first `rows` rows of `cache` to host memory and gives the cache back. It returns
    * None, with nothing changed, where the host has no room for them.
    */
  private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Stowed[KvLayout, KvCache]] = None

  /** The same for the first `part` of what each layer keeps in `memory`. */
  private[scallama] def stowMemory(memory: Memory, part: MemorySize): Option[Stowed[MemorySize, Memory]] = None

  /** Whether `prefetchAtLoad` will bring every registered expert, with `yetToCome` bytes more still to be taken. */
  private[scallama] def holdsExperts(yetToCome: Long): Boolean = true

  /** Prefetch and report the choice where the backend made one. */
  private[scallama] def prefetchAtLoad(yetToCome: Long): Option[ExpertLoad] =
    prefetch(yetToCome)
    None

  /** A backend can bypass its pass hook while all its expert weights are resident. */
  private[scallama] def needsExpertPass: Boolean = true

  /** Boundary of a complete forward pass, including its readback. A partial expert pool
    * may use a fraction of completed decode time for asynchronous promotions.
    *
    * @param steps how many steps of its text each sequence of a decode pass takes. It is more
    *              than one where the pass checks proposals.
    */
  private[scallama] def expertPass[A](decode: => Boolean, steps: Int = 1)(pass: => A): A = pass

  /** Bytes one such cache occupies. */
  def kvCacheBytes(positions: Int, widths: Seq[Int]): Long = kvCacheBytes(KvLayout.dense(positions, widths))
  def kvCacheBytes(layout: KvLayout): Long

  /** How many physical bytes to allow for any number of shared pages of this size. */
  def pageAllocation(bytes: Long): PageAllocation = PageAllocation.single(bytes)

  /** The free and total memory of the device in bytes, where there is a device to ask. Call it
    * on the thread that owns the backend.
    */
  def deviceMemory: Option[MemoryUse] = None

  /** The part of the free memory that the caches of sequences can have. A backend may have
    * reserved it for them. Call it on the same thread as `deviceMemory`.
    */
  private[scallama] def freeForKv: Option[Long] = deviceMemory.map(_.free)

  /** Reads the backend's memory after any shared encoder workspace has been given back. */
  private[scallama] def admitting[A](read: => A): A = read

  /** The use of the device cache of experts, where there is one. Same thread as `deviceMemory`. */
  def expertCache: Option[ExpertCacheUse] = None

  def write(dst: Buf, src: Array[Float], elems: Int): Unit
  /** Reads rows of a table that stays in the file as floats. Row `rows(i)` of `table` becomes
    * row `i` of `out`, for the first `n` entries of `rows`.
    */
  def lookUp(table: TensorInfo, rows: Array[Int], n: Int, out: Buf): Unit =
    val values = new Array[Float](Math.multiplyExact(n, table.cols))
    // They may lie all over a file that is not in memory.
    AllCores.each(n)(i => Dequant.row(table, rows(i), values, i * table.cols))
    write(out, values, values.length)
  def read(src: Buf, offset: Int, dst: Array[Float]): Unit
  private[scallama] inline def readArray(src: Buf, offset: Int, count: Int): Array[Float] =
    val values = new Array[Float](count)
    read(src, offset, values)
    values

  /** Divides each of the `n` rows of `dim` values in `x` by its root mean square, with `eps`
    * under the root. This is for rows that `lookUp` made. They are normalized without a gain
    * to the last bit, as `unitRms` does it for one row.
    */
  def normalizeRows(x: Buf, n: Int, dim: Int, eps: Float): Unit =
    val values = new Array[Float](Math.multiplyExact(n, dim))
    read(x, 0, values)
    AllCores.each(n)(i => scallama.unitRms(values, i * dim, dim, eps))
    write(x, values, values.length)

  /** Keep the scratch for a later `top` call through the forward pass. */
  private[scallama] def claimTop(width: Int, k: Int): Unit = ()

  /** Returns the `k` largest values of each of the `n` rows of `width` values in `x`. Here
    * every row is read and looked through. A backend with a device finds them there and reads
    * only those.
    */
  def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
    (0 until n).map { row =>
      val values = new Array[Float](width)
      read(x, row * width, values)
      Top.of(values, k)
    }
  def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit

  /** Prepares a fixed row order once. It copies the first n rows in that order from src to a
    * separate buffer dst and returns dst. The caller keeps the order unchanged.
    */
  private[scallama] def gatherRows(order: Array[Int], width: Int): (Buf, Int, Buf) => Buf =
    (src, n, dst) =>
      scallama.loop(n)(i => copy(src, order(i) * width, dst, i * width, width))
      dst

  /** The `elems` values of `x` from `first` on, as a buffer in their place, where a backend can
    * name a part of a buffer without copying it. Anything written there is written to `x`.
    */
  private[scallama] def within(x: Buf, first: Int, elems: Int): Option[Buf] = None

  /** Each `(w, out)` pair computes `out[n × w.rows] = x[n × w.cols] · wᵀ`.
    *
    * Products of the same input are given together, so a backend can prepare the input once.
    * All weights must have the same number of columns.
    */
  def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit

  /** Normalizes rows `first until first + n` of width `dim` by their root mean square, scaled
    * by `gain`. `out` may be `x`.
    */
  def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int = 0): Unit

  /** Like root-mean-square normalization, but with a mean. Every row is brought to zero mean
    * and unit variance, then multiplied by `gain` and shifted by `bias`. `out` may be `x`.
    */
  def layerNorm(x: Buf, gain: Weight, bias: Weight, n: Int, dim: Int, eps: Float, out: Buf): Unit

  /** Rotary position embedding, in place, on the rows of `span`, each `heads` vectors of width
    * `headDim`. Each rotating pair `j` rotates by `position × frequencies(j)`. `frequencies`
    * has `headDim / 2` entries. It must be the same array object on every call for a given
    * table, so a backend can keep its own copy. The position of a row is its position in the
    * sequence, unless `positions` says otherwise.
    */
  def rope(x: Buf, span: Span, heads: Int, headDim: Int, frequencies: Array[Double], pairing: RopePairing, positions: Option[AxisPositions] = None): Unit

  /** Multiplies the queries of `span`, all heads of a row `width` wide, by the factors of their positions. */
  def scaleQueries(q: Buf, span: Span, width: Int, temperature: AttentionTemperature): Unit

  /** The same, where the model has such a factor and the span reaches past the positions where
    * that factor is one. The rows of a sequence that was cut lie elsewhere in its cache than
    * their positions say; `places` gives those positions.
    */
  final def scaleQueries(q: Buf, span: Span, width: Int, temperature: Option[AttentionTemperature], places: Option[AxisPositions]): Unit =
    for factor <- temperature do
      val placed = places.fold(span)(p => span.copy(pos0 = p.at(0)))
      if factor.changes(placed) then scaleQueries(q, placed, width, factor)

  /** Stores already prepared keys and values without changing their coordinates.
    * `attention` takes queries in the same coordinates as those keys. To mix these rows with
    * `attend` or to use `turnKv`, first apply `prepareQueries` to the keys.
    * `storeKeysValues` is the complete operation.
    */
  def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit

  /** Causal dot-product attention with grouped keys and values, for the rows of `span` in `q`
    * and `out` (rows of `heads × headDim`). A query attends to the last `window` cached
    * positions up to and including its own. If the span is not causal, it also attends to the
    * rest of its span. Scores are multiplied by `scale` before the softmax. A model that
    * soft-caps its scores takes each scaled score `s` as `cap · tanh(s / cap)`: nearly `s`
    * where `s` is small, and never beyond `cap` either way.
    */
  def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int, out: Buf, sinks: Option[Weight] = None, cap: Option[Float] = None): Unit

  /** Full self-attention over the rows of Q, K and V of each text in the current layer. Each
    * span starts a new sequence. The buffers hold only the active rows.
    */
  def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, headDim: Int, scale: Float, out: Buf): Unit =
    throw UnsupportedOperationException(s"$name has no text encoder attention")

  /** `x += y` */
  def add(x: Buf, y: Buf, elems: Int): Unit

  /** `x *= factor` */
  def scale(x: Buf, factor: Float, elems: Int): Unit

  /** Adds `bias` (one row of width `dim`) to each of `n` rows of `x`. */
  def addBias(x: Buf, bias: Weight, n: Int, dim: Int): Unit

  /** Adds the biases to the three projections before any query or key is normalized, rotated or stored. */
  def qkvBias(q: Buf, k: Buf, v: Buf, n: Int, width: Int, kvWidth: Int, biases: Seq[Option[Weight]]): Unit =
    for (bias, (buf, cols)) <- biases.zip(Seq(q -> width, k -> kvWidth, v -> kvWidth)); b <- bias do addBias(buf, b, n, cols)

  /** A three-by-three convolution, channel by channel, over a grid of `rows × columns` cells of
    * `width` in `x`, row after row. Every cell's value becomes the sum of its own and its eight
    * neighbours', weighed by the channel's nine `taps`. The taps are row by row, with the
    * middle one for the cell itself. Nothing beyond the edges of the grid is used.
    */
  def gridConv(x: Buf, columns: Int, rows: Int, width: Int, taps: Weight, out: Buf): Unit

  /** A three-by-three convolution in steps of two over a grid of `rows × columns` cells of `in`
    * channels in `x`, row after row, as sound encoders begin with. It writes `made` rows of
    * `(columns + 1) / 2` cells of `out` channels to `y`. Cell `(j, p)` of the result sums the
    * cells of the grid at rows `2j + offset` to `2j + offset + 2` and columns `2p - 1` to
    * `2p + 1`, with nothing beyond the grid. `offset` is -1 for a grid from its beginning.
    * `taps` has, for each output channel and each position in the square (row by row), a weight
    * for each input channel. It has just one weight there if every channel is convolved on its own
    * (`perChannel`, when `in` equals `out`).
    */
  def halvingConv(x: Buf, rows: Int, columns: Int, in: Int, taps: Weight, out: Int, perChannel: Boolean, offset: Int, made: Int, y: Buf): Unit

  /** Clamps every value of `x` to the range `low` to `high`. */
  def clamp(x: Buf, low: Float, high: Float, elems: Int): Unit

  /** `x = cap · tanh(x / cap)`: values far below `cap` stay as they are, none exceeds it. */
  def softCap(x: Buf, cap: Float, elems: Int): Unit

  /** `x = activation(x)` */
  def activate(x: Buf, elems: Int, activation: Activation): Unit

  /** `gate = activation(gate) * up` */
  def gated(gate: Buf, up: Buf, elems: Int, activation: Activation): Unit

  /** Mixture-of-experts feed-forward of `n` rows of `x`. `router` scores every expert for a row.
    * The `used` best experts (see [[Routing.select]]) each compute
    * `down · (activation(gate · x) * (up · x))`. `out` receives the sum of their results,
    * weighted by the renormalized probabilities. `out` may be `x`.
    */
  def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int, activation: Activation, out: Buf): Unit

  /** Whether the backend applies `routing` to a mixture of experts. */
  def supportsExpertRouting(routing: ExpertRouting): Boolean =
    routing.gating == ExpertGating.Softmax && routing.normalize && routing.scale == 1f

  /** `expertFfn` with the router's gating function, normalization and scale. */
  def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int, activation: Activation, routing: ExpertRouting, out: Buf): Unit =
    require(supportsExpertRouting(routing), s"$name has no kernels for expert routing $routing")
    expertFfn(x, n, router, experts, used, activation, out)

  // Steps of a layer that a device can do in one go. Here each step is defined by the operations
  // it is made of, and that definition is its meaning. A backend overrides a step where one
  // fused step is cheaper than several small ones.

  /** Normalizes `n` rows of `x` into `normalized` with `rmsNorm`, then runs `matmul` on the
    * result with `products`. A backend that overrides this need not fill `normalized`.
    */
  def normalizedMatmul(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, normalized: Buf)(products: (Weight, Buf)*): Unit =
    rmsNorm(x, gain, n, dim, eps, normalized)
    matmul(normalized, n)(products*)

  /** Three distinct ungated projections, with their biases applied before rotary embedding. */
  def normalizedBiasedQkv(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, normalized: Buf)(
      q: (Weight, Buf), k: (Weight, Buf), v: (Weight, Buf), width: Int, kvWidth: Int, biases: Seq[Option[Weight]]): Unit =
    normalizedMatmul(x, gain, n, dim, eps, normalized)(q, k, v)
    qkvBias(q._2, k._2, v._2, n, width, kvWidth, biases)

  /** Add the rounded sum of the product and its bias to the residual. */
  def biasedMatmulAdding(x: Buf, n: Int)(w: Weight, bias: Weight, width: Int, into: Buf, via: Buf): Unit =
    matmul(x, n)(w -> via)
    addBias(via, bias, n, width)
    add(into, via, n * width)

  /** Runs `gated`, then `matmul` on the result with `products`. This is the second half of a
    * feed-forward block. A backend that overrides this may leave `gate` as it was.
    */
  def gatedMatmul(gate: Buf, up: Buf, n: Int, dim: Int, activation: Activation)(products: (Weight, Buf)*): Unit =
    gated(gate, up, n * dim, activation)
    matmul(gate, n)(products*)

  /** `matmul` with one weight. Its product, rows of `width`, is added to what `into` holds.
    * This is the last step of a sub-block, which adds to the residual stream. `via` is room
    * for the product, for a backend that adds in a step of its own.
    */
  def matmulAdding(x: Buf, n: Int)(w: Weight, width: Int, into: Buf, via: Buf): Unit =
    matmul(x, n)(w -> via)
    add(into, via, n * width)

  /** `gatedMatmul` likewise. */
  def gatedMatmulAdding(gate: Buf, up: Buf, n: Int, dim: Int, activation: Activation)(w: Weight, width: Int, into: Buf, via: Buf): Unit =
    gatedMatmul(gate, up, n, dim, activation)(w -> via)
    add(into, via, n * width)

  /** The feed-forward sub-block of a mixture-of-experts layer as a whole. The `n` rows of `x`
    * are normalized with `gain` into `via`, passed through `expertFfn`, and the result is
    * added to `x`.
    */
  def expertBlock(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, via: Buf)(router: Weight, experts: Experts, used: Int, activation: Activation, routing: ExpertRouting = ExpertRouting()): Unit =
    rmsNorm(x, gain, n, dim, eps, via)
    expertFfn(via, n, router, experts, used, activation, routing, via)
    residual(x, via, n, dim, None, eps)

  /** `x = (x + y) · factor` for `n` rows of width `dim`, with `y` normalized first if `norm` is
    * given. This is what a sub-block adds to the residual stream. `y` may be changed.
    */
  def residual(x: Buf, y: Buf, n: Int, dim: Int, norm: Option[Weight], eps: Float, factor: Float = 1f): Unit =
    norm.foreach(rmsNorm(y, _, n, dim, eps, y))
    add(x, y, n * dim)
    if factor != 1f then scale(x, factor, n * dim)

  /** The rows of one sequence in a pass. It holds the sequence's cache, where the rows are,
    * their positions on several axes where a model has them, and the factor on a query by its
    * position where the model has one.
    */
  final case class Sequence(cache: KvCache, span: Span, places: Option[AxisPositions],
      temperature: Option[AttentionTemperature] = None)

  /** Attention for every sequence of a pass in `layer`. Its queries in `q` are made ready, its
    * keys and values in `k` and `v` are stored, and each of its rows attends to its cache into
    * `out`. `valueNorm` is as in `storeKeysValues`. This is defined by those three steps, one
    * sequence after the other; a backend may take all sequences in one go.
    */
  def attend(q: Buf, k: Buf, v: Buf, out: Buf, layer: Int, sequences: Seq[Sequence], heads: Int, kvHeads: Int, headDim: Int,
      frequencies: Array[Double], pairing: RopePairing, queryNorm: Option[Weight], keyNorm: Option[Weight], valueNorm: Option[Weight],
      eps: Float, scale: Float, window: Int, sinks: Option[Weight] = None, cap: Option[Float] = None): Unit =
    for Sequence(cache, span, places, temperature) <- sequences do
      val rotation = Rotation(frequencies, pairing, places)
      prepareScaledQueries(q, span, heads, headDim, queryNorm, eps, rotation, temperature)
      storeKeysValues(cache, layer, span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)
      attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)

  /** A group of projections that goes through successive layers after append reservation. */
  private[scallama] trait AttentionBatch:
    def apply(q: Buf, k: Buf, v: Buf, out: Buf, layer: Int, heads: Int, kvHeads: Int, headDim: Int, frequencies: Array[Double],
        pairing: RopePairing, queryNorm: Option[Weight], keyNorm: Option[Weight], valueNorm: Option[Weight], eps: Float,
        scale: Float, window: Int, sinks: Option[Weight], cap: Option[Float]): Unit

  private[scallama] def attentionBatch(sequences: Seq[Sequence]): AttentionBatch =
    (q, k, v, out, layer, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap) =>
      attend(q, k, v, out, layer, sequences, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap)

  /** The weights of a layer of linear attention that are not matrix products. They are the taps
    * of the convolution (`mixedDim` rows of `kernel`), per value head the bias and the factor
    * of its decay, and the gain of the normalization of its output. That gain is shared across
    * heads for one update; it is `valueDim` wide for several updates.
    */
  final case class DeltaWeights(taps: Weight, decayBias: Weight, decayFactor: Weight, gain: Weight)

  /** A span of rows of a sequence in a pass. It also holds what the layers that are not
    * attention remember of the sequence up to it.
    */
  final case class Continued(memory: Memory, span: Span)

  /** Linear attention by the gated delta rule, for the rows of every span in `runs`, one after
    * the other. The spans follow each other in the pass.
    *
    * `mixed` holds queries, keys and values side by side (`mixedDim` per row). The convolution
    * mixes them with the rows before them, and they pass through SiLU. Queries and keys are
    * brought to length one per head. Every value head keeps a matrix `S` that maps keys to
    * values. For each row its log decay is `softplus(alpha + decayBias) · decayFactor`, clamped
    * to [`decayMin`, 0] when `decayMin` is negative. Decay once, then for each key-value pair
    * correct the matrix along the key by the fraction `sigmoid(beta)` of the error
    * `value − Sᵀ key`. Finally read `Sᵀ query / √headDim` into `valueDim` channels. Qwen gates
    * after per-head RMS normalization (SiLU, or sigmoid for `sigmoidGate`). With several
    * updates (NemoChonk), SiLU gating comes before normalization.
    *
    * `alpha` has `valueHeads` entries, and `beta` has that many per update. Keys, values and
    * `beta` each have all heads of one update together. The memory holds `S` and the last
    * inputs of the convolution for layer `slot` of its sequence, and is brought up to date.
    */
  def deltaNet(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, runs: Seq[Continued], slot: Int, weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit

  /** The short convolution of LFM, for the rows of every span in `runs`, one after the other.
    * `bcx` holds three vectors of `dim` per row: `b`, `c` and `x`. For each channel, the product
    * `b · x` of a row and the products of the `kernel − 1` rows before it are weighed by `taps`
    * and summed. `taps` has `dim` rows of `kernel`, with the last tap for the row itself. The
    * sum times `c` goes to `out` (`dim` per row). The memory of a span holds the last products
    * for layer `slot` of its sequence, and is brought up to date.
    *
    * A span that is not causal is read as a whole. The convolution is centred on each row, with
    * the middle tap on the row itself, nothing beyond the ends of the span, and the memory
    * plays no part.
    */
  def shortConv(bcx: Buf, runs: Seq[Continued], slot: Int, taps: Weight, dim: Int, kernel: Int, out: Buf): Unit

  /** Whether the backend has the operations on several residual streams below. */
  def hasStreams: Boolean = streamOps.nonEmpty
  /** Those operations, where the backend keeps them in a part of their own. */
  private[scallama] def streamOps: Option[StreamOps[Buf, Weight, Memory, KvCache]] = None
  private def onStreams = streamOps.getOrElse(throw UnsupportedOperationException(s"$name has no operations on several residual streams"))
  /** The operations of a looped model (Inkling 2), where the backend has them. */
  private[scallama] def loopOps: Option[LoopOps[Buf, Weight, Memory, KvCache, Experts]] = None
  /** Mamba uses the projection as scratch. Only the raw window and the matrix persist. Both are
    * at the same token boundary for every continued sequence.
    */
  private[scallama] def mamba(projected: Buf, runs: Seq[Continued], slot: Int, weights: MambaWeights[Weight],
      shape: MambaShape, eps: Float, out: Buf): Unit =
    throw UnsupportedOperationException(s"$name does not implement Mamba-2")

  /** `choice` is what is added to an expert's sigmoid gate value where a row chooses, as in `fusedExperts`. */
  private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, choice: TensorInfo, used: Int, routing: ExpertRouting): SquaredExperts[Buf, Weight] =
    throw UnsupportedOperationException(s"$name does not implement experts with a squared ReLU")

  private[scallama] def nemoOps: Option[NemoOps[Buf, Weight, Memory]] = None

  /** Pairs the normalized embedding of each row with each residual stream, one after the other.
    * All streams are normalized together. `first` offsets only the residuals.
    */
  private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int,
      size: StreamSize, eps: Float, out: Buf): Unit =
    onStreams.pair(x, streams, embedding, hidden, first, n, size, eps, out)

  /** Every row of `x` (`dim` wide), `count` times side by side, into `state`. */
  def spread(x: Buf, n: Int, size: StreamSize, state: Buf): Unit = onStreams.spread(x, n, size, state)

  /** Joins the streams of the first `n` rows of `state` into `mixed`, `dim` per row. Every
    * stream is normalized (root mean square, then `gain`). The product `down` of all of a row's
    * streams, divided by their number, goes through SiLU and `up` to a gate for every value.
    * The mean over the streams of normalized value times sigmoid of its gate is what a
    * sub-block reads. With `shares`, `into` receives one number per stream of a row: how much
    * of the sub-block's output the stream takes (`addToStreams`). That number is twice the
    * sigmoid of the product of `shares` with the normalized streams, divided by the number of
    * streams.
    */
  def mixStreams(state: Buf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[Weight], mixed: Buf, into: Buf): Unit =
    onStreams.mix(state, n, size, eps, mixer, mixed, into)

  /** Adds row `r` of `out` to every stream of row `r` of `state`, times the stream's share. */
  def addToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf): Unit = onStreams.add(state, n, size, out, shares)

  /** Like `addToStreams`, but it also adds one shared expert to the routed output. The expert
    * contributes its row times the sigmoid of the corresponding gate. Both `out` and `expert`
    * are scratch and may be overwritten.
    */
  private[scallama] def addSharedToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf, expert: Buf, gate: Buf): Unit =
    onStreams.addShared(state, n, size, out, shares, expert, gate)

  /** Adds hashed n-gram embeddings to the streams of the first `n` rows of `state`. `rows`
    * holds the embedding of each row, `dim` wide. The row's key for a stream and the stream, both
    * normalized, give a number `s` (their product over the root of `dim`). The stream is given
    * `value` times sigmoid of `sign(s) · √max(|s|, 1e-6)`. What all streams are given,
    * normalized, also goes through a convolution along the sequence, with one tap every
    * `dilation` rows. SiLU of that is added too. The memory of a span holds the last
    * `(kernel − 1) · dilation` normalized rows of its sequence and is brought up to date.
    */
  def ngramInput(state: Buf, rows: Buf, n: Int, runs: Seq[Continued], size: StreamSize, eps: Float, weights: NgramWeights[Weight], kernel: Int, dilation: Int): Unit =
    onStreams.ngrams(state, rows, n, runs.map(run => run.memory -> run.span), size, eps, weights, kernel, dilation)

  /** Whether attention can read only the blocks that an indexer chooses (the operations below). */
  def choosesBlocks: Boolean = streamOps.nonEmpty

  /** A view of the pooled index, with the open block in the sequence's recurrent history. Each
    * memory is released only by its owner.
    */
  private[scallama] def blockIndex(index: Memory, state: Memory): Memory = throw UnsupportedOperationException(s"$name cannot index a recurrent sequence")

  /** What `chooseBlocks` keeps of a span without choosing: the open block's raw keys and the key
    * of every block it completes. This is for a sequence whose rows all still read every block.
    */
  def keepBlockKeys(keys: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, eps: Float, turn: BlockTurn,
      places: Option[BlockPlaces] = None): Unit =
    onStreams.keep(keys, run.memory, run.span, slot, choice, keyGain, eps, turn, places)

  /** For each row of `run.span`, writes `choice.most` block IDs into `chosen` in position order,
    * padding with −1. This fixes the order of the attention reduction. `keys` holds a raw key
    * per row. `queries` holds `choice.heads` queries per row, which are normalized
    * (`queryGain`) and rotated by their positions here. The memory's layer `slot` keeps raw
    * keys until the block closes, and a key per complete block: the mean of its rows' raw keys,
    * normalized (`keyGain`) and rotated by the position of its first row. `places` gives
    * the positions where these differ from the place in the sequence on some axis (after an
    * image). The blocks that the span completes get their keys here. A block is complete, and
    * visible to a row, when its last row is not after that row. Its score is the sum over the
    * heads of the positive part of query · key. Of blocks that score alike, the earlier is
    * chosen.
    */
  def chooseBlocks(keys: Buf, queries: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, queryGain: Weight, eps: Float,
      turn: BlockTurn, chosen: Buf, places: Option[BlockPlaces] = None): Unit =
    onStreams.choose(keys, queries, run.memory, run.span, slot, choice, keyGain, queryGain, eps, turn, chosen, places)

  /** Runs `attention` for rows that read only the rows of their chosen blocks (`chooseBlocks`),
    * and the rows of their own block that is not complete, up to themselves. The cache holds
    * every position of the sequence in each layer.
    */
  def attendChosen(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: Buf,
      choice: BlockChoice, out: Buf): Unit =
    onStreams.attend(q, cache, layer, span, heads, kvHeads, headDim, scale, chosen, choice, out)

  private[scallama] def supportsHadamardBlock(block: Int): Boolean = block > 0 && Integer.bitCount(block) == 1

  /** For each of the `n` rows of `width` in `x`, multiplies it by `signs` where given and
    * transforms it block by block of `block` values (a power of two) by the Hadamard matrix of
    * that size over its root, into `out`. This is what a weight stored in that basis is
    * multiplied with. `out` may be `x`.
    */
  def hadamard(x: Buf, n: Int, width: Int, block: Int, signs: Option[Weight], out: Buf): Unit

  /** Copies the `count` values from `from` on of each of `n` rows of `width` in `src` to `dst`,
    * row after row.
    */
  def columns(src: Buf, n: Int, width: Int, from: Int, count: Int, dst: Buf): Unit

  /** `units` pairs of vectors of `width`, stored as first, second, first, second, to two buffers. */
  def unzip(pairs: Buf, units: Int, width: Int, first: Buf, second: Buf): Unit

  /** Every one of `units` vectors of `width` in `x` times the sigmoid of its entry in `gate`. */
  def gateBy(x: Buf, gate: Buf, units: Int, width: Int): Unit

  /** A spectrogram on a mel scale of the sound in `samples`. It has `frames` frames of `size`
    * samples, each `hop` samples after the one before. A frame is weighed sample by sample by
    * `window` and taken apart into the `size / 2 + 1` frequencies of its discrete Fourier
    * transform. The power of each frequency (or its root, by `loudness`) is summed up per band
    * with the band's weights in `filters` (`bands` rows, a weight per frequency). What
    * `loudness` makes of the sum goes to `out`: `bands` values per frame. A frame has at most
    * 1,024 samples.
    */
  def spectrogram(samples: Buf, frames: Int, hop: Int, size: Int, window: Weight, filters: Weight, bands: Int, loudness: Loudness, out: Buf): Unit

  /** A convolution along `n` rows of `width` in `x`, channel by channel, to `out` (which is not
    * `x`). Channel `c` of row `t` becomes the sum over the `kernel` taps `j` of
    * `taps(c · kernel + j)` times channel `c` of row `t + j − behind`, with nothing before the
    * first row and after the last. With `behind = kernel − 1`, a row is made of itself and the
    * rows before it. With half of that, it is made of the rows around it.
    */
  def rowConv(x: Buf, n: Int, width: Int, taps: Weight, kernel: Int, behind: Int, out: Buf): Unit

  /** Attention among `n` rows of `heads × headDim`, as sound encoders have it. Per head, key `j`
    * counts for the query of row `i` by
    * `scale · Σ gain · (q(i) · k(j) + toDistances(i) · distances(offset + i − j))`. The sum is
    * over the head's values, with `gain` (`headDim` wide) one where there is none. The scores,
    * bounded where `how` has a cap, become weights that add up to one over the rows in reach.
    * The values in `v` weighed by them go to `out`. `toDistances` is what a query meets
    * distances with, and it may be `q`. `distances` has a row of `heads × headDim` per
    * distance. A row reaches at most 1,024 rows.
    */
  def attendByDistance(q: Buf, toDistances: Buf, k: Buf, v: Buf, distances: Buf, n: Int, how: ByDistance, gain: Option[Weight], out: Buf): Unit

  /** Makes the queries of `span` ready for attention, in place. Every head vector is normalized
    * if `norm` is given, then rotated by its position and transformed into the basis of its
    * cached keys.
    */
  def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation): Unit =
    prepareQueries(q, span, heads, headDim, norm, eps, rotation, kvFormat == KvCacheType.Q8)

  /** A streamed layer takes its key format from the cache on the other backend. */
  private[scallama] def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation, packed: Boolean): Unit =
    norm.foreach(rmsNorm(q, _, span.n * heads, headDim, eps, q, first = span.row0 * heads))
    rope(q, span, heads, headDim, rotation.frequencies, rotation.pairing, rotation.positions)

  /** Only queries take the position-dependent factor. Keys share the normalization and rotation. */
  private[scallama] final def prepareScaledQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float,
      rotation: Rotation, temperature: Option[AttentionTemperature]): Unit =
    prepareQueries(q, span, heads, headDim, norm, eps, rotation)
    scaleQueries(q, span, heads * headDim, temperature, rotation.positions)

  private[scallama] final def prepareScaledQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float,
      rotation: Rotation, temperature: Option[AttentionTemperature], packed: Boolean): Unit =
    prepareQueries(q, span, heads, headDim, norm, eps, rotation, packed)
    scaleQueries(q, span, heads * headDim, temperature, rotation.positions)

  /** Stores the keys and values of `span` in `layer` of the cache. Keys are normalized if
    * `keyNorm` is given and rotated by position. Values are normalized if `valueNorm` is given.
    * `k` and `v` may be changed.
    */
  def storeKeysValues(
      cache: KvCache,
      layer: Int,
      span: Span,
      k: Buf,
      v: Buf,
      kvHeads: Int,
      headDim: Int,
      keyNorm: Option[Weight],
      valueNorm: Option[Weight],
      eps: Float,
      rotation: Rotation,
  ): Unit =
    prepareQueries(k, span, kvHeads, headDim, keyNorm, eps, rotation, kvFormat == KvCacheType.Q8)
    valueNorm.foreach(rmsNorm(v, _, span.n * kvHeads, headDim, eps, v, first = span.row0 * kvHeads))
    kvStore(cache, layer, span, k, v)
