package scallama.backend

import scallama.sumOf

/** The pages one sequence has out of its cache, per layer (docs/design.md, "Pages that come
  * back"). A page leaves into host memory once, keys and values as stored, and is written only
  * then: it never changes. An out page can come back into any slot of its layer's pool whose
  * page is out. The oldest page of the newest rows can enter the pool the same way (`pageDown`):
  * rows are copied, the pool is told (`KvPool.place`), nothing is computed anew.
  *
  * Every page of the pool, in it or out, has a fingerprint (`mark`), made as the pool is made
  * or as the page enters it and kept on the device of the cache. The queries of a pass score
  * every such page of a layer against its fingerprint (`score`, by the rule of `KvOut.shares`).
  * What those scores add up to since they were last read is read once between passes
  * (`scored`), and the sequence uses it to choose which pages are in the pool. `Q` is the
  * backend's buffer of queries.
  */
trait KvOut[C, Q] extends AutoCloseable:

  /** Writes the page in slot `slot` of pooled layer `layer`, by `cache`'s pool, to host
    * memory, keys and values as stored, and makes its fingerprint where it has none. A page
    * that is out already is not written again. The slot keeps its rows and may be written
    * over afterwards.
    */
  def pageOut(cache: C, layer: Int, slot: Int): Unit

  /** Copies the out page `page` of pooled layer `layer` back into `slot`, whose present page
    * must be out, and records it with `pool.place(layer, slot, page)`. The page stays out as
    * well: its host copy and fingerprint are kept.
    */
  def pageIn(cache: C, layer: Int, page: Int, slot: Int): Unit = pageIn(cache, layer, page, slot, kept)

  /** A slot below the new horizon has no future reader for a host copy. */
  private[scallama] def pageIn(cache: C, layer: Int, page: Int, slot: Int, discardBefore: Int): Unit

  /** Copies rows `row until row + KvPool.Rows` of pooled layer `layer` (rows behind the pool)
    * into `slot`, whose present page must be out, and records page `page` with
    * `pool.place(layer, slot, page)`. The fingerprint is made first where it has none
    * (`markRows`). So the oldest page of the newest rows enters the pool when the cache is
    * full.
    */
  def pageDown(cache: C, layer: Int, row: Int, slot: Int, page: Int): Unit

  /** Replaces slots below the proposed horizon when their pages cannot fit in host memory.
    * Block-budgeted stores must restore the original rows and mappings if a move down fails.
    */
  private[scallama] def discardSlots(cache: C, pool: KvPool, slots: Seq[(Int, Seq[Int])], firstPage: Int, horizon: Int): Unit =
    throw UnsupportedOperationException("discarding resident pages at a block limit")

  /** Makes the fingerprint of the page in slot `slot` of pooled layer `layer`, where it has
    * none: what a pool made in place does for each of its pages.
    */
  def mark(cache: C, layer: Int, slot: Int): Unit

  /** Makes the fingerprint of rows `row until row + KvPool.Rows` of pooled layer `layer` (rows
    * behind the pool) as page `page`, where it has none: what paging does for every page that
    * is to come down before any comes down, so a failure to make one (no device memory for
    * the fingerprints) leaves every slot and table as it was.
    */
  def markRows(cache: C, layer: Int, row: Int, page: Int): Unit

  /** The first page of `layer` that has never been marked. Letting pages go keeps this
    * absolute page number.
    */
  def marked(layer: Int): Int

  /** Scores the marked pages of layer `layer` for the queries in rows `row0 until row0 + rows`
    * of `q`, with attention's `scale`. Each row has `heads` heads of `headDim`; attention
    * takes them normed and rotated. Each page's share by `KvOut.shares` is added to what the
    * page has been given since `scored` was last read. A layer not pooled, or with no marked
    * page, is not scored. The marked pages are `0 until marked(layer)`; pages let go (below
    * `kept`) are not scored and are given nothing. `cap` is the soft cap of the model's
    * attention scores, where it has one: the estimate bends its scores as attention does.
    */
  def score(q: Q, layer: Int, row0: Int, rows: Int, heads: Int, kvHeads: Int, headDim: Int, scale: Float, cap: Option[Float] = None): Unit

  /** What `score` has given every marked page of every layer since this was last read, by
    * layer and page number, with an empty array for a layer that was not scored. None where
    * nothing was scored. Reading it starts the sums anew.
    */
  def scored(): Option[IArray[Array[Float]]]

  /** What `score` has given every marked page of layer `layer` since this layer's sums were
    * last read, by page number. None where the layer was not scored since. Reading it starts
    * that layer's sums anew and leaves the other layers' as they are. How a pass chooses a
    * layer's pages inside it, before the layer attends.
    */
  def scored(layer: Int): Option[Array[Float]]

  /** Lets every page numbered below `page` go, in every layer. Its host copy is given back, it
    * is no longer out and can never come back, and it is not scored again. How the horizon
    * past the trained length forgets (`model.SessionCache`). A page let go stays so.
    */
  def letGo(page: Int): Unit

  /** The first page that is not let go: 0 where none was. */
  def kept: Int

  /** Whether page `page` of layer `layer` is out. */
  def out(layer: Int, page: Int): Boolean

  /** The fingerprint of the marked page `page` of layer `layer`: `KvOut.Eighths` times the
    * layer's width, laid out as `KvOut.fingerprint` does.
    */
  def fingerprint(layer: Int, page: Int): Array[Float]

  /** Bytes of host memory the out pages take. */
  def hostBytes: Long

object KvOut:
  /** A range of rows whose queries score the pages together: `count` rows from `first`. */
  final case class ChosenRows(first: Int, count: Int)

  /** The eighths a page's fingerprint is made of. */
  val Eighths = 8

  /** The rows of a piece of a range whose queries score the pages together. A range of one
    * row, a token of an answer, scores after its attention, for the choice before the next
    * pass. A longer range, a prompt being read, scores before its attention, for the choice
    * inside the pass (`choosing`).
    */
  val Scored = 4

  /** The rows of a range that may score the pages for the choice inside a pass. This bounds
    * what scoring costs while a prompt is read, where every row would cost as much as a token
    * does (`research/context-paging.md`). A stated default, measured in step (5);
    * `SCALLAMA_PAGE_ROWS` sets another (a multiple of `Scored`, at least two pieces), for comparisons.
    */
  def choosingFrom(variable: Option[String]): Int =
    variable.flatMap(_.toIntOption).filter(n => n >= 2 * Scored && n % Scored == 0).getOrElse(ChoosingDefault)

  /** `Choosing` when `SCALLAMA_PAGE_ROWS` is not set, or is not a multiple of `Scored` with at least two pieces. */
  final val ChoosingDefault = 16

  val Choosing: Int = choosingFrom(sys.env.get("SCALLAMA_PAGE_ROWS"))

  /** Whether a range of `n` rows chooses its pages inside the pass, before each layer
    * attends. It holds for several rows, a prompt being read, and one row, an answer token,
    * where `SCALLAMA_PAGE_WRITE_NOW` is 1, for comparisons (the research note's "now" while
    * writing: a wait per layer and token). Otherwise a token scores after its attention, for
    * the choice before the next pass.
    */
  def inside(n: Int): Boolean = n > 1 || WritingNow

  private val WritingNow = sys.env.get("SCALLAMA_PAGE_WRITE_NOW").contains("1")

  /** The rows of an `n`-row range whose queries score the pages inside a pass, as pieces of
    * `first` and `count`: all rows as one piece when `n` is at most `Choosing`, else
    * `Choosing / Scored` pieces of `Scored` rows spread evenly from its first rows to its
    * last, since the chosen pages serve every row of the pass, not only its end.
    */
  def choosing(n: Int): Seq[ChosenRows] =
    require(n > 0, "a stretch has rows")
    if n <= Choosing then Seq(ChosenRows(0, n))
    else
      val pieces = Choosing / Scored
      (0 until pieces).map(i => ChosenRows((i.toLong * (n - Scored) / (pieces - 1)).toInt, Scored))

  /** The fingerprint of one page's keys: `keys` holds `KvPool.Rows * width` floats, row after
    * row, and the result holds `Eighths * width` floats, eighth after eighth: for each eighth
    * of the page (its `KvPool.Rows / Eighths` rows), the mean over those rows of each of the
    * `width` elements. The rows are summed in row order and the sum divided by their number.
    * The device makes its fingerprints the same way, so both agree to the bit.
    */
  def fingerprint(keys: Array[Float], width: Int): Array[Float] =
    require(keys.length == KvPool.Rows * width, "one page of keys for its fingerprint")
    val rows = KvPool.Rows / Eighths
    // Row after row, each element is added to its eighth's sum. Every sum takes its rows in
    // order, and the keys are read as they lie.
    val sums = new Array[Double](Eighths * width)
    scallama.loop(KvPool.Rows) { r =>
      val (to, from) = (r / rows * width, r * width)
      scallama.loop(width)(e => sums(to + e) += keys(from + e))
    }
    val mark = new Array[Float](sums.length)
    scallama.loop(sums.length)(i => mark(i) = (sums(i) / rows).toFloat)
    mark

  /** What each page is worth to the queries in `q`: `q` holds `rows` rows of `heads` heads of
    * `headDim`, row after row. For each row and head, it takes a softmax with `scale` over
    * the dot products of its query with every eighth's mean key of every page. `marks(page)`
    * is laid out as `fingerprint` lays it out for the head's key head: heads share a key head
    * in groups of `heads / kvHeads`, in order. Each page's share is summed over its eighths,
    * rows and heads. A page whose eighths hold `count` keys each is so estimated to draw
    * `count · exp(scale · q · mean)` of attention. Normalized over the pages alone, a query
    * that looks elsewhere spreads its share over all pages alike. A model that soft-caps its
    * attention scores at `cap` has each scaled product bent to `cap · tanh(s / cap)` here as
    * in attention. Shares are sums of exponentials; the cap does not keep their order,
    * though it keeps single scores in theirs. This is the rule of every backend, in double
    * precision here; the device's sums are in floats.
    */
  def shares(q: Array[Float], rows: Int, heads: Int, kvHeads: Int, headDim: Int, scale: Float, marks: IndexedSeq[Array[Float]], cap: Option[Float] = None): Array[Float] =
    require(rows >= 0 && heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && q.length >= rows * heads * headDim)
    val width = kvHeads * headDim
    require(marks.forall(_.length == Eighths * width), "a fingerprint of every page in the layer's width")
    val group = heads / kvHeads
    val worth = new Array[Double](marks.length)
    for row <- 0 until rows; head <- 0 until heads if marks.nonEmpty do
      val at = (row * heads + head) * headDim
      val key = head / group * headDim
      val logits = Array.tabulate(marks.length * Eighths) { i =>
        val scaled = (scallama.dot(q, at, marks(i / Eighths), i % Eighths * width + key, headDim) * scale).toDouble
        cap.fold(scaled)(bound => bound * Math.tanh(scaled / bound))
      }
      val most = logits.max
      val total = sumOf(logits.length)(i => Math.exp(logits(i) - most))
      scallama.loop(logits.length)(i => worth(i / Eighths) += Math.exp(logits(i) - most) / total)
    worth.map(_.toFloat)
