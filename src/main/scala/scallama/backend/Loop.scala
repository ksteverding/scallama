package scallama.backend

/** One vector per row in a buffer whose rows hold several vectors side by side. Each row has
  * `stride` values, and the vector starts at `at`.
  */
final case class Within[B](rows: B, stride: Int, at: Int)

/** The gate between two passes of a loop. `down` takes what a row is and what the pass before
  * tells it, both normalized and side by side, and turns them into a few numbers. `gain` and
  * `forget` turn those numbers into a factor for every value of each input.
  */
final case class LoopGate[W](down: W, gain: W, forget: W)

/** The factor by which the scores of a layer that reads every position grow with the position:
  * `1 + alpha · ln(max(1, (position + 1) / floor))`.
  */
final case class LogScale(floor: Int, alpha: Float):
  def at(position: Int): Float = (1.0 + alpha.toDouble * Math.log(Math.max(1.0, (position + 1).toDouble / floor))).toFloat

/** The attention of a layer of a looped model (Inkling 2).
  *
  * @param relative how many numbers a head computes from a row to weight a distance with
  * @param extent   the distances that have weights, starting at 0; a key further back has none
  * @param window   how many positions back a row reads, including its own position
  * @param growth   the factor applied to a row's scores, where the layer has one
  */
final case class RelativeHeads(heads: Int, kvHeads: Int, headDim: Int, relative: Int, extent: Int, window: Int, growth: Option[LogScale]):
  require(heads > 0 && kvHeads > 0 && heads % kvHeads == 0 && headDim > 0 && relative > 0 && extent > 0 && window > 0, s"unusable heads: $this")

object RelativeHeads:
  /** Values a card keeps for this attention, in addition to a batch's scratch and whatever the
    * batch size. When there are few rows, the attention cuts the positions they read into slices
    * and sums them separately. This keeps one row from leaving most of the card idle. This value
    * is the room those sums take. The load plan includes it (`DeviceNeeds`), and no launch takes
    * more slices than fit.
    */
  val SlicedValues: Long = 2L << 20

/** Taps a row makes for itself: for every key head of `headDim` channels, one value for each tap. */
final case class OwnTaps[B](values: B, headDim: Int)

/** Parameters of `LoopOps.prepareQkv`. That call clips queries and relative inputs, convolves
  * and clips keys, convolves and normalizes values, and stores keys and values in each
  * sequence's cache.
  */
final case class LoopQkv[W](
    heads: Int, kvHeads: Int, headDim: Int, relative: Int, kernel: Int,
    qClip: W, relativeClip: W, qkThreshold: Float, relativeThreshold: Float,
    kTaps: W, vTaps: W, normEps: Float,
)

/** What a layer call that listens reads from the pass before and gates into its inputs. */
final case class LoopHeard[B, W](
    blocks: Within[B], count: Int, end: Within[B], queries: W, gates: IndexedSeq[LoopGate[W]], messages: IndexedSeq[B],
)

/** One control gate and message applied to an input before normalization. */
final case class LoopControl[B, W](message: B, gate: LoopGate[W])

/** A backend's operations for a looped model (Inkling 2). The backend keeps them in a part of
  * their own (`Backend.loopOps`). They work on buffers `B`, weights `W`, the memories `M` of
  * sequences, their caches `K` and their experts `E`. Operations act on the first `n` rows of a
  * buffer unless a span says which rows.
  */
private[scallama] trait LoopOps[B, W, M, K, E]:
  /** The most saved states that `mix` reads. */
  def mostBlocks: Int = Int.MaxValue

  /** Attention over depth. A row reads `count` saved states (`blocks`, the oldest first, each
    * `dim` wide, side by side) and what it is now (`cur`). Each is divided by its root mean
    * square, with 1e-6 under the root. For every row of `queries` (`dim` wide), the states
    * score `state · query / √dim`. The scores go through a softmax. The sum of the states,
    * weighted by their shares, goes to the buffer of `outs` that belongs to the query.
    */
  def mix(blocks: Within[B], count: Int, cur: Within[B], n: Int, dim: Int, queries: W, outs: Seq[B]): Unit

  /** Copies a vector of `dim` values of each of `n` rows out of `from` and into `to`. The
    * vector is a state that is saved, or one that is taken up again.
    */
  def move(from: Within[B], to: Within[B], n: Int, dim: Int): Unit

  /** The gate between passes: `out = (1 − tanh f) · cur + tanh g · message`. `g` and `f` are
    * `gate.gain` and `gate.forget` applied to the output of `gate.down` on both inputs. The
    * inputs are normalized as in `mix` and placed side by side, `cur` first. `out` may be `cur`.
    */
  def control(cur: B, message: B, n: Int, dim: Int, gate: LoopGate[W], out: B): Unit

  /** Several gates between passes applied together. Inputs may alias outputs, so every gate
    * reads its input before any output overwrites it. `messages` are disjoint from `outs`.
    */
  def controls(curs: IndexedSeq[B], messages: IndexedSeq[B], n: Int, dim: Int, gates: IndexedSeq[LoopGate[W]], outs: IndexedSeq[B]): Unit =
    for j <- gates.indices.reverse do control(curs(j), messages(j), n, dim, gates(j), outs(j))

  /** Shortens every one of a row's `heads` vectors of `width` to length `threshold` if it is
    * longer. Where `scale` is given, each vector is multiplied value by value by its row of
    * `scale` first (`heads × width`). The work is in place.
    */
  def clip(x: B, n: Int, heads: Int, width: Int, scale: Option[W], threshold: Float): Unit

  /** A causal convolution along each segment, channel by channel. A row of `out` is the row of
    * `x`, plus `taps` over that row and the `kernel − 1` rows before it, plus, with `own`, the
    * row's own taps for its head over the same rows. `taps` is `channels × kernel`, and its
    * last tap is for the row itself. With `own`, the first own tap is for the row itself. All
    * of this is multiplied by `1 / √(kernel + 1)`, or by `1 / √(2·kernel + 1)` with `own`. The
    * memory of a segment holds the last `kernel − 1` rows of layer `slot` of its sequence for
    * the channels from `offset` on, oldest first for each channel. The convolution brings the
    * memory up to date. `out` is another buffer than `x`.
    */
  def convolve(x: B, runs: Seq[(M, Span)], slot: Int, offset: Int, channels: Int, taps: W, kernel: Int, own: Option[OwnTaps[B]], out: B): Unit

  /** Clips `q` and `relative`. Convolves `k` (with optional `keyOwn`) and clips keys. Convolves
    * `v` (with optional `valueOwn`) and normalizes value heads to unit root mean square. Stores
    * keys and values into `caches` at `slot`. Returns false when the backend leaves the caller
    * to run the separate steps.
    */
  def prepareQkv(
      q: B, relative: B, k: B, v: B, n: Int, shape: LoopQkv[W],
      keyOwn: Option[OwnTaps[B]], valueOwn: Option[OwnTaps[B]],
      slot: Int, caches: Seq[(K, Span)], memories: Seq[(M, Span)],
  ): Boolean = false

  /** A causal convolution without own taps, fused with the residual update. Where `saveTo` is
    * defined, it copies `residual` into `saveTo` and replaces `residual` with the convolved
    * output. Otherwise it adds the convolved output to `residual` in place. Returns false when
    * the backend leaves the caller to run the separate steps.
    */
  def convolveResidual(
      x: B, runs: Seq[(M, Span)], slot: Int, offset: Int, channels: Int, taps: W, kernel: Int,
      residual: B, saveTo: Option[Within[B]],
  ): Boolean = false

  /** Multiplies `x`, gated by `sigmoid(gate)`, by `weight` into `out`. Where the product takes
    * quantized inputs, it does the gating and multiplication in one quantization step. Returns
    * false when the backend leaves the caller to gate and multiply apart.
    */
  def gateMatmul(x: B, gate: B, n: Int, dim: Int, weight: W, out: B): Boolean = false

  /** Performs the three moves at a pass boundary of a loop together: `heard -> heardFirst`,
    * `cur -> heardEnd`, and `restart -> cur`. It reads every source element before writing any
    * destination, so `cur` may be both read and overwritten.
    */
  def moveThree(f0: Within[B], t0: Within[B], f1: Within[B], t1: Within[B], f2: Within[B], t2: Within[B], n: Int, dim: Int): Unit =
    move(f0, t0, n, dim)
    move(f1, t1, n, dim)
    move(f2, t2, n, dim)

  /** Enters the attention block of a layer call. It mixes saved blocks (and optional messages
    * from the pass before), applies pass-control gates where the layer listens, normalizes,
    * and multiplies each input group with its projections. Returns false when the backend
    * leaves the caller to run the separate steps.
    */
  def enterProject(
      blocks: Within[B], count: Int, cur: Within[B], n: Int, dim: Int, eps: Float,
      inputQueries: Option[W], gains: IndexedSeq[W], inputs: IndexedSeq[B],
      heard: Option[LoopHeard[B, W]], groups: IndexedSeq[Seq[(W, B)]],
  ): Boolean = false

  /** Runs the feed-forward block of a layer call. It mixes saved blocks, optionally gates with
    * `control`, normalizes with `gain`, and computes the routed experts into `out`. Returns
    * false when the backend leaves the caller to run the separate steps.
    */
  def feedForward(
      blocks: Within[B], count: Int, cur: Within[B], n: Int, dim: Int, eps: Float,
      query: W, gain: W, fed: B, control: Option[LoopControl[B, W]],
      router: W, experts: E, used: Int, activation: Activation, routing: ExpertRouting, out: B,
  ): Boolean = false

  /** Attention over the keys and values that `layer` has stored for the sequence of each
    * segment, including the rows of that segment. For head `h`, a key `d` positions before a row scores
    * `growth · (q · k / √headDim + bias(d) · r) − sink`. Here `r` is the head's part of
    * `relative`. `bias` (`extent × relative`) has a row per distance, and a key further back
    * than `extent` has none. `sink` is the head's number in `sinks`. The softmax has one more
    * score, zero, which reads nothing. A row reads the `window` positions up to and including
    * its own.
    */
  def attend(q: B, relative: B, sinks: B, runs: Seq[(K, Span)], layer: Int, shape: RelativeHeads, bias: W, out: B): Unit
