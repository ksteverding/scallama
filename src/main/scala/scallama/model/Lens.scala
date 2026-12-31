package scallama.model

import scallama.runs
import scallama.backend.Backend
import scallama.sampling.Sampler
import scala.annotation.unroll

/** One of the likeliest next tokens as a lens reads it. It holds the token's logit, its
  * probability and its log probability over the whole vocabulary.
  */
final case class LensToken(id: Int, logit: Float, probability: Double, logProb: Double = Double.NaN)

/** What the lens read of the state after `layer` (counted from 0) at `position` of the prompt.
  * `outputRank` is given at the last position: the place, from 1, that the first token of the
  * reading's `output` has at this layer among the whole vocabulary.
  */
final case class LensCell(layer: Int, position: Int, top: Seq[LensToken], @unroll outputRank: Option[Int] = None)

/** What the lens read: the tokens it went over, a cell for every layer and position asked for,
  * ordered by layer and then by position, and the model's own likeliest tokens after the last
  * position. A reading of [[LensPositions.Generated]] has in `answer` the tokens that were chosen there.
  */
final case class LensReading(prompt: Seq[Int], cells: Seq[LensCell], output: Seq[LensToken], @unroll answer: Option[Seq[Int]] = None)

/** The positions a lens reads, counted from 0 over the prompt's tokens, including those of the chat template. */
enum LensPositions:
  case Last, All
  /** The last `count`, or all of a shorter prompt. */
  case Latest(count: Int)
  /** These, each named once. */
  case Selected(positions: Seq[Int])
  /** Those at which the tokens of the answer were chosen. The first is the last position of the prompt. */
  case Generated

object LensPositions:
  /** Reads `last`, `last:200`, `all` or `7`, as the command line and the server take them. */
  def parse(text: String): Option[LensPositions] = text match
    case "last"         => Some(Last)
    case "all"          => Some(All)
    case s"last:$count" => count.toIntOption.filter(_ >= 1).map(Latest(_))
    case _              => text.toIntOption.filter(_ >= 0).map(position => Selected(Seq(position)))

/** The layers a lens reads, counted from 0. */
enum LensLayers:
  /** From `first` to `last`, both read. */
  case Range(first: Int, last: Int)
  /** The first layer, and from there every `step`-th. */
  case Every(step: Int)
  /** These, each named once. */
  case Selected(layers: Seq[Int])

object LensLayers:
  def apply(first: Int, last: Int): LensLayers = Range(first, last)

  /** Reads `8`, `8-12` or `every:4`, as the command line and the server take them. */
  def parse(text: String): Option[LensLayers] = text match
    case s"every:$step" => step.toIntOption.filter(_ >= 1).map(Every(_))
    case _              => text.split("-", 3).toList.map(_.toIntOption) match
      case List(Some(only)) if only >= 0                                => Some(Range(only, only))
      case List(Some(first), Some(last)) if first >= 0 && first <= last => Some(Range(first, last))
      case _                                                            => None

/** A state the lens reads: the one after `layer` at `row` of the pass. */
final case class LensTap(layer: Int, row: Int)

/** A reading, ready to run: what the model reads, the states to tap (one at least), how many tokens a
  * cell keeps, which tokens may be among them (all without `keep`), and the matrices of a Jacobian lens.
  */
private[scallama] final case class LensPlan(inputs: Array[Input], taps: IndexedSeq[LensTap], top: Int,
    keep: Option[Int => Boolean] = None, matrices: Option[JacobianLens] = None)

/** What a lens is asked for: the layers (all of them where not given), the positions, how many
  * tokens to keep for each cell, and whether to leave out punctuation and special tokens. With
  * `matrices` it is the Jacobian lens of that file, whose layers end at its target layer.
  */
final case class LensAsk(layers: Option[LensLayers] = None, positions: LensPositions = LensPositions.Last, top: Int = 5,
    maskPunctuation: Boolean = false, matrices: Option[JacobianLens] = None)

/** The logit lens (nostalgebraist, 2020; `research/jacobian-lens.md`): it sends the residual
  * stream after a layer through the model's final normalization and output projection as if it
  * were the final state. This shows what the model is likely to say next at that layer.
  *
  * The state is read during ordinary passes ([[Transformer.lensPass]]). After the last layer
  * it is the final state, so the lens of the last layer is the model's own distribution.
  */
object Lens:
  /** The most host memory for the states of one pass, which are held until it has ended. A larger
    * reading goes over several passes. 1 GiB is every layer of a 14B model at 1,300 positions. A small
    * heap gives an eighth of itself, so that the answers beside the reading keep their room.
    */
  private val MostStateBytes: Long = (1L << 30).min(Runtime.getRuntime.maxMemory / 8)

  /** Total LensToken entries retained across the cells and the model's own output. */
  private val MostEntries = 1L << 20

  private def capacity(config: ModelConfig, cells: Long, k: Int): Either[String, Unit] =
    for
      _ <- Either.cond(k >= 1 && k <= config.vocabSize, (), s"top $k is not between 1 and the vocabulary's ${config.vocabSize}")
      _ <- Either.cond(cells + 1 <= MostEntries / k, (),
        s"a reading holds at most $MostEntries top tokens including the model output: reduce --top, layers or positions")
    yield ()

  /** A lens needs a causal decoder that predicts the next token. */
  def refusal(config: ModelConfig): Option[String] =
    if config.decision.isDefined then Some("this decision model scores choices")
    else if config.pooling.isDefined then Some("this model produces embedding vectors")
    else if !config.causal then Some("this model is not causal and can see later tokens")
    else None

  /** The same for the lens of an ask: a Jacobian lens (`matrices`) reads fewer models. */
  private[scallama] def refusal(config: ModelConfig, matrices: Option[JacobianLens]): Option[String] =
    refusal(config).orElse(matrices.flatMap(_ => JacobianLens.refusal(config)))

  /** Why one pass of `rows` inputs cannot read `taps`. */
  private[model] def unfit(model: Transformer, rows: Int, taps: Seq[LensTap]): Option[String] =
    refusal(model.config)
      .orElse(Option.unless(rows > 0 && rows <= model.maxPass)(s"a pass has 1 to ${model.maxPass} inputs, not $rows"))
      .orElse(Option.unless(inside(model.config, rows, taps))("a lens tap is outside the model or prompt"))

  private def inside(config: ModelConfig, rows: Int, taps: Seq[LensTap]): Boolean =
    taps.forall(tap => tap.layer >= 0 && tap.layer < config.layers && tap.row >= 0 && tap.row < rows)

  private def contiguous(sorted: IndexedSeq[Int], limit: Int): Seq[(Int, Int)] =
    sorted.indices.map(i => sorted(i) - i).runs.flatMap { run =>
      val start = sorted(run.from)
      val count = run.until - run.from
      (0 until count by limit).map(offset => (start + offset, limit.min(count - offset)))
    }

  /** Copies the states tapped at layer `l` into `states`. On the last layer, or on a model
    * with one residual stream, `x` already holds every row. On intermediate layers of a model
    * with several residual streams (Qwen4, NemoChonk), the model's output mixer joins each
    * contiguous run of tapped rows without changing the streams.
    */
  private[model] def readLayer[B <: Backend & Singleton](stack: Layers[B], x: stack.backend.Buf, l: Int, lastLayer: Int,
      dim: Int, maxBatch: Int, taps: IndexedSeq[LensTap], states: IndexedSeq[Array[Float]]): Unit =
    val at = taps.indices.filter(taps(_).layer == l)
    if at.nonEmpty then
      val mix: Option[(Int, Int) => stack.backend.Buf] =
        if l == lastLayer then None
        else stack.streams.map(s => (first: Int, count: Int) => s.mixOutput(first, count))
          .orElse(stack.nano.map(n => (first: Int, count: Int) => n.mixOutput(first, count)))
      mix match
        case None =>
          for i <- at do stack.backend.read(x, taps(i).row * dim, states(i))
        case Some(join) =>
          val byRow = at.groupBy(taps(_).row)
          for (first, count) <- contiguous(byRow.keys.toIndexedSeq.sorted, maxBatch) do
            val joined = join(first, count)
            for offset <- 0 until count; i <- byRow(first + offset) do
              stack.backend.read(joined, offset * dim, states(i))

  /** How many states of `layer` go through the output projection together. A batched product can
    * round differently, so final states go one at a time, just as the model predicts the next token.
    */
  private def together(layer: Int, last: Int): Int = if layer == last then 1 else Transformer.MaxLogitRows

  /** The taps, by their index, that are projected together. */
  private[model] def groups(taps: IndexedSeq[LensTap], last: Int): Iterator[IndexedSeq[Int]] =
    taps.map(_.layer).runs.iterator.flatMap(layer => (layer.from until layer.until).grouped(together(layer.value, last)))

  /** How many output projections it takes to read `rows` positions at each of `layers`. */
  private[scallama] def projections(config: ModelConfig, layers: Seq[Int], rows: Int): Int =
    layers.map(layer => Math.ceilDiv(rows, together(layer, config.layers - 1))).sum

  /** The layers that `ask` names, in order. */
  private[scallama] def layers(config: ModelConfig, ask: LensAsk): Either[String, IndexedSeq[Int]] = ask.layers match
    case None                                => Right(0 to ask.matrices.fold(config.layers - 1)(_.targetLayer))
    case Some(LensLayers.Every(step))        => Either.cond(step >= 1, 0 until config.layers by step, s"the step from layer to layer is at least 1, not $step")
    case Some(LensLayers.Selected(named))    => within("layer", named, config.layers, "the model")
    case Some(LensLayers.Range(first, last)) =>
      Either.cond(first >= 0 && first <= last && last < config.layers, first to last,
        s"layers $first-$last are not in the model, which has ${config.layers} (0 to ${config.layers - 1})")

  /** The layers and the rows to read for a prompt of `prompt` tokens, with `after` more of its answer
    * behind them, or why the question does not fit the model.
    */
  private def grid(config: ModelConfig, ask: LensAsk, prompt: Int, after: Int): Either[String, (IndexedSeq[Int], IndexedSeq[Int])] =
    val length = prompt + after
    def rows: Either[String, IndexedSeq[Int]] = ask.positions match
      case LensPositions.Last            => Right(IndexedSeq(length - 1))
      case LensPositions.Latest(count)   => Either.cond(count >= 1, (length - count).max(0) until length, s"the last $count positions are none")
      case LensPositions.All             => Right(0 until length)
      case LensPositions.Generated       => Right(prompt - 1 until length)
      case LensPositions.Selected(named) => within("position", named, length, "the prompt")
    for
      _      <- Either.cond(prompt > 0, (), "the prompt is empty: there is no position to read")
      chosen <- layers(config, ask)
      _      <- ask.matrices.fold(Right(()))(_.reads(config, chosen))
      at     <- rows
      _      <- capacity(config, chosen.length.toLong * at.length, ask.top)
    yield (chosen, at)

  private def crossed(layers: IndexedSeq[Int], rows: IndexedSeq[Int]): IndexedSeq[LensTap] =
    for layer <- layers; row <- rows yield LensTap(layer, row)

  /** The states to read for a prompt of `prompt` tokens, with `after` more of its answer behind them, one
    * layer at a time, or why the question does not fit the model.
    */
  def taps(config: ModelConfig, ask: LensAsk, prompt: Int, after: Int = 0): Either[String, IndexedSeq[LensTap]] =
    grid(config, ask, prompt, after).map(crossed(_, _))

  /** The `named` ones in order, if there are any, none is named twice and all are among the first `count`. */
  private def within(kind: String, named: Seq[Int], count: Int, whole: String): Either[String, IndexedSeq[Int]] =
    for
      _ <- Either.cond(named.nonEmpty, (), s"no $kind is named")
      _ <- Either.cond(named.length <= count, (), s"${named.length} ${kind}s are named, more than the $count of $whole")
      _ <- named.diff(named.distinct).headOption.map(twice => s"$kind $twice is named twice").toLeft(())
      _ <- named.find(i => i < 0 || i >= count).map(i => s"$kind $i is not in $whole, which has $count ${kind}s (0 to ${count - 1})").toLeft(())
    yield named.toIndexedSeq.sorted

  /** The reading for `ask` over `prompt` and what was generated `after` it. Beside an answer it may take
    * `most` output projections ([[projections]]).
    */
  private[scallama] def plan(config: ModelConfig, ask: LensAsk, prompt: Array[Input], after: Seq[Int], most: Int): Either[String, LensPlan] =
    for
      (layers, rows) <- grid(config, ask, prompt.length, after.length)
      needed          = projections(config, layers, rows.length)
      _              <- Either.cond(needed <= most, (),
                          s"a lens over ${layers.length} layers and ${rows.length} positions takes $needed output projections, and beside an answer it may take $most: ask for fewer positions or layers")
    yield LensPlan(prompt ++ Input.tokens(after.toArray), crossed(layers, rows), ask.top, matrices = ask.matrices)

  /** Evaluates the inputs of `plan` and reads its taps. `session` can hold the first inputs already. Of
    * them, those before the first tap are not evaluated again. A session that has dropped rows to go on
    * past its context begins anew, because a reading is one of the whole prompt. From the first tap on,
    * each pass has as many rows as leave states of at most `held` bytes.
    */
  private[scallama] def read(model: Transformer)(session: model.Session, plan: LensPlan, held: Long = MostStateBytes): LensReading =
    fits(model.config, plan).left.foreach(reason => throw IllegalArgumentException(reason))
    val first = plan.taps.map(_.row).min
    def whole = session.cutAway == 0 && session.pool.isEmpty
    val kept  = session.truncate(if whole then first else 0)
    // Where the cache cannot grow for the rest, this makes room by dropping rows.
    session.overflow(plan.inputs.length - kept).foreach(throw _)
    if !whole then throw ContextOverflow(plan.inputs.length, session.reservedPositions)
    if kept < first then session.eval(plan.inputs.slice(kept, first)): Unit
    val rowBytes = plan.taps.map(_.layer).distinct.length * model.config.dim * java.lang.Float.BYTES.toLong
    val rows     = (held / rowBytes).max(1).min(model.maxPass).toInt
    val last     = plan.inputs.length - 1
    def select(logits: Array[Float]) = plan.keep.fold(top(logits, plan.top))(top(logits, plan.top, _))
    val (out, cells) = (first to last by rows).foldLeft((Array.emptyFloatArray, Vector.empty[LensCell])) { case ((_, before), from) =>
      val inputs = plan.inputs.slice(from, from + rows)
      val taps   = plan.taps.collect { case LensTap(layer, row) if row >= from && row < from + rows => LensTap(layer, row - from) }
      val (own, read) = model.lensPass(session, inputs, taps, plan.matrices) { (own, tap, logits) =>
        val position = from + tap.row
        LensCell(tap.layer, position, select(logits), Option.when(position == last)(select(own)).flatMap(_.headOption).map(token => rank(logits, token.id)))
      }
      (own, before ++ read)
    }
    LensReading(plan.inputs.toSeq.flatMap(_.fold(Option(_))((_, _) => None)), cells.sortBy(cell => (cell.layer, cell.position)), select(out))

  private def fits(config: ModelConfig, plan: LensPlan): Either[String, Unit] =
    for
      _ <- refusal(config, plan.matrices).toLeft(())
      _ <- capacity(config, plan.taps.length, plan.top)
      _ <- Either.cond(plan.taps.nonEmpty && inside(config, plan.inputs.length, plan.taps), (), "a lens tap is outside the model or prompt")
      _ <- plan.matrices.fold(Right(()))(_.reads(config, plan.taps.map(_.layer)))
    yield ()

  /** The place of `token` by its logit, from 1. Of equal ones the lower ID comes first, as in `top`. */
  private def rank(logits: Array[Float], token: Int): Int =
    1 + logits.indices.count(i => logits(i) > logits(token) || logits(i) == logits(token) && i < token)

  /** The `k` likeliest tokens of `logits`. */
  def top(logits: Array[Float], k: Int): Seq[LensToken] =
    Sampler.topLogProbs(logits, k).map((id, logProb) => LensToken(id, logits(id), Math.exp(logProb), logProb))

  /** The `k` likeliest tokens of `logits` accepted by `keep`, keeping unmasked full-vocabulary probabilities. */
  def top(logits: Array[Float], k: Int, keep: Int => Boolean): Seq[LensToken] =
    Sampler.topLogProbs(logits, k, keep).map((id, logProb) => LensToken(id, logits(id), Math.exp(logProb), logProb))
