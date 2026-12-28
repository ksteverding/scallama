package scallama.model

import scallama.sampling.Sampler

/** One of the likeliest next tokens as a lens reads it. It holds the token's logit and its
  * probability over the whole vocabulary.
  */
final case class LensToken(id: Int, logit: Float, probability: Double)

/** What the lens read of the state after `layer` (counted from 0) at `position` of the prompt. */
final case class LensCell(layer: Int, position: Int, top: Seq[LensToken])

/** What the lens read: the prompt's tokens, a cell for every layer and position asked for,
  * ordered by layer and then by position, and the model's own likeliest tokens after the last
  * position.
  */
final case class LensReading(prompt: Seq[Int], cells: Seq[LensCell], output: Seq[LensToken])

/** The positions of the prompt the lens reads. */
enum LensPositions:
  case Last, All
  /** One position, counted from 0 over the prompt's tokens, including those of the chat template. */
  case At(position: Int)

/** The layers from `first` to `last`, both read, counted from 0. */
final case class LensLayers(first: Int, last: Int)

/** A state the lens reads: the one after `layer` at `row` of the pass. */
final case class LensTap(layer: Int, row: Int)

/** What the lens is asked for: the layers (all of them where not given), the positions, and how
  * many tokens to keep for each cell.
  */
final case class LensAsk(layers: Option[LensLayers] = None, positions: LensPositions = LensPositions.Last, top: Int = 5)

/** The logit lens (nostalgebraist, 2020; `research/jacobian-lens.md`): it sends the residual
  * stream after a layer through the model's final normalization and output projection as if it
  * were the final state. This shows what the model is likely to say next at that layer.
  *
  * The state is read during one ordinary pass ([[Transformer.lensPass]]). After the last layer
  * it is the final state, so the lens of the last layer is the model's own distribution.
  */
object Lens:
  /** The most host memory the states of one reading take. They are held until the pass has
    * ended. (1 GiB is every layer of a 14B model at 1,300 positions.)
    */
  val MostStateBytes: Long = 1L << 30

  /** Total LensToken entries retained across the cells and the model's own output. */
  private val MostEntries = 1L << 20

  private def capacity(config: ModelConfig, states: Long, k: Int): Either[String, Unit] =
    for
      _ <- Either.cond(k >= 1 && k <= config.vocabSize, (), s"top $k is not between 1 and the vocabulary's ${config.vocabSize}")
      _ <- Either.cond(states <= MostStateBytes / (config.dim.toLong * java.lang.Float.BYTES), (),
        s"$states states of ${config.dim} values are more than a reading holds (${MostStateBytes >> 20} MiB): ask for fewer layers (--layers) or one position")
      _ <- Either.cond(states + 1 <= MostEntries / k, (),
        s"a reading holds at most $MostEntries top tokens including the model output: reduce --top, layers or positions")
    yield ()

  /** Why the lens does not read a model, for the models it refuses. It reads decoders whose
    * next layer takes nothing but the state after the layer before it. For the others, the
    * reading has not been checked against the model's own output.
    */
  def refusal(config: ModelConfig): Option[String] =
    if !config.causal || config.pooling.isDefined then Some("it reads a text as a whole and puts out vectors, not tokens")
    else if config.decision.isDefined then Some("its answers come from a decision head, not from the vocabulary")
    else if config.memory.isDefined then Some("it has layers with a recurrent memory (linear attention or convolution), which the lens has not been checked on")
    else if config.perLayerInput.isDefined || config.attention.exists(_.borrowed.isDefined) then
      Some("its layers take inputs of their own besides the state of the layer before (per-layer embeddings, borrowed keys and values)")
    else None

  /** The layers and rows to read for a prompt of `length` tokens, one layer at a time, or why
    * the question does not fit the model.
    */
  def taps(config: ModelConfig, ask: LensAsk, length: Int): Either[String, IndexedSeq[LensTap]] =
    val LensLayers(first, last) = ask.layers.getOrElse(LensLayers(0, config.layers - 1))
    val rows = ask.positions match
      case LensPositions.Last         => Right(Seq(length - 1))
      case LensPositions.All          => Right(0 until length)
      case LensPositions.At(position) =>
        Either.cond(position >= 0 && position < length, Seq(position), s"position $position is not in the prompt, which has $length tokens (0 to ${length - 1})")
    for
      _ <- Either.cond(length > 0, (), "the prompt is empty: there is no position to read")
      _ <- Either.cond(first >= 0 && first <= last && last < config.layers, (), s"layers $first-$last are not in the model, which has ${config.layers} (0 to ${config.layers - 1})")
      at <- rows
      states = (last - first + 1).toLong * at.length
      _ <- capacity(config, states, ask.top)
    yield for l <- (first to last).toIndexedSeq; row <- at yield LensTap(l, row)

  /** Evaluates `inputs` from the beginning of `session` and reads `taps`. */
  def read(model: Transformer)(session: model.Session, inputs: Array[Input], taps: IndexedSeq[LensTap], k: Int): LensReading =
    capacity(model.config, taps.length, k).left.foreach(reason => throw IllegalArgumentException(reason))
    val (own, tops) = model.lensPass(session, inputs, taps)(top(_, k))
    val cells       = taps.lazyZip(tops).map((tap, top) => LensCell(tap.layer, tap.row, top))
    LensReading(inputs.toSeq.flatMap(_.fold(Option(_))((_, _) => None)), cells, top(own, k))

  /** The `k` likeliest tokens of `logits`. */
  def top(logits: Array[Float], k: Int): Seq[LensToken] =
    Sampler.topLogProbs(logits, k).map((id, logProb) => LensToken(id, logits(id), Math.exp(logProb)))
