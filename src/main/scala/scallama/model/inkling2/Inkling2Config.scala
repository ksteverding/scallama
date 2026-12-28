package scallama.model.inkling2

import scallama.backend.Activation
import scallama.gguf.{GgufFile, MetaReader}
import scallama.model.Architecture

/** The settings that a file of the `inkling2_loop` family gives beyond what every model gives:
  * how its loop runs some of its layers several times, which of its layers see only a window,
  * how its relative-position bias and its gates are shaped, and how wide its experts are. The
  * engine's pass (`scallama.model.Loop`) and the reference pass of this package read it.
  */
final case class Inkling2Config(
    nEmbd: Int,
    nHead: Int,
    nHeadKv: Int,
    headDim: Int,
    nLayer: Int,
    coreStart: Int,
    coreEnd: Int,
    nPasses: Int,
    gateRank: Int,
    isSwa: IArray[Boolean],
    slidingWindow: Int,
    nConv: Int,
    nRelative: Int,
    nRelativeExtent: Int,
    qkClip: Float,
    relativeClip: Float,
    logScaleFloor: Int,
    logScaleAlpha: Float,
    rmsEps: Float,
    situBeta: Float,
    situLinearBeta: Float,
    nExpert: Int,
    /** How many experts each layer routes to. There is one entry for each physical layer,
      * because a file may give each layer its own count.
      */
    nExpertUsed: IArray[Int],
    /** The width of each layer's experts. There is one entry for each physical layer,
      * because a file may give each layer its own width.
      */
    nFfExp: IArray[Int],
    expertWeightsScale: Float,
    finalSoftcap: Float,
    attnResBlockSize: Int,
    vocabPadded: Int,
    vocabUnpadded: Int,
    varying: Boolean,
):
  /** A sequence keeps this many key-and-value cache slots: one for every visit of every layer.
    * Each core layer gets one slot for each pass.
    */
  def slotCount: Int = nLayer + (nPasses - 1) * (coreEnd - coreStart)

  /** The physical layer whose weights a cache slot runs. A slot of the first pass runs the layer
    * with the slot's number. A slot of a later pass runs the core layer that it visits.
    */
  def layerPhys(slot: Int): Int = if slot < nLayer then slot else coreStart + (slot - nLayer) % (coreEnd - coreStart)

  /** The layer whose weights the engine's visit `visit` runs. The engine counts visits in the
    * order they run: the layers before the loop, the loop's layers once for each pass, then the
    * layers after the loop.
    */
  def layerOf(visit: Int): Int =
    val span = coreEnd - coreStart
    if visit < coreStart then visit else if visit < coreStart + nPasses * span then coreStart + (visit - coreStart) % span else visit - (nPasses - 1) * span

  /** How many positions back the engine's visit `visit` reads, counting its own position:
    * all of them where its layer has no window.
    */
  def windowOf(visit: Int): Int = if isSwa(layerOf(visit)) then slidingWindow else Int.MaxValue

  /** Channels of the state that a cache slot's convolutions read and write. First come the keys
    * and the values of its layer. Then come the output of the attention and the output of the
    * feed-forward part, each `nEmbd` wide.
    */
  def nSconvChannels: Int = Math.multiplyExact(2, Math.addExact(Math.multiplyExact(nHeadKv, headDim), nEmbd))

  /** The gate of the family's experts, with the two bounds the file gives it. */
  def activation: Activation.Situ = new Activation.Situ(situBeta, situLinearBeta)

object Inkling2Config:
  // Supported lengths of the short convolution, chosen, not measured.
  private inline val MinTaps = 2
  private inline val MaxTaps = 64
  /** Reads the shape from `gguf`, reporting a wrong family or a missing or invalid setting. */
  def fromGguf(gguf: GgufFile): Either[String, Inkling2Config] =
    /** A setting of the family, which the file prefixes with its name. */
    def required[A: MetaReader](name: String): Either[String, A] = gguf.get[A](s"inkling2_loop.$name").toRight(s"the file does not say inkling2_loop.$name")
    /** A setting the file may leave out, for which the family has a default. */
    def optional[A: MetaReader](name: String): Option[A] = gguf.get[A](s"inkling2_loop.$name")

    def positiveInt(name: String): Either[String, Int] =
      required[Int](name).flatMap(value => Either.cond(value > 0, value, s"$name must be positive"))

    def positiveFloat(name: String): Either[String, Float] =
      required[Float](name).flatMap(value => Either.cond(value.isFinite && value > 0, value, s"$name must be finite and positive"))

    /** A setting that is one number for all layers, or a list with one entry per block. */
    def perLayer(name: String, nLayer: Int): Either[String, IArray[Int]] =
      optional[Int](name).map(IArray.fill(nLayer)(_))
        .orElse(optional[IArray[Int]](name).filter(_.length >= nLayer).map(_.take(nLayer)))
        .toRight(s"the file does not say inkling2_loop.$name for every layer")

    /** A count the file gives once, or once for every layer and the same for all of them. */
    def uniform(name: String): Either[String, Int] =
      optional[Int](name).orElse(optional[IArray[Int]](name).filter(counts => counts.nonEmpty && counts.forall(_ == counts.head)).map(_.head))
        .toRight(s"the file does not say one inkling2_loop.$name for all its layers")
    for
      family           <- gguf.get[String]("general.architecture").toRight("the file does not say what family of model it is (general.architecture)")
      _                <- Either.cond(family == Architecture.Inkling2Loop.id, (), s"this is a $family model, not an inkling2_loop one")
      nEmbd            <- positiveInt("embedding_length")
      nHead            <- uniform("attention.head_count")
      _                <- Either.cond(nHead > 0, (), "the file says the model has no heads")
      // The heads need not add up to the model's width: the real file has 24 of 128 for a width of 2304.
      headDim           = optional[Int]("attention.key_length").getOrElse(nEmbd / nHead)
      _                <- Either.cond(headDim > 0, (), "the heads of the model are empty")
      nHeadKv          <- uniform("attention.head_count_kv")
      _                <- Either.cond(nHeadKv > 0 && nHead % nHeadKv == 0, (), "the key/value heads of the model are empty, or do not divide its heads")
      nLayer           <- required[Int]("block_count")
      pattern          <- required[IArray[Int]]("attention.sliding_window_pattern")
      _                <- Either.cond(pattern.length == nLayer, (), "the file does not say for every layer whether it sees only a window")
      slidingWindow    <- required[Int]("attention.sliding_window")
      _                <- Either.cond(slidingWindow > 0 || pattern.forall(_ == 0), (), "a windowed layer needs a positive attention.sliding_window")
      nConv            <- required[Int]("shortconv.l_cache")
      _                <- Either.cond(MinTaps <= nConv && nConv <= MaxTaps, (), s"shortconv.l_cache must be between $MinTaps and $MaxTaps")
      nRelative        <- positiveInt("attention.relative_length")
      nRelativeExtent  <- positiveInt("attention.relative_extent")
      qkClip           <- positiveFloat("attention.qk_clip")
      relativeClip     <- positiveFloat("attention.relative_clip")
      logScaleFloor    <- positiveInt("attention.log_scale_floor")
      logScaleAlpha    <- required[Float]("attention.log_scale_alpha")
      rmsEps           <- required[Float]("attention.layer_norm_rms_epsilon")
      _                <- Either.cond(rmsEps.isFinite && rmsEps >= 0, (), "attention.layer_norm_rms_epsilon must be finite and nonnegative")
      situBeta         <- positiveFloat("activation.situ_beta")
      situLinearBeta   <- positiveFloat("activation.situ_linear_beta")
      nExpert          <- required[Int]("expert_count")
      nExpertUsed      <- perLayer("expert_used_count", nLayer)
      _                <- Either.cond(nExpertUsed.forall(u => 0 < u && u <= nExpert), (), "a layer of the model routes to no expert, or to more than it has")
      nFfExp           <- perLayer("expert_feed_forward_length", nLayer)
      _                <- Either.cond(nFfExp.forall(_ > 0), (), "a layer of the model has empty experts")
      coreStart        <- required[Int]("loop.start")
      coreEnd          <- required[Int]("loop.end")
      nPasses          <- required[Int]("loop.count")
      gateRank         <- positiveInt("loop.gate_rank")
      varying           = optional[Boolean]("loop.varying").getOrElse(false)
      _                <- Either.cond(nPasses >= (if varying then 1 else 2), (), "the loop makes too few passes: two, or one when it varies")
      expertScale       = optional[Float]("expert_weights_scale").getOrElse(0f)
      softcap           = optional[Float]("final_logit_softcapping").getOrElse(0f)
      blockSize        <- required[Int]("attn_res.block_size")
      _                <- Either.cond(blockSize > 0, (), "the residual blocks of the model are empty")
      vocabPadded      <- required[Int]("vocab_size")
      vocabUnpadded    <- required[Int]("vocab_size_unpadded")
      _                <- Either.cond(0 < vocabUnpadded && vocabUnpadded <= vocabPadded, (), "the unpadded vocabulary of the model is empty, or wider than the padded one")
      _                <- Either.cond(0 < coreStart && coreStart < coreEnd && coreEnd <= nLayer, (), "the loop of the model does not sit inside its layers")
      _                <- Either.cond(coreStart % blockSize == 0 && coreEnd % blockSize == 0, (), "the loop begins or ends inside a residual block")
    yield Inkling2Config(
      nEmbd = nEmbd,
      nHead = nHead,
      nHeadKv = nHeadKv,
      headDim = headDim,
      nLayer = nLayer,
      coreStart = coreStart,
      coreEnd = coreEnd,
      nPasses = nPasses,
      gateRank = gateRank,
      isSwa = pattern.map(_ != 0),
      slidingWindow = slidingWindow,
      nConv = nConv,
      nRelative = nRelative,
      nRelativeExtent = nRelativeExtent,
      qkClip = qkClip,
      relativeClip = relativeClip,
      logScaleFloor = logScaleFloor,
      logScaleAlpha = logScaleAlpha,
      rmsEps = rmsEps,
      situBeta = situBeta,
      situLinearBeta = situLinearBeta,
      nExpert = nExpert,
      nExpertUsed = nExpertUsed,
      nFfExp = nFfExp,
      expertWeightsScale = expertScale,
      finalSoftcap = softcap,
      attnResBlockSize = blockSize,
      vocabPadded = vocabPadded,
      vocabUnpadded = vocabUnpadded,
      varying = varying,
    )
