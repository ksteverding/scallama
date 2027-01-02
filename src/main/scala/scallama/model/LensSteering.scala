package scallama.model

import scallama.{Sizes, dot, loop}
import scallama.backend.Backend
import scallama.gguf.{GgufFile, TensorInfo}

/** Parsed `--steer` option before the model's tokenizer and layer count are known:
  * strengthen or weaken `target` (`source = None`), or exchange `source` for `target`
  * (`source = Some(from)`), after `layers` with `strength` in units of the residual state's norm.
  */
final case class LensSteerSpec(source: Option[String], target: String, layers: LensLayers, strength: Float)

object LensSteerSpec:
  /** Parses `WORD@LAYERS=STRENGTH` or `FROM->TO@LAYERS=STRENGTH`, where `LAYERS` is a layer,
    * a range such as `18-25`, or `every:N`, and `STRENGTH` is a finite number.
    */
  def parse(spec: String): Either[String, LensSteerSpec] =
    val eq = spec.lastIndexOf('=')
    val at = if eq > 0 then spec.lastIndexOf('@', eq - 1) else -1
    if eq <= 0 || at <= 0 then
      Left(s"'$spec' is not WORD@LAYERS=STRENGTH or FROM->TO@LAYERS=STRENGTH")
    else
      val wordsPart  = spec.substring(0, at)
      val layersPart = spec.substring(at + 1, eq)
      val scalePart  = spec.substring(eq + 1)
      for
        layers   <- LensLayers.parse(layersPart).toRight(s"layers '$layersPart' is not a layer, a range such as 18-25 or every:4")
        strength <- scalePart.toFloatOption.filter(java.lang.Float.isFinite)
                      .toRight(s"strength '$scalePart' must be a finite number")
        pair     <- parseWords(wordsPart)
      yield LensSteerSpec(pair.source, pair.target, layers, strength)

  private final case class WordPair(source: Option[String], target: String)

  private def parseWords(text: String): Either[String, WordPair] =
    val arrow = text.indexOf("->")
    if arrow < 0 then
      Either.cond(text.nonEmpty, WordPair(None, text), "missing word before '@'")
    else
      val from = text.substring(0, arrow)
      val to   = text.substring(arrow + 2)
      if from.isEmpty || to.isEmpty then Left("exchange requires both words in FROM->TO")
      else if from == to then Left(s"exchange source and target are both '$from'")
      else Right(WordPair(Some(from), to))

/** Resolved steering plan for one lens reading: token IDs, sorted target layers, and strength in
  * units of each residual row's Euclidean norm (Gurnee et al., 2026; Turner et al., 2023;
  * Panickssery et al., 2023).
  */
final case class LensSteering(source: Option[Int], target: Int, layers: IndexedSeq[Int], strength: Float)

object LensSteering:
  /** Notice printed by `scallama lens` when `--steer` is used. */
  val ExperimentalNotice: String =
    "Experimental. This changes the next prediction. At 0.02 each push is 2% of the size of the state it changes. " +
      "Even that hurt ordinary text in our test. Try the same push on an unrelated sentence and read the result."

  /** Error message when `--steer` is passed without `--lens FILE`. */
  val RequiresLens: String =
    "--steer requires --lens FILE: steering uses the Jacobian lens directions"

  /** Per-layer unit steering vectors ready to apply after each chosen layer during a reading. */
  private[model] final class Prepared(val directions: Map[Int, Array[Float]], val strength: Float, val dim: Int):
    /** Adds `strength * ||h_r||_2 * d_l` in place to every row of `states` on the host. */
    def onHost(layer: Int, states: Array[Float], rows: Int): Unit =
      directions.get(layer).foreach { dir =>
        loop(rows) { r =>
          val off   = r * dim
          val norm  = Math.sqrt(dot(states, off, states, off, dim))
          val scale = (strength.toDouble * norm).toFloat
          loop(dim)(j => states(off + j) += scale * dir(j))
        }
      }

    /** Adds `strength * ||h_r||_2 * d_l` to every row of `target` on `backend`, reusing `scratch`
      * (`stack.h`) and the backend's existing `add` operation without any extra device allocation
      * or new kernel.
      */
    def onDevice[B <: Backend & Singleton](layer: Int, backend: B, target: backend.Buf, scratch: backend.Buf, rows: Int): Unit =
      directions.get(layer).foreach { dir =>
        val count = Sizes.elements(rows, dim)
        val host  = new Array[Float](count)
        backend.read(target, 0, host)
        val delta = new Array[Float](count)
        loop(rows) { r =>
          val off   = r * dim
          val norm  = Math.sqrt(dot(host, off, host, off, dim))
          val scale = (strength.toDouble * norm).toFloat
          loop(dim)(j => delta(off + j) = scale * dir(j))
        }
        backend.write(scratch, delta, count)
        backend.add(target, scratch, count)
      }

  /** Resolves a parsed `--steer` spec against the model's config, Jacobian lens and tokenizer. */
  def resolve(spec: LensSteerSpec, config: ModelConfig, matrices: Option[JacobianLens], encode: String => Array[Int]): Either[String, LensSteering] =
    for
      lens   <- matrices.toRight(RequiresLens)
      layers <- Lens.layers(config, LensAsk(layers = Some(spec.layers)))
      _      <- lens.reads(config, layers)
      target <- singleToken(spec.target, encode)
      source <- spec.source.fold[Either[String, Option[Int]]](Right(None))(singleToken(_, encode).map(Some(_)))
      _      <- Either.cond(!source.contains(target), (), s"steering source and target resolve to the same token ($target)")
    yield LensSteering(source, target, layers, spec.strength)

  private def singleToken(word: String, encode: String => Array[Int]): Either[String, Int] =
    val ids = encode(word)
    if ids.length == 1 then Right(ids(0))
    else Left(s"'$word' encodes to ${ids.length} tokens, expected one token (include a leading space for a mid-sentence word)")

  /** Builds unit steering directions `v_t = J_l^T (w_t * g)` for every steered layer using the
    * shared [[LensDirections]] helper. For an exchange `source -> target`, uses
    * `unit(v_hat_target - v_hat_source)`. Decodes one matrix row at a time on the host so no full
    * `d x d` copy is kept in memory or VRAM.
    */
  private[model] def prepare(gguf: GgufFile, lens: JacobianLens, steering: LensSteering, dim: Int): Prepared =
    val tokens = steering.target +: steering.source.toSeq
    val built  = LensDirections.raw(gguf, Some(lens), tokens, steering.layers, dim)
    val dirs   = steering.layers.map { layer =>
      val vt  = built.unit(layer, steering.target).get
      val dir = steering.source.fold(vt)(src => LensDirections.unitDiff(vt, built.unit(layer, src).get))
      layer -> dir
    }.toMap
    Prepared(dirs, steering.strength, dim)

  /** Computes `J^T u` where `tensor` stores `J` row-major `[dim, dim]`, delegating to [[LensDirections]]. */
  private[model] def transposeMultiply(tensor: TensorInfo, u: Array[Float], dim: Int): Array[Float] =
    LensDirections.transposeMultiply(tensor, u, dim)
