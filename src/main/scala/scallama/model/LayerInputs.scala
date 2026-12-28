package scallama.model

import scallama.loop
import scallama.backend.{Activation, Backend}
import scallama.gguf.Dequant

/** One input per layer of a small Gemma 4 model. It is projected from the embedding and,
  * for a decoder, added to a row looked up by the token.
  */
private[model] final class LayerInputs[B <: Backend & Singleton, S <: Layers[B]](val stack: S, config: ModelConfig, maxBatch: Int):
  import stack.{backend, weights, multiply, h, sized}
  import backend.Buf
  import config.{dim, layers, normEps}
  private val inputs = weights.perLayer.get
  private val perLayerWidth = config.perLayerInput.get
  private val perLayerRow = sized(layers, perLayerWidth, "the layers' own inputs")
  private val perLayerBuffered = sized(maxBatch, perLayerRow, "the layers' own inputs")
  private val perLayer = backend.alloc(perLayerBuffered)
  private val perLayerLookedUp = inputs.byToken.map(_ => backend.alloc(perLayerBuffered))
  private val perLayerHost = new Array[Float](if inputs.byToken.isDefined then perLayerBuffered else 0)
  private val ofLayer = backend.alloc(sized(maxBatch, perLayerWidth, "a layer's own input"))
  private val ofLayerGate = backend.alloc(sized(maxBatch, perLayerWidth, "a layer's own input"))
  private val RootHalf = (1.0 / Math.sqrt(2.0)).toFloat

  def begin(x: Buf, n: Int, token: Int => Option[Int]): Unit =
    require(n <= maxBatch, "a model with inputs for every layer reads a pass in one batch")
    // The projected part is normalized as if it had been divided by the square root of the
    // model's width.
    multiply(x, n, dim)(inputs.projection -> perLayer)
    backend.rmsNorm(perLayer, inputs.norm, n * layers, perLayerWidth, normEps * dim, perLayer)
    for byToken <- inputs.byToken do
      loop(n)(row => Dequant.row(byToken, token(row).getOrElse(0), perLayerHost, row * perLayerRow))
      val lookedUpScale = (Math.sqrt(perLayerWidth) * RootHalf).toFloat
      loop(n * perLayerRow)(i => perLayerHost(i) *= lookedUpScale)
      backend.write(perLayerLookedUp.get, perLayerHost, n * perLayerRow)
      backend.scale(perLayer, RootHalf, n * perLayerRow)
      backend.add(perLayer, perLayerLookedUp.get, n * perLayerRow)

  def add(l: Int, x: Buf, n: Int, own: weights.OwnInput, postEps: Float, outputScale: Float): Unit =
    // The part of the layer's own input that the residual stream lets through, projected
    // back to its width.
    multiply(x, n, dim)(own.gate -> ofLayerGate)
    backend.columns(perLayer, n, perLayerRow, l * perLayerWidth, perLayerWidth, ofLayer)
    backend.gated(ofLayerGate, ofLayer, n * perLayerWidth, Activation.Gelu)
    multiply(ofLayerGate, n, perLayerWidth)(own.projection -> h)
    backend.residual(x, h, n, dim, Some(own.norm), postEps, outputScale)
