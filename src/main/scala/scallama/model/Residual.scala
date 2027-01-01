package scallama.model

import scallama.sumOf
import scallama.backend.Backend

/** A residual before the output projection. Each stream has its own scale. */
private[model] object Residual:
  def streams(config: ModelConfig): Int =
    if config.nemo.isDefined then NemoConfig.StreamCount else config.streams.fold(1)(_.count)

  /** Read one row while the layer still owns it. A logit lens already has a copy of a
    * single stream. With several, its copy is a mixture and can hide a change in one.
    */
  def read[B <: Backend & Singleton](stack: Layers[B], config: ModelConfig, row: Int, single: => Array[Float])
      (use: (Int, Array[Float]) => Unit): Unit =
    val count = streams(config)
    if count == 1 then use(0, single)
    else for stream <- 0 until count do
      use(stream, stack.backend.readArray(stack.residuals, (row * count + stream) * config.dim, config.dim))

  final case class Distance(rms: Double, scale: Double):
    def relative: Double = if scale == 0 then 0.0 else rms / scale

  /** The larger RMS is the scale so that exchanging the readings leaves the distance unchanged. */
  def distance(a: Array[Float], b: Array[Float]): Distance =
    require(a.nonEmpty && a.length == b.length)
    def rms(term: Int => Double) = Math.sqrt(sumOf(a.length) { i => val x = term(i); x * x } / a.length)
    Distance(rms(i => a(i).toDouble - b(i)), rms(i => a(i)).max(rms(i => b(i))))
