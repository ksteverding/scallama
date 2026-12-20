package scallama.cuda

import scallama.backend.StablePass

/** The product policy of the model pass being submitted on this thread. */
private final class ProductPass:
  private val active = new ThreadLocal[StablePass]

  def predicting: Boolean = active.get() == StablePass.Prediction
  def independentRows: Boolean = active.get() match
    case StablePass.Decode | StablePass.Prediction => true
    case _ => false

  def during[A](pass: StablePass)(body: => A): A =
    val previous = Option(active.get())
    active.set(pass)
    try body
    finally previous.fold(active.remove())(active.set)

  /** The single-use fresh plan depends only on the device's measurements for this shape.
    * Even pinned decoded weights can be released on a memory shortage. A float16 route
    * may still reuse their bytes when present.
    */
  def plan(of: Products.Plans, batches: Int, held: => Boolean): Calibration.Plan =
    if active.get() == StablePass.Prefill then of.fresh(1)
    else if held then of.decoded else of.fresh(batches)
