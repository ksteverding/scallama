package scallama.cuda

import scallama.backend.StablePass

/** The product policy of the model pass being submitted on this thread. */
private final class ProductPass:
  private val active = new ThreadLocal[StablePass]

  /** Whether the rows of the pass attend one at a time, as single rows do. */
  def apart: Boolean = active.get() match
    case StablePass.Prediction | StablePass.Check => true
    case _ => false
  def checking: Boolean = active.get() == StablePass.Check
  /** Whether a row has the same products whatever the number of rows: the integer tiles add in one order for all. */
  def alike: Boolean = active.get() == StablePass.Alike
  /** Whether float weights are read once for each row. Their kernels for several rows add in an order of their own. */
  def floatsApart: Boolean = checking || independentRows
  def independentRows: Boolean = active.get() match
    case StablePass.Decode | StablePass.Prediction => true
    case _ => false

  def during[A](pass: StablePass)(body: => A): A =
    val previous = Option(active.get())
    active.set(pass)
    try body
    finally previous.fold(active.remove())(active.set)

  /** The fresh plan, which uses decoded weights once, depends only on the device's
    * measurements for this shape. A memory shortage can release even pinned decoded
    * weights. A float16 route may still reuse their bytes when they are present.
    */
  def plan(of: Products.Plans, batches: Int, held: => Boolean): Calibration.Plan =
    if active.get() == StablePass.Prefill then of.fresh(1)
    else if held then of.decoded else of.fresh(batches)
