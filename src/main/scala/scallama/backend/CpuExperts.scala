package scallama.backend

import scallama.{loop, Lru}
import scallama.cpu.ExpertKernel
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scala.collection.mutable

private[backend] final class CpuExperts extends AutoCloseable:
  import CpuBackend.*
  // Experts are decoded when first used; the ones used last are kept. They are this backend's
  // own, so that they go with it even where nobody closes it; what they cost is counted against
  // the budget that all CPU backends have together, and a backend makes room among its own.
  private val decoded = Lru[(Object, Int), Expert](Long.MaxValue, _.floats)
  private val share = CpuExperts.Share()
  CpuExperts.dropped.register(this, share): Unit
  // A team and its scratch are shared by all layers of the same shape. Grow it only when
  // a longer batch arrives. MXFP4 stays in the mapping even when all experts are visited.
  private case class Shape(count: Int, dim: Int, hidden: Int, used: Int)
  private case class Workspace(rows: Int, kernel: ExpertKernel)
  private val teams = mutable.Map.empty[Shape, Workspace]
  private def kernel(set: ExpertSet, used: Int, rows: Int): ExpertKernel =
    val key = Shape(set.count, set.dim, set.hidden, used)
    teams.get(key).filter(_.rows >= rows).getOrElse {
      val workspace = Workspace(rows, ExpertKernel(set, rows, used))
      teams.put(key, workspace).foreach(_.kernel.close())
      workspace
    }.kernel

  def close(): Unit = synchronized {
    decoded.synchronized {
      decoded.removeWhere(_ => true)
      share.run()
    }
    teams.values.foreach(_.kernel.close())
    teams.clear()
  }

  private def expert(set: ExpertSet, e: Int): Expert = decoded.synchronized {
    val key = (set.cacheKey, e)
    decoded.get(key).getOrElse {
      // The rows of one of its matrices from `row` on, as floats.
      def slice(t: TensorInfo, row: Long, rows: Int): Array[Float] =
        val out = new Array[Float](rows * t.cols)
        Dequant.range(t, row * t.cols, out.length, out, 0)
        out
      import set.{dim, hidden}
      val down = slice(set.down, e.toLong * dim, dim)
      val scale = set.scale(e)
      if scale != 1f then loop(down.length)(i => down(i) *= scale)
      val made = Expert(slice(set.gate, set.gateRow(e, 0), hidden), slice(set.up, set.upRow(e, 0), hidden), down)
      if made.floats <= DecodedExpertFloats then
        decoded.put(key, made)
        share.add(made.floats)
        makeRoom()
      made
    }
  }

  /** The experts used longest ago go until all backends together are within the budget; the newest stays. */
  @scala.annotation.tailrec private def makeRoom(): Unit =
    if CpuExperts.kept.get > DecodedExpertFloats && decoded.size > 1 then
      decoded.removeEldest().foreach((_, old) => share.add(-old.floats))
      makeRoom()

  def apply(x: Array[Float], n: Int, experts: ExpertSet, routes: Routes, used: Int, activation: Activation, out: Array[Float]): Unit = synchronized {
    import experts.{dim, hidden}
    val in = if x eq out then java.util.Arrays.copyOf(x, n * dim) else x
    java.util.Arrays.fill(out, 0, n * dim, 0.0f)
    if experts.bias.nonEmpty || experts.gate.tpe == GgmlType.MXFP4 then
      kernel(experts, used, n).layer(experts, in, n, routes, activation, out)
    else
      val Routes(chosen, weights) = routes
      parallel(n) { t =>
        loop(used) { k =>
          val e = expert(experts, chosen(t * used + k))
          val inner = Array.tabulate(hidden) { j =>
            activation.gated(dot(e.gate, j * dim, in, t * dim, dim), dot(e.up, j * dim, in, t * dim, dim))
          }
          loop(dim)(r => out(t * dim + r) += weights(t * used + k) * dot(e.down, r * hidden, inner, 0, hidden))
        }
      }
  }

  /** Expert routing with a gating function, normalization and scale other than the default. */
  def routed(x: Array[Float], n: Int, router: Matrix, experts: ExpertSet, used: Int, activation: Activation,
      routing: ExpertRouting, out: Array[Float], cpu: CpuBackend): Unit =
    require(router.rows == experts.count && router.cols == experts.dim, s"expert router must be ${experts.count}×${experts.dim}")
    val scores = new Array[Float](n * experts.count)
    cpu.matmul(x, n)(router -> scores)
    experts.bias.foreach(b => cpu.addBias(scores, b.router, n, experts.count))
    apply(x, n, experts, Routing.select(scores, n, experts.count, used, routing, experts.choice), used, activation, out)

private[backend] object CpuExperts:
  // Independent backends draw from the same JVM heap: the floats all of them keep decoded.
  private val kept = java.util.concurrent.atomic.AtomicLong()
  // A backend dropped without a close leaves its experts to the collector, and its share is given back here.
  private val dropped = java.lang.ref.Cleaner.create()

  /** What one backend has of the common budget. It refers to no backend, so the cleaner can hold it. */
  private final class Share extends Runnable:
    private val floats = java.util.concurrent.atomic.AtomicLong()
    def add(more: Long): Unit =
      floats.addAndGet(more)
      kept.addAndGet(more): Unit
    def run(): Unit = kept.addAndGet(-floats.getAndSet(0L)): Unit
