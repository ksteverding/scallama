package scallama.backend

/** A test rank can hold complete experts or the same slice of every expert.
  * In either case the router normalizes over the global selection, including
  * experts on other ranks. An idle owner still contributes a zero row.
  */
private[scallama] final class RoutedShard extends AutoCloseable:
  private val compute = CpuExperts()

  def apply(input: Array[Float], local: CpuBackend.ExpertSet, first: Int, routes: Routes, out: Array[Float]): Unit =
    val chosen = routes.experts.indices.filter { i =>
      val id = routes.experts(i) - first
      id >= 0 && id < local.count
    }
    val ids = chosen.map(i => routes.experts(i) - first).toArray
    val weights = chosen.map(i => routes.weights(i)).toArray
    compute(input, 1, local, Routes(ids, weights), ids.length, Activation.Silu, out)

  def close(): Unit = compute.close()
