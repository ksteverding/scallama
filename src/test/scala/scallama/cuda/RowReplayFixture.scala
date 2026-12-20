package scallama.cuda

/** Geometry of the three independent caches in BackendSuite's replay checks. */
private[scallama] object RowReplayFixture:
  val heads = 8
  val kvHeads = 2
  val headDim = 128
  val positions = 256

  /** A change with room to establish replay on both sides. Prefer a change between sliced launches. */
  def crossing(multiprocessors: Int, rows: Int, reaches: Range): Option[Int] =
    val shape = Kernels.OnceShape.sharing(heads / kvHeads, headDim / 32).get
    def slices(reach: Int) = Attention.onceSlices(reach, rows * (heads / shape.group), multiprocessors)
    reaches.findLast(reach => slices(reach) != slices(reach - 1))
