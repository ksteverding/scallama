package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{BlockChoice, CpuBackend, CpuQ8Kv, KvCacheType, KvLayout, Span}
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.util.{Random, Using}

/** `attend_heads_vec`, where all query heads of a key head read its rows together, against
  * `attend_chosen_f16`, a head at a time, and the processor's arithmetic, on random rows: many
  * tiles of keys, rows with fewer chosen blocks than the most, and a head width that leaves
  * threads without a value; and `attend_heads_q8` on the 8-bit cache against
  * `attend_chosen_f32` on the same values unpacked; and `attend_heads_f32` against
  * `attend_chosen_f32` on a cache of floats (`--exact`).
  */
class ChosenHeadsSuite extends CardSuite:
  override val cardLimit: scala.concurrent.duration.Duration = scala.concurrent.duration.Duration(5, "min")

  /** The processor's attention over the cells the kernels read, with keys and values rounded to
    * halves as the cache stores them.
    */
  private def onProcessor(heads: Int, kvHeads: Int, headDim: Int, rows: Int, pos0: Int, most: Int, block: Int,
      keys: Array[Float], values: Array[Float], q: Array[Float], chosen: Array[Float]): Array[Float] =
    val width     = kvHeads * headDim
    val positions = pos0 + rows
    def half(x: Float) = java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x))
    val cpu = CpuBackend()
    try
      val cache = cpu.kvCache(KvLayout.dense(positions, Seq(width)))
      val k     = cpu.alloc(positions * width)
      cpu.write(k, keys.map(half), keys.length)
      val v = cpu.alloc(positions * width)
      cpu.write(v, values.map(half), values.length)
      cpu.kvStore(cache, 0, Span(0, positions, 0), k, v)
      val qb = cpu.alloc(q.length)
      cpu.write(qb, q, q.length)
      val list = cpu.alloc(chosen.length)
      cpu.write(list, chosen, chosen.length)
      val out = cpu.alloc(q.length)
      cpu.attendChosen(qb, cache, 0, Span(0, rows, pos0), heads, kvHeads, headDim, 1f / math.sqrt(headDim).toFloat, list,
        BlockChoice(heads, headDim, most, block), out)
      out.clone()
    finally cpu.close()

  private def compare(heads: Int, kvHeads: Int, headDim: Int, rows: Int, pos0: Int, most: Int, block: Int, slices: Int, packed: Boolean = false,
      exact: Boolean = false, processor: Boolean = false): Unit =
    val width = kvHeads * headDim
    val cells = most * block + block
    val random = Random(heads * 31 + headDim + slices)
    val positions = pos0 + rows
    val keys   = Array.fill(positions * width)(random.nextGaussian().toFloat)
    val values = Array.fill(positions * width)(random.nextGaussian().toFloat)
    val q      = Array.fill(rows * heads * headDim)(random.nextGaussian().toFloat)
    val chosen = Array.fill(rows * most)(-1f)
    for r <- 0 until rows do
      val visible = (pos0 + r + 1) / block
      random.shuffle((0 until visible).toVector).take(most).zipWithIndex.foreach((b, i) => chosen(r * most + i) = b.toFloat)
    // The 8-bit rows as the cache keeps them, and what they hold as floats.
    def pack(xs: Array[Float]) =
      val bytes = new Array[Byte](Math.toIntExact(positions * KvCacheType.q8RowBytes(width)))
      CpuQ8Kv.store(xs, 0, bytes, 0, positions, width)
      bytes
    val (packedKeys, packedValues) = (pack(keys), pack(values))
    enum Rows:
      case Halves, Floats, Bytes, Plain
    def outputs(entry: String, defines: Map[String, String], gridX: Int, threads: Int, rowsOf: Rows,
        args: (DevPtr, DevPtr, DevPtr, DevPtr, DevPtr) => Seq[DevPtr | Int | Float]): Array[Float] =
      Using.resource(Driver()) { driver =>
        val module = driver.loadModule(Nvrtc.compile(Kernels.sourceOf("chosen.cu"), "chosen.cu", driver.target, defines ++ Map("CHOSEN_CELLS" -> cells.toString)).ptx)
        def halves(xs: Array[Float]) =
          val buf = driver.alloc(xs.length * 2L)
          Using.resource(Arena.ofConfined()) { arena =>
            val segment = arena.allocate(xs.length * 2L)
            xs.indices.foreach(i => segment.setAtIndex(ValueLayout.JAVA_SHORT, i, java.lang.Float.floatToFloat16(xs(i))))
            driver.upload(buf, segment)
          }
          buf
        def floats(xs: Array[Float]) =
          val buf = driver.alloc(xs.length * 4L)
          driver.upload(buf, xs, xs.length)
          buf
        def bytes(xs: Array[Byte]) =
          val buf = driver.alloc(xs.length.toLong)
          Using.resource(Arena.ofConfined()) { arena =>
            val segment = arena.allocate(xs.length.toLong)
            MemorySegment.copy(MemorySegment.ofArray(xs), 0L, segment, 0L, xs.length.toLong)
            driver.upload(buf, segment)
          }
          buf
        val (k, v) = rowsOf match
          case Rows.Halves => (halves(keys), halves(values))
          case Rows.Floats => (floats(CpuQ8Kv.floats(packedKeys, 0, positions, width)), floats(CpuQ8Kv.floats(packedValues, 0, positions, width)))
          case Rows.Bytes  => (bytes(packedKeys), bytes(packedValues))
          case Rows.Plain  => (floats(keys), floats(values))
        val (qs, list) = (floats(q), floats(chosen))
        val parts = driver.alloc(rows.toLong * heads * slices * (headDim + 2) * 4)
        val out   = driver.alloc(q.length * 4L)
        module.kernel(entry).launch(gridX, rows, threads)(args(qs, k, v, parts, list)*)
        module.kernel("attend_chosen_merge").launch(heads, rows, (headDim + 31) / 32 * 32)(parts, out, 0, heads, headDim, slices)
        val result = new Array[Float](q.length)
        driver.download(out, result)
        result
      }
    val scale = 1f / math.sqrt(headDim).toFloat
    val (one, all, rowsOf, row) =
      if packed then ("attend_chosen_f32", "attend_heads_q8", Rows.Bytes, Math.toIntExact(KvCacheType.q8RowBytes(width)))
      else if exact then ("attend_chosen_f32", "attend_heads_f32", Rows.Plain, width)
      else ("attend_chosen_f16", "attend_heads_vec", Rows.Halves, width)
    val old = outputs(one, Map.empty, heads * slices, 256 max ((headDim + 31) / 32 * 32), if packed then Rows.Floats else if exact then Rows.Plain else Rows.Halves, (qs, k, v, parts, list) =>
      Seq(qs, k, v, parts, list, 0, pos0, heads, kvHeads, headDim, width, scale, most, block, slices))
    val shared = outputs(all, Map("CHOSEN_GROUP" -> (heads / kvHeads).toString, "CHOSEN_WIDTH" -> headDim.toString), kvHeads * slices,
      (headDim + 31) / 32 * 32, rowsOf, (qs, k, v, parts, list) => Seq(qs, k, v, parts, list, 0, pos0, heads, kvHeads, row, scale, most, block, slices))
    val worst = old.indices.map(i => math.abs(old(i) - shared(i))).max
    assert(worst < 1e-5f, clues(heads, kvHeads, headDim, slices, packed, worst))
    if processor then
      val expected = onProcessor(heads, kvHeads, headDim, rows, pos0, most, block, keys, values, q, chosen)
      val plain    = Fixtures.relativeError(old, expected)
      val tiled    = Fixtures.relativeError(shared, expected)
      assert(plain < 2e-5 && tiled < 2e-5, clues(heads, kvHeads, headDim, slices, plain, tiled))

  test("all heads of a key head read their rows together as each head alone reads them, at Qwen4's shape") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assert(CudaStreams.sharesKeys(16, 2, 256))
    for slices <- Seq(1, 32) do compare(heads = 16, kvHeads = 2, headDim = 256, rows = 5, pos0 = 700, most = 128, block = 4, slices = slices)
  }

  test("Flash Next's twelve queries per key head agree with the CPU across the 512-block limit") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assert(CudaStreams.sharesKeys(24, 2, 256))
    // At 2,051 tokens all 512 full blocks fit. Token 2,052 completes the 513th.
    for slices <- Seq(1, 32) do
      compare(heads = 24, kvHeads = 2, headDim = 256, rows = 3, pos0 = 2050, most = 512, block = 4, slices = slices, processor = true)
  }

  test("the whole of every tile is scored at every shared head width, against the plain kernel and the processor") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // Eight query heads on one key head, sixteen chosen blocks of four at 64 positions: a tile
    // holds 32 cells, where four warps at width 128 score only the first 16.
    for headDim <- Seq(32, 64, 96, 128, 256) do
      assert(CudaStreams.sharesKeys(8, 1, headDim), s"head $headDim")
      compare(heads = 8, kvHeads = 1, headDim = headDim, rows = 1, pos0 = 64, most = 16, block = 4, slices = 1, processor = true)
  }

  test("slices with no rows to read and slices of many tiles read the same") {
    assume(Fixtures.hasCuda, "needs CUDA")
    // A few rows near the start, each in 32 parts: most parts have nothing to read.
    compare(heads = 16, kvHeads = 2, headDim = 256, rows = 9, pos0 = 3, most = 512, block = 4, slices = 32)
    // 2,052 rows a row in 4 parts: some 16 tiles of 32 rows each.
    compare(heads = 16, kvHeads = 2, headDim = 256, rows = 3, pos0 = 4000, most = 512, block = 4, slices = 4)
  }

  test("a key head with more query heads than a block has threads reads the same") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assert(CudaStreams.sharesKeys(64, 1, 32))
    compare(heads = 64, kvHeads = 1, headDim = 32, rows = 3, pos0 = 120, most = 16, block = 4, slices = 2)
  }

  test("a head narrower than whole warps and rows with fewer chosen blocks than the most read the same") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assert(CudaStreams.sharesKeys(4, 1, 48))
    // The first rows see fewer than `most` blocks; the last see more.
    for slices <- Seq(1, 8) do compare(heads = 4, kvHeads = 1, headDim = 48, rows = 40, pos0 = 230, most = 64, block = 4, slices = slices)
  }

  test("the 8-bit cache's rows read as the same values unpacked to floats, at Qwen4's shape and at a narrow head") {
    assume(Fixtures.hasCuda, "needs CUDA")
    for slices <- Seq(1, 32) do compare(heads = 16, kvHeads = 2, headDim = 256, rows = 5, pos0 = 700, most = 128, block = 4, slices = slices, packed = true)
    // 48 values a head: its blocks of 32 lie across two heads.
    compare(heads = 4, kvHeads = 2, headDim = 48, rows = 40, pos0 = 230, most = 64, block = 4, slices = 8, packed = true)
  }

  test("the float cache of --exact reads its chosen rows once for all heads of a key head") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assert(CudaStreams.sharesKeys(16, 2, 256))
    for slices <- Seq(1, 32) do compare(heads = 16, kvHeads = 2, headDim = 256, rows = 5, pos0 = 700, most = 128, block = 4, slices = slices, exact = true)
    // Rows with fewer chosen blocks than the most, and a head narrower than whole warps.
    assert(CudaStreams.sharesKeys(4, 1, 48))
    compare(heads = 4, kvHeads = 1, headDim = 48, rows = 40, pos0 = 230, most = 64, block = 4, slices = 8, exact = true)
  }
