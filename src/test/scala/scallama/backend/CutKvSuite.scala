package scallama.backend

import scallama.{CardSuite, Fixtures}
import scallama.cuda.CudaBackend
import scala.util.Using

/** The two things a cache does for a sequence that is longer than it holds: rows are taken
  * out of its middle, and the keys of its first rows are turned on to stand before what is
  * left. Each is held against a cache that was filled that way from the first.
  */
abstract class CutKvTests(format: KvCacheType) extends CardSuite:
  // The first CUDA probe compiles the backend's kernels. Keep it outside the timed tests.
  override def beforeAll(): Unit =
    val _ = Fixtures.hasCuda

  private val (heads, headDim, rows) = (2, 8, 40)
  private val width       = heads * headDim
  private val frequencies = Array.tabulate(headDim / 2)(i => Math.pow(10000.0, -2.0 * i / headDim))

  /** What a query at the end of `kept` rows gets from a cache that holds them, after `prepare`. */
  private def attended(backend: Backend, keys: Array[Float], values: Array[Float], stored: Int, kept: Int)(prepare: backend.KvCache => Unit): List[Float] =
    val cache = backend.kvCache(rows, Seq(width))
    val (k, v) = (backend.alloc(rows * width), backend.alloc(rows * width))
    backend.write(k, keys, stored * width)
    backend.write(v, values, stored * width)
    backend.kvStore(cache, 0, Span(0, stored, 0), k, v)
    prepare(cache)
    val (q, out) = (backend.alloc(width), backend.alloc(width))
    backend.write(q, Fixtures.randomVector(width, 7), width)
    backend.attention(q, cache, 0, Span(0, 1, kept - 1), heads, heads, headDim, 0.35f, Int.MaxValue, out)
    val got = new Array[Float](width)
    backend.read(out, 0, got)
    got.toList

  private def close(a: List[Float], b: List[Float], within: Float): Unit =
    assert(a.lazyZip(b).forall((x, y) => Math.abs(x - y) <= within), s"$a\n$b")

  private def onBoth(test: (Backend, Float) => Unit): Unit =
    // Keys in 8 bits are turned and packed again: rounded once more, to a step of their block.
    if format == KvCacheType.Q8 then
      test(CpuBackend(kvCacheType = format), 8e-3f)
      if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format))(test(_, 8e-3f))
    else
      test(CpuBackend(kvCacheType = format), 1e-5f)
      // Keys lie on the device as half floats: turned and stored again they are rounded twice.
      if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = format))(test(_, 4e-3f))

  test("shared key and value inputs leave values outside the key rotation") {
    def check(b: Backend, tol: Float, d: Int): Unit =
      val rotation = Rotation(Array.fill(d / 2)(math.Pi / 2), RopePairing.SplitHalf)
      val cache = b.kvCache(2, Seq(d))
      val projection = b.alloc(2 * d)
      b.write(projection, Array.tabulate(2 * d)(i => if i == d then 1f else 0f), 2 * d)
      b.storeKeysValues(cache, 0, Span(1, 1, 1), projection, projection, 1, d, None, None, 1e-6f, rotation)
      val (query, out) = (b.alloc(d), b.alloc(d))
      val result = new Array[Float](d)
      b.write(query, result, d)
      b.attention(query, cache, 0, Span(0, 1, 1), 1, 1, d, 1f, 1, out)
      b.read(out, 0, result)
      assertEqualsDouble(result.head.toDouble, 1.0, tol.toDouble, clues(b.name, d))
      assert(result.tail.forall(_ == 0f), clues(b.name, d))
    onBoth((b, tol) => Seq(64, 640).foreach(d => check(b, tol, d)))
  }

  test("rows taken out of the middle leave the cache as if they had never been stored") {
    val (keys, values) = (Fixtures.randomVector(rows * width, 1), Fixtures.randomVector(rows * width, 2))
    onBoth { (backend, _) =>
      for (keep, drop) <- Seq((5, 3), (0, 10), (12, 1), (4, 30)) do
        def without(x: Array[Float]) = x.take(keep * width) ++ x.drop((keep + drop) * width)
        val cut   = attended(backend, keys, values, rows, rows - drop)(backend.cutKv(_, keep, drop, rows))
        val never = attended(backend, without(keys), without(values), rows - drop, rows - drop)(_ => ())
        assertEquals(cut, never, s"keep $keep, drop $drop on ${backend.name}")
    }
  }

  test("keys turned on are the keys of a later position") {
    val (plain, values) = (Fixtures.randomVector(rows * width, 3), Fixtures.randomVector(rows * width, 4))
    /** The keys as they are stored for tokens at `position(row)`. */
    def turned(position: Int => Int): Array[Float] =
      val keys = plain.clone()
      for row <- 0 until rows do
        val one = keys.slice(row * width, (row + 1) * width)
        ApplyRotation(one, 1, heads, headDim, frequencies, RopePairing.SplitHalf, position(row))
        System.arraycopy(one, 0, keys, row * width, width)
      keys
    onBoth { (backend, within) =>
      for (first, by) <- Seq((6, 11), (20, 1000), (30, 50000)) do
        val rotation = Rotation(frequencies, RopePairing.SplitHalf)
        val on    = attended(backend, turned(identity), values, rows, rows)(backend.rotateKv(_, 0, 0, first, heads, headDim, rotation, by))
        val later = attended(backend, turned(row => if row < first then row + by else row), values, rows, rows)(_ => ())
        close(on, later, within)
        // And it is not what it was before, or the test would show nothing.
        val before = attended(backend, turned(identity), values, rows, rows)(_ => ())
        val moved = on.lazyZip(before).map((x, y) => Math.abs(x - y)).max
        assert(moved > 10 * within, s"first $first, by $by on ${backend.name}: moved by $moved")
    }
  }

  test("a ring that has gone round has its rows moved on with them, and the window sees what a whole layer would") {
    val (window, ahead) = (5, 3)
    val ring  = KvLayout.windowed(rows, Vector(width), Vector(window))(_ => ahead)
    val whole = KvLayout.dense(rows, Seq(width))
    val (keys, values) = (Fixtures.randomVector(rows * width, 5), Fixtures.randomVector(rows * width, 6))
    /** What a query at row `at` with the window gets from a cache of `layout` that was given
      * `stored` rows of `k` and `v`, `ahead` at a time as a ring takes them, after `prepare`.
      */
    def seen(backend: Backend, layout: KvLayout, k: Array[Float], v: Array[Float], stored: Int, at: Int)(prepare: backend.KvCache => Unit): List[Float] =
      val cache = backend.kvCache(layout)
      for from <- 0 until stored by ahead do
        val n = Math.min(ahead, stored - from)
        val (kb, vb) = (backend.alloc(n * width), backend.alloc(n * width))
        backend.write(kb, k.slice(from * width, (from + n) * width), n * width)
        backend.write(vb, v.slice(from * width, (from + n) * width), n * width)
        backend.kvStore(cache, 0, Span(0, n, from), kb, vb)
      prepare(cache)
      val (q, out) = (backend.alloc(width), backend.alloc(width))
      backend.write(q, Fixtures.randomVector(width, 8), width)
      backend.attention(q, cache, 0, Span(0, 1, at), heads, heads, headDim, 0.35f, window, out)
      val got = new Array[Float](width)
      backend.read(out, 0, got)
      got.toList
    onBoth { (backend, within) =>
      assert(ring.compact && ring.layers(0).capacity == window - 1 + ahead)
      for (stored, keep, drop) <- Seq((20, 4, 5), (33, 2, 7), (17, 0, 9), (30, 3, 14)) do
        // The query is at the row of the newest one left: it sees back to rows the ring holds,
        // and not as far as the first ones, which it does not hold.
        val at = stored - drop - 1
        assert(at - window + 1 >= keep)
        def without(x: Array[Float]) = x.take(keep * width) ++ x.drop((keep + drop) * width)
        val cutRing  = seen(backend, ring, keys, values, stored, at)(backend.cutKv(_, keep, drop, stored))
        val cutWhole = seen(backend, whole, keys, values, stored, at)(backend.cutKv(_, keep, drop, stored))
        val never    = seen(backend, whole, without(keys), without(values), stored - drop, at)(_ => ())
        assertEquals(cutWhole, never, s"keep $keep, drop $drop on ${backend.name}")
        close(cutRing, never, within / 4)
    }
  }

  test("positions given beside rows serve a layer whose heads are narrower than the model's widest") {
    // Rows of a sequence that was cut carry their positions, with a table of axes for the
    // widest head; a Gemma 4 has heads of two widths.
    val n     = 3
    val at    = Array.tabulate(3 * n)(i => 5000 + i / 3)
    val axes  = new Array[Int](2 * headDim / 2)
    val plain = Fixtures.randomVector(n * width, 9)
    def turned(backend: Backend): List[Float] =
      val x = backend.alloc(n * width)
      backend.write(x, plain, n * width)
      backend.rope(x, Span(0, n, 17), heads, headDim, frequencies, RopePairing.SplitHalf, Some(AxisPositions(at, axes)))
      val got = new Array[Float](n * width)
      backend.read(x, 0, got)
      got.toList
    onBoth((backend, within) => close(turned(backend), turned(CpuBackend(kvCacheType = format)), within))
  }

class CutKvSuite extends CutKvTests(KvCacheType.Native)

/** The same with the 8-bit cache. */
class CutKvQ8Suite extends CutKvTests(KvCacheType.Q8):

  test("moving a prepared Q8 key applies RoPE in its original coordinates and leaves values unchanged") {
    def check(b: Backend): Unit =
      val dim = 64
      val rotation = Rotation(Array.tabulate(dim / 2)(i => if i == 0 then math.Pi / 2 else 0.0), RopePairing.SplitHalf)
      val cache = b.kvCache(2, Seq(dim))
      // The first key is e0, the second zero. Only the first pair turns. Moving e0 to e32 must happen outside the Hadamard transform.
      val keys = Fixtures.upload(b, Array.tabulate(2 * dim)(i => if i == 0 then 1f else 0f))
      val values = Fixtures.upload(b, Array.tabulate(2 * dim)(i => if i < dim then 1f else 0f))
      b.storeKeysValues(cache, 0, Span(0, 2, 0), keys, values, 1, dim, None, None, 1e-6f, rotation)
      b.rotateKv(cache, 0, 0, 1, 1, dim, rotation, 1)
      val q = Fixtures.upload(b, Array.tabulate(dim)(i => if i == 0 then 1f else 0f))
      val span = Span(0, 1, 1)
      b.prepareQueries(q, span, 1, dim, None, 1e-6f, rotation)
      val data = new Array[Float](dim)
      b.read(q, 0, data)
      for i <- data.indices do assertEqualsDouble(data(i).toDouble, if i < 32 then 0.0 else 1 / math.sqrt(32), 1e-6)
      val out = b.alloc(dim)
      b.attention(q, cache, 0, span, 1, 1, dim, 1f, Int.MaxValue, out)
      b.read(out, 0, data)
      val expected = 1 / (1 + math.exp(-1))
      assert(data.forall(v => math.abs(v - expected) < 0.001), clues(b.name, data.head))
    Using.resource(CpuBackend(kvCacheType = KvCacheType.Q8))(check)
    if Fixtures.hasCuda then Using.resource(CudaBackend(kvCacheType = KvCacheType.Q8))(check)
  }
