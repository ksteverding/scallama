package scallama.properties

import scallama.backend.CpuBackend

/** `Backend.top` of the CPU backend against an independent stable sort: descending score, then
  * ascending index, signed zeros equal as scores. Calls follow one another on one backend, so
  * scratch left by a wide call must not show in a narrow one. The comparison with the device
  * (`CudaBackend.top` on the same floats) needs a card and is not here.
  */
object TopRowsTarget extends Target:
  type Setup = Unit
  final case class Cmd(rows: Int, width: Int, k: Int, seed: Int, ties: Int)
  type Ref = Int
  type Real = CpuBackend

  val properties = Seq(
    "every row has exactly k unique in-range indices, in the order of a stable sort, with the input's value bits",
    "a row alone, permuted among others or after a wider call gives the same result")

  def setup(draw: Draw): Unit = ()
  def fresh(s: Unit): (CpuBackend, Int) = (CpuBackend(), 0)

  def draw(s: Unit, ref: Int, rnd: Draw): Option[Cmd] =
    val width = rnd.pick(Seq(1, 2, 7, 64, 254, 255, 256, 257, 258, 511, 512, 513, 1023, 1024, 1025, 1500, 2048))
    Some(Cmd(rnd.between(1, 8), width, rnd.pick(Seq(1, 2, 63, 64, 65, width)).min(width), rnd.below(1000), rnd.pick(Seq(1, 3, 8, 1000))))

  def legal(s: Unit, ref: Int, cmd: Cmd): Boolean = cmd.rows >= 1 && cmd.width >= 1 && cmd.k >= 1 && cmd.k <= cmd.width

  /** Rows of finite floats with many ties (`ties` distinct magnitudes) and both zeros. */
  private def values(cmd: Cmd): Array[Float] =
    val rnd = Draw(cmd.seed.toLong * 31 + cmd.width)
    Array.fill(cmd.rows * cmd.width)(rnd.below(cmd.ties + 2) match
      case 0 => 0f
      case 1 => -0f
      case n => (n - 2) * 0.25f - (if rnd.chance(40) then 1f else 0f))

  /** The expected top `k` of one row by an independent stable sort. */
  private def expected(row: Array[Float], k: Int): Vector[Int] =
    row.indices.toVector.sortWith((a, b) => if row(a) > row(b) then true else if row(a) < row(b) then false else a < b).take(k)

  private def check(backend: CpuBackend, x: Array[Float], rows: Int, width: Int, k: Int): Option[String] =
    val got = backend.top(x, rows, width, k)
    (0 until rows).collectFirst(Function.unlift { r =>
      val row = x.slice(r * width, (r + 1) * width)
      val want = expected(row, k)
      val idx = got(r).indices.toVector
      if idx.length != k || got(r).values.length != k then Some(s"row $r: ${idx.length} indices, expected $k")
      else if idx.distinct.length != k || idx.exists(i => i < 0 || i >= width) then Some(s"row $r: indices not unique or out of range: ${idx.take(8)}")
      else if idx != want then
        val at = idx.zip(want).indexWhere(_ != _)
        Some(s"row $r position $at: index ${idx(at)} (score ${row(idx(at))}), expected ${want(at)} (score ${row(want(at))}); cutoff gap ${row(want(Math.min(k, width) - 1)) - row(idx.last)}")
      else if idx.indices.exists(i => java.lang.Float.floatToRawIntBits(got(r).values(i)) != java.lang.Float.floatToRawIntBits(row(idx(i)))) then Some(s"row $r: value bits differ from the input's")
      else None
    })

  var last = Option.empty[String]
  var alone = Option.empty[String]

  def run(s: Unit, backend: CpuBackend, ref: Int, cmd: Cmd): Int =
    val x = values(cmd)
    last = check(backend, x, cmd.rows, cmd.width, cmd.k)
    // The first row alone, the rows in reverse order, and the same call again after a wider one must give the same.
    val first = x.slice(0, cmd.width)
    val reversed = (cmd.rows - 1 to 0 by -1).flatMap(r => x.slice(r * cmd.width, (r + 1) * cmd.width)).toArray
    val together = backend.top(x, cmd.rows, cmd.width, cmd.k)
    val one = backend.top(first, 1, cmd.width, cmd.k)
    val turned = backend.top(reversed, cmd.rows, cmd.width, cmd.k)
    alone =
      if one(0).indices.toSeq != together(0).indices.toSeq || !one(0).values.sameElements(together(0).values) then Some("the first row alone differs from the same row in a batch")
      else if (0 until cmd.rows).exists(r => turned(cmd.rows - 1 - r).indices.toSeq != together(r).indices.toSeq) then Some("a batch in reverse order gives other indices for a row")
      else
        val wide = backend.top(Array.fill(8 * 2048)(1f), 8, 2048, 64)
        val again = backend.top(x, cmd.rows, cmd.width, cmd.k)
        val _ = wide
        Option.when((0 until cmd.rows).exists(r => again(r).indices.toSeq != together(r).indices.toSeq))("the same call after a wider one gives other indices")
    ref + 1

  def verify(property: String, s: Unit, backend: CpuBackend, before: Int, cmd: Cmd, after: Int): Option[Failure] =
    if property == properties(0) then last.map(Failure(property, "the stable sort's top k", _, "order"))
    else alone.map(Failure(property, "the same rows in the same order", _, "scratch"))

  def smaller(s: Unit, cmd: Cmd): Seq[Cmd] =
    Seq(cmd.copy(rows = cmd.rows - 1), cmd.copy(width = cmd.width / 2, k = Math.min(cmd.k, Math.max(1, cmd.width / 2))), cmd.copy(k = cmd.k - 1), cmd.copy(ties = 3)).filter(c => c != cmd && legal((), 0, c))

  def show(cmd: Cmd): String = s"top of ${cmd.rows} rows of ${cmd.width}, k = ${cmd.k}, ${cmd.ties} magnitudes with both zeros (seed ${cmd.seed})"
  def showSetup(s: Unit): String = "CPU backend"
