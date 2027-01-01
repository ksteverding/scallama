package scallama.model

import scallama.Top
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scala.util.Using

/** Compares what a DFlash2 draft proposes with `DFlashReference`. */
private[model] trait DFlashChecks extends munit.Assertions:
  /** The states after the target's layers `taps`, side by side for every row of `tokens`, from one pass. */
  def states(pair: TinyDFlash, target: GgufFile, taps: Seq[Int], tokens: Array[Int]): Array[Float] =
    import pair.{dim, stateWidth}
    val rows = new Array[Float](tokens.length * stateWidth)
    Using.resource(CpuBackend()) { cpu =>
      val model = Transformer(cpu, target, maxBatch = tokens.length)
      model.layerPass.showLayers(Some(new LayerReader:
        def after(layer: Int, count: Int): Unit =
          val tap = taps.indexOf(layer)
          if tap >= 0 then
            val left = model.backend.readArray(model.layerPass.x, 0, count * dim)
            for row <- 0 until count do System.arraycopy(left, row * dim, rows, row * stateWidth + tap * dim, dim)
        def giveBack(): Boolean = false
      ))
      Using.resource(model.newSession(pair.context))(_.eval(Input.tokens(tokens))): Unit
    }
    rows

  /** What rounding may change on the processor, relative to the largest value. */
  val Rounding = 2e-5

  /** The same on the card, by whether it runs with `--exact`. Without it keys and values are kept in
    * float16, and quantized matrices are multiplied in integers.
    */
  val OnCard = Seq(true -> 1e-4, false -> 2e-2)

  private def allowed(expected: Iterator[Double], within: Double): Double = within * expected.map(_.abs).max.max(1.0)

  def near(seen: Array[Float], expected: Array[Double], what: String, within: Double = Rounding): Unit =
    assertEquals(seen.length, expected.length, what)
    val apart = seen.indices.map(i => math.abs(seen(i) - expected(i))).max
    assert(apart <= allowed(expected.iterator, within), s"$what: $apart apart")

  /** The same winner for each mask and the same candidates with their corrected scores. They are
    * compared by token, as two that are almost equal can change places in single precision.
    */
  def sameChoices(seen: Seq[Top], expected: Vector[Vector[(Int, Double)]], what: String): Unit =
    assertEquals(seen.map(_.indices.head), expected.map(_.head._1), what)
    for (top, row) <- seen.zip(expected) do
      val (tokens, scores)   = row.sortBy(_._1).unzip
      val (chosen, adjusted) = top.indices.zip(top.values).sortBy(_._1).unzip
      assertEquals(chosen.toSeq, tokens, what)
      near(adjusted, scores.toArray, what)

  /** The same for a backend that rounds more. A choice that is as close as its rounding may be another
    * one, and all later ones depend on it, so the comparison ends there. At the end of the
    * candidates two can change places too.
    *
    * @return how many choices were compared
    */
  def sameClearChoices(seen: Seq[Top], expected: Vector[Vector[(Int, Double)]], what: String, within: Double): Int =
    val clear = expected.takeWhile(row => row(0)._2 - row(1)._2 > 2 * allowed(row.iterator.map(_._2), within)).length
    // The scores behind the first close choice still depend on clear ones alone.
    for ((top, row), i) <- seen.zip(expected).take(clear + 1).zipWithIndex do
      if i < clear then assertEquals(top.indices.head, row.head._1, s"$what, choice $i")
      val scores = row.toMap
      val common = top.indices.zip(top.values).filter((token, _) => scores.contains(token))
      assert(common.length >= row.length * 3 / 4, s"$what, choice $i: ${common.length} of ${row.length} candidates")
      val apart = common.map((token, score) => math.abs(score - scores(token))).max
      assert(apart <= allowed(scores.valuesIterator, within), s"$what, choice $i: $apart apart")
    clear.min(seen.length)

  /** Compares choices as strictly as a backend that rounds by `within` allows. */
  def agree(seen: Seq[Top], expected: Vector[Vector[(Int, Double)]], what: String, within: Double): Unit =
    if within <= Rounding then sameChoices(seen, expected, what)
    else sameClearChoices(seen, expected, what, within): Unit
