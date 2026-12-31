package scallama.model

import scallama.Top
import scallama.cuda.CudaBackend
import scallama.model.inkling2.{Inkling2Mix, Inkling2Ops, Inkling2Visit, Inkling2Weights, SlotState}
import java.util.Arrays

/** Compares Inkling 2 Mini's DSpark drafter against `DSparkReference`, using independent
  * ground-truth target taps computed directly from `Inkling2Visit`.
  */
private[model] trait DSparkChecks extends munit.Assertions:
  /** The card with the kernels for the gate of the target's experts, as a load of the model opens it. */
  def openCard(target: Inkling2Weights, exact: Boolean): CudaBackend =
    CudaBackend(exact = exact, situ = Some(target.config.activation))

  /** Independent ground-truth target features for `tokens` at visits `taps` (entering states for
    * `visit < slotCount`, and post-`output_norm` state for `visit == slotCount`), laid out as
    * `[token][tap][dim]`. Computed directly from `Inkling2Visit`, without `LayerPass` or `Loop`.
    */
  def targetTaps(w: Inkling2Weights, taps: Seq[Int], tokens: Array[Int]): Array[Float] =
    val c = w.config
    val n = tokens.length
    val positions = (0 until n).toVector
    var slots = Vector.fill(c.slotCount)(SlotState.empty(c))
    var cur: IndexedSeq[Array[Float]] = tokens.indices.map { t =>
      val id = tokens(t)
      val row = Arrays.copyOfRange(w.tokEmbd, id * c.nEmbd, id * c.nEmbd + c.nEmbd)
      Inkling2Ops.rmsNorm(row, Some(w.tokNorm), c.rmsEps)
    }
    var blocks = Vector.empty[IndexedSeq[Array[Float]]]
    val captured = Array.ofDim[IndexedSeq[Array[Float]]](c.slotCount + 1)
    var visit = 0

    def step(phys: Int, ip: Int, slot: Int, messages: Option[IndexedSeq[Array[Array[Float]]]]): Unit =
      captured(visit) = cur
      visit += 1
      val res = Inkling2Visit.visit(c, w, phys, ip, cur, blocks, positions, slots(slot), messages)
      cur = res.cur
      blocks = res.blocks
      slots = slots.updated(slot, res.state)

    for ip <- 0 until c.coreStart do step(ip, ip, ip, None)
    val preludeCur = cur
    val preludeBlocks = blocks
    var bank = Option.empty[(Vector[IndexedSeq[Array[Float]]], IndexedSeq[Array[Float]])]
    for p <- 0 until c.nPasses do
      cur = preludeCur
      blocks = preludeBlocks
      for ip <- c.coreStart until c.coreEnd do
        val slot = if p == 0 then ip else c.nLayer + (p - 1) * (c.coreEnd - c.coreStart) + (ip - c.coreStart)
        val msg = bank.map { (bBlocks, bOut) =>
          val query = w.loop(ip - c.coreStart).msgQuery
          bOut.indices.map(t => Inkling2Mix.mix(bBlocks.map(_(t)), bOut(t), query, 4))
        }
        step(ip, ip, slot, msg)
      bank = Some((blocks.drop(preludeBlocks.size + 1), cur))
    for ip <- c.coreEnd until c.nLayer do step(ip, ip, ip, None)
    assertEquals(visit, c.slotCount)

    captured(c.slotCount) = cur.indices.map { t =>
      val mixed = Inkling2Mix.mix(blocks.map(_(t)), cur(t), w.outputResQuery, 1)(0)
      Inkling2Ops.rmsNorm(mixed, Some(w.outputNorm), c.rmsEps)
    }

    val width = taps.size * c.nEmbd
    val out = new Array[Float](n * width)
    for t <- 0 until n; (v, k) <- taps.zipWithIndex do
      System.arraycopy(captured(v)(t), 0, out, t * width + k * c.nEmbd, c.nEmbd)
    out

  val Rounding: Double = 3e-5
  val PublishedRounding: Double = 2e-4
  val OnCard: Seq[(Boolean, Double)] = Seq(true -> 2e-4, false -> 3e-2)

  private def allowed(expected: Iterator[Double], within: Double): Double =
    within * expected.map(_.abs).max.max(1.0)

  def near(seen: Array[Float], expected: Array[Double], what: String, within: Double = Rounding): Unit =
    assertEquals(seen.length, expected.length, what)
    val apart = seen.indices.map(i => math.abs(seen(i) - expected(i))).max
    assert(apart <= allowed(expected.iterator, within), s"$what: $apart apart (limit ${allowed(expected.iterator, within)})")

  def topFrom(logits: Array[Double], k: Int): Vector[(Int, Double)] =
    logits.zipWithIndex.sortBy((v, i) => (-v, i)).take(k).map((v, i) => i -> v).toVector

  def sameTop(seen: Top, expected: Array[Double], what: String, within: Double = Rounding): Unit =
    val want = topFrom(expected, seen.indices.length)
    if within <= PublishedRounding then
      assertEquals(seen.indices.head, want.head._1, what)
      val (tokens, scores) = want.sortBy(_._1).unzip
      val (chosen, actual) = seen.indices.zip(seen.values).sortBy(_._1).unzip
      assertEquals(chosen.toSeq, tokens, what)
      near(actual, scores.toArray, what, within)
    else
      val scores = want.toMap
      val common = seen.indices.zip(seen.values).filter((t, _) => scores.contains(t))
      assert(common.length >= want.length * 3 / 4, s"$what: ${common.length} of ${want.length} candidates")
      val apart = common.iterator.map((t, s) => math.abs(s - scores(t))).max
      assert(apart <= allowed(scores.valuesIterator, within), s"$what: $apart apart")
