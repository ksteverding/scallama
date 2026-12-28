package scallama.cuda

import scallama.cuda.Calibration.Route
import scallama.cuda.Products.Shape
import scallama.gguf.GgmlType

/** The route of a batch of sixteen requests, as `tune` tries it at work: for which rows it
  * stands, and that what was taken is kept and found again.
  */
class BatchRoutesSuite extends munit.FunSuite:
  import BatchRoutes.*

  private val shape = Shape(GgmlType.Q4_K, 1024, 2048)

  test("what was tried for sixteen requests stands for the plan's step of sixteen rows, thirteen to sixteen") {
    assertEquals(kept(shape, 16), "product Q4_K 1024 2048, 16 rows, at work")
    assertEquals(AtWork.toSeq, Seq(16))
    assertEquals((1 to 33).filter(covering(_).contains(16)), 13 to 16)
  }

  test("every route that exists for a shape is tried for sixteen requests, whatever the burst timed, and none where the plan does not reach sixteen rows") {
    val far      = Calibration.Measured(Seq(Calibration.Sample(Route.RowWise, 16, 1.0), Calibration.Sample(Route.Laid, 16, 0.1)), Seq(12 -> None, 16 -> None), 0.0)
    val short    = far.copy(sizes = Seq(12 -> None))
    val existing = Seq(Route.RowWise, Route.Laid, Route.Float16)
    val choices  = BatchRoutes(None).tunables(Seq(shape -> far, Shape(GgmlType.Q6_K, 1024, 2048) -> short), (_, _) => existing, (_, _) => Route.Laid)
    assertEquals(choices.map(c => (c.what, c.rows, c.chosen)), Seq((said(shape), 16, Route.Laid.described)))
    assertEquals(choices.head.ways, Seq(Route.Laid, Route.RowWise, Route.Float16).map(_.described))
  }

  test("a route taken at work is kept under its shape and found again by the next start, and nothing else changes") {
    val remembered = Remembered(Kept(None), "a device")
    val tried      = BatchRoutes(Some(remembered))
    assert(tried.take(said(shape), 16, Route.RowWise.described, Seq(shape)))
    assert(!tried.take("rows of 2048 Q4_K weights", 16, Route.RowWise.described, Seq(shape)))
    assertEquals(tried.route(shape, 16), Some(Route.RowWise))
    assertEquals(tried.route(shape, 12), None)
    assertEquals(remembered(kept(shape, 16)), None)
    tried.keep()
    assertEquals(remembered(kept(shape, 16)), Some("rows"))
    val next = BatchRoutes(Some(remembered))
    next.recall(Seq(shape, Shape(GgmlType.Q6_K, 1024, 2048)))
    assertEquals(next.route(shape, 14), Some(Route.RowWise))
    assertEquals(next.route(Shape(GgmlType.Q6_K, 1024, 2048), 16), None)
    assertEquals(next.described(shape), "; measured while serving requests: row-wise kernels for 16 rows")
  }
