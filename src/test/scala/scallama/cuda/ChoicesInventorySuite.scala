package scallama.cuda

import java.nio.file.{Files, Path}
import scallama.cuda.Calibration.Route

class ChoicesInventorySuite extends munit.FunSuite:
  test("each product and attention route that can win has a named override in the inventory") {
    val internal = Path.of("docs/internal")
    if Files.isDirectory(internal) then
      val table = Files.readString(internal.resolve("choices.md")).linesIterator.filter(_.startsWith("|")).toVector
      def recorded(variable: String, choice: String): Unit =
        assert(table.exists(row => row.contains(variable) && row.contains(choice)), clues(variable, choice))
      for fastest <- Route.values do
        val plan = Calibration.measure((r, _) => Some(if r == fastest then 1.0 else 2.0)).plan(0)
        recorded("SCALLAMA_PRODUCTS", plan.route(128).name)
      for fastest <- AttentionPlan.Way.values do
        val plan = AttentionPlan.measure((w, _, _) => Some(if w == fastest then 1.0 else 2.0), 8, 256)
        recorded("SCALLAMA_ATTENTION", plan.way(8, 256).get.name)
  }
