package scallama.cuda

import java.nio.file.{Files, Path}
import scallama.cuda.RowSharing.{Candidates, Way}

class PresetsSuite extends munit.FunSuite:
  test("a short trial alone cannot explain the capped limits on either side of four inputs") {
    val candidates = Candidates(Seq(1, 2, 4), Seq(1, 2))
    val plans = RowSharing.measureEach(candidates, Seq(true, false), RowSharingSuite.times((way, _) => way match
      case Way.Rows(4) => 1.0
      case Way.Rows(2) => 1.1
      case Way.Tiles(1) => 1.2
      case _ => 1.3))
    assertEquals(plans(true).way(3), Way.Rows(2))
    assertEquals(plans(true).way(4), Way.Tiles(1))
    assertEquals(plans(false).way(4), Way.Rows(4))
    val internal = Path.of("docs/internal")
    if Files.isDirectory(internal) then
      val inventory = Files.readString(internal.resolve("choices.md"))
      val section = inventory.indexOf("## Which constants can change")
      assert(section >= 0)
      val decisions = inventory.drop(section)
      for name <- Seq("MostWhenThrottled", "TilesFrom", "BetweenPasses", "BlockSteps", "MostWarps") do
        assert(decisions.contains(name), name)
  }
