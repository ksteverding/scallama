package scallama

import java.util.concurrent.atomic.AtomicBoolean
import scallama.backend.{TrialReading, Tunable}
import scala.collection.mutable.ArrayBuffer

/** When `tune` takes the card to be at work: the rate and the temperature have both stopped
  * moving, over two windows of stretches. And by how much a way has to be ahead of what
  * stands: by more than two neighbouring stretches of what stands differed, and 1% at least.
  */
class TuneSuite extends munit.FunSuite:
  import Tune.{scatter, settled, threshold, Stretch, Window}

  private def stretches(rates: Seq[Double], degrees: Seq[Int]): Vector[Stretch] =
    rates.zip(degrees).map((rate, heat) => Stretch(Some(rate), Some(heat))).toVector

  test("a rate that falls by half a percent a stretch is not settled, though one stretch is within a percent of the last") {
    val falling = stretches(Seq.tabulate(2 * Window)(i => 100.0 * Math.pow(0.995, i)), Seq.fill(2 * Window)(94))
    assert(!settled(falling))
  }

  test("a card that is still heating is not at work, though its rate has not moved yet") {
    assert(!settled(stretches(Seq.fill(2 * Window)(1361.0), Seq.tabulate(2 * Window)(i => 60 + 3 * i))))
  }

  test("a rate and a temperature that have stopped moving are at work, and so is a rate alone where the device says no temperature") {
    assert(settled(stretches(Seq(1150.0, 1152, 1148, 1151, 1149, 1150, 1147, 1152, 1149, 1151), Seq(94, 95, 94, 94, 95, 94, 94, 95, 94, 94))))
    assert(settled(Vector.fill(2 * Window)(Stretch(Some(500.0), None))))
    assert(!settled(Vector.fill(2 * Window - 1)(Stretch(Some(500.0), None))))
  }

  test("stretches that could not be counted say nothing of the rate") {
    assert(!settled(Vector.fill(2 * Window)(Stretch(None, Some(94)))))
  }

  test("the scatter is the largest difference of two neighbouring stretches, as a ratio of the smaller") {
    assertEqualsDouble(scatter(Seq(1000.0, 1050, 1040, 1000)), 0.05, 1e-9)
    assertEqualsDouble(scatter(Seq(1050.0, 1000)), 0.05, 1e-9)
    assertEqualsDouble(scatter(Seq(1000.0)), 0.0, 0.0)
    assertEqualsDouble(scatter(Seq.empty), 0.0, 0.0)
  }

  test("what stands that differs by less than a percent asks a percent, and one that scatters asks its scatter") {
    assertEqualsDouble(threshold(Seq.empty), 0.01, 0.0)
    assertEqualsDouble(threshold(Seq(Seq(1150.0, 1152, 1148))), 0.01, 0.0)
    // qwen3:0.6b with two requests on an RTX A4000: its stretches lie near 665 or near 740.
    assertEqualsDouble(threshold(Seq(Seq(740.0, 742, 738), Seq(741.0, 666, 739))), 741.0 / 666 - 1, 1e-9)
  }

  test("requests that are not counted in the first stretches of the warming do not generate together, and one that is counted is enough") {
    import Tune.apart
    assert(!apart(Vector(Stretch(None, Some(70)))))
    assert(apart(Vector(Stretch(None, Some(70)), Stretch(None, Some(71)))))
    assert(!apart(Vector(Stretch(None, Some(70)), Stretch(Some(3000.0), Some(71)))))
    assert(!apart(Vector(Stretch(Some(3000.0), Some(70)), Stretch(None, Some(71)), Stretch(None, Some(71)))))
  }

  test("two runs of what stands are not held against each other: a way taken between them changes it") {
    assertEqualsDouble(threshold(Seq(Seq(1000.0, 1004), Seq(1100.0, 1103))), 0.01, 0.0)
  }

  test("what a choice took is kept before the next is tried: a tune stopped part way keeps its first choices") {
    val kept  = ArrayBuffer.empty[Seq[String]]
    val taken = ArrayBuffer.empty[String]
    // The third choice is where the tune is stopped.
    val stopped = scala.util.Try(Tune.keptInTurn(Seq("first", "second", "third"), 0, () => kept += taken.toSeq) { (tried, choice) =>
      if choice == "third" then throw IllegalStateException("stopped")
      taken += choice
      tried + 1
    })
    assert(stopped.isFailure)
    assertEquals(kept.toSeq, Seq(Seq("first"), Seq("first", "second")))
    assertEquals(Tune.keptInTurn(Seq(1, 2), 0, () => ())(_ + _), 3)
  }

  test("ordinary tune refuses an active assistant before loading the model") {
    for assistant <- Seq("auto", "assistant.gguf") do
      val options = Main.tuneOptions(Args.parse(List("--backend", "cuda", "--assistant", assistant)), defaultParallel = 1)
      val error = intercept[UsageError](Tune.run("missing-model.gguf", options))
      assert(error.message.contains("one decode row per request"), error.message)
  }

  test("ordinary tune asks to leave out a draft before loading the model") {
    val options = Main.tuneOptions(Args.parse(List("--backend", "cuda", "--draft", "draft.gguf")), defaultParallel = 1)
    val error = intercept[UsageError](Tune.run("missing-model.gguf", options))
    assert(error.message.contains("Leave out --draft"), error.message)
  }

  test("the total includes only choices attempted at each request width") {
    val choices = Seq(2, 2, 3, 4).map(rows => Tunable("product", rows, Seq("a", "b"), "a"))
    val totals = Tune.tryGroups(choices, true, AtomicBoolean(false)) { (rows, group) =>
      if rows == 2 then (0, 0) else (group.size, if rows == 3 then 1 else 0)
    }
    assertEquals(totals, (2, 1))
  }

  test("a failed warm-up stops tune before it loads more slots") {
    val loaded = ArrayBuffer.empty[Int]
    val totals = Tune.tryLoads { (slots, _, stopped) =>
      loaded += slots
      Tune.tryGroups(Seq(Tunable("product", slots, Seq("a", "b"), "a")), false, stopped) { (_, _) =>
        fail("tried a choice after a failed warm-up")
      }
    }
    assertEquals(loaded.toList, List(8))
    assertEquals(totals, (0, 0))
    assertEquals(Tune.summary(totals._1, totals._2), "No tuning comparisons completed.")
  }

  test("two disturbed attempts keep earlier results and stop tune before later groups and loads") {
    val loaded = ArrayBuffer.empty[Int]
    val kept = ArrayBuffer.empty[Int]
    val totals = Tune.tryLoads { (slots, _, stopped) =>
      loaded += slots
      val choices = Seq(2, 3, 4).map(rows => Tunable("product", rows, Seq("a", "b"), "a"))
      Tune.tryGroups(choices, true, stopped) { (rows, group) =>
        Tune.trials(rows, group, _ => (), () => TrialReading(other = rows == 3), () => stopped.set(true))(
          () => Some(100.0), (_, _, _, _) => (), () => kept += rows)
      }
    }
    assertEquals(loaded.toList, List(8))
    assertEquals(kept.toList, List(2))
    assertEquals(totals, (1, 0))
  }

  test("tune refuses the CPU backend before loading a model") {
    intercept[UsageError] {
      Tune.run("any-model", EngineOptions(device = Device.Cpu))
    }
  }

  test("tune --paged-attention-at refuses the CPU backend before loading a model") {
    val e = intercept[UsageError] {
      Main.tuneOptions(Args.parse(List("--model", "m", "--paged-attention-at", "1024", "--backend", "cpu")), defaultParallel = 4)
    }
    assertEquals(e.message, Tune.CpuRefusal)
  }

  test("tuning the page route respects an explicit choice of the ordinary cache") {
    val error = intercept[IllegalArgumentException] {
      TunePaged.run("any-model", EngineOptions(parallel = 4, prefixSharing = Some(false)), 128)
    }
    assertEquals(Messages.text(error), "--paged-attention-at requires shared KV pages but --prefix-sharing is off")
  }
