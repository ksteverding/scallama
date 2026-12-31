package scallama

import scallama.StartReport.{Board, Event, Header}
import scallama.backend.StartProgress.Step
import java.util.concurrent.ConcurrentLinkedQueue
import scala.jdk.CollectionConverters.*

class StartReportSuite extends munit.FunSuite:
  /** What a board writes for events at the given seconds of a fake clock. */
  private def written(terminal: Boolean)(events: (Double, Event)*): String =
    events.foldLeft((Board(terminal), "")) { case ((board, text), (at, event)) =>
      val (next, more) = board.on(event, (at * 1e9).toLong)
      (next, text + more)
    }(1)

  private val kernels = Seq(
    0.0  -> Event.Started(Step.Kernels, Some(3)),
    1.0  -> Event.Tick,
    1.5  -> Event.Advanced(Step.Kernels, 1),
    2.25 -> Event.Tick,
    2.5  -> Event.Tick,
    9.0  -> Event.Advanced(Step.Kernels, 1),
    10.0 -> Event.Tick,
    38.4 -> Event.Advanced(Step.Kernels, 1),
    38.4 -> Event.Finished(Step.Kernels),
  )

  test("plain lines: the header, a line when a step has gone on for the threshold, one when it ends") {
    assertEquals(
      written(terminal = false)(kernels*),
      s"$Header\n  kernels   1 of 3 so far, 2 s\n  kernels   3 of 3 in 38 s\n",
    )
  }

  test("a terminal gets the step redrawn in place, with a bar, only when it changes") {
    assertEquals(
      written(terminal = true)(kernels*),
      s"$Header\n" +
        "  kernels   [###-------]  1 of 3   2 s" +
        "\r  kernels   [######----]  2 of 3   9 s" +
        "\r  kernels   [######----]  2 of 3   10 s" +
        "\r  kernels   [##########]  3 of 3   38 s\n",
    )
  }

  test("nothing at all when every step is quicker than the threshold") {
    val quick = Seq(
      0.0 -> Event.Started(Step.Kernels, Some(3)), 0.3 -> Event.Advanced(Step.Kernels, 3), 0.5 -> Event.Tick, 0.6 -> Event.Finished(Step.Kernels),
      0.7 -> Event.Started(Step.Weights, None), 1.0 -> Event.Advanced(Step.Weights, 1_300_000_000L), 1.9 -> Event.Tick, 2.0 -> Event.Finished(Step.Weights),
      2.1 -> Event.Started(Step.Trials, None), 2.5 -> Event.Tick, 3.0 -> Event.Finished(Step.Trials), 3.1 -> Event.Closed,
    )
    assertEquals(written(terminal = false)(quick*), "")
    assertEquals(written(terminal = true)(quick*), "")
  }

  test("weights alone are no preparation: their line comes without the header") {
    val weights = Seq(0.0 -> Event.Started(Step.Weights, None), 1.0 -> Event.Advanced(Step.Weights, 900_000_000L), 2.25 -> Event.Tick,
      5.0 -> Event.Advanced(Step.Weights, 8_400_000_000L), 6.0 -> Event.Finished(Step.Weights))
    assertEquals(written(terminal = false)(weights*), "  weights   900 MB so far, 2 s\n  weights   9.3 GB in 6 s\n")
    assertEquals(written(terminal = true)(weights*), "  weights   900 MB   2 s\r  weights   9.3 GB   5 s\r  weights   9.3 GB   6 s\n")
  }

  test("trials of a total not known in advance are a count without a bar; the header comes before the first step that prepares") {
    val events = Seq(
      0.0 -> Event.Started(Step.Weights, None), 1.0 -> Event.Advanced(Step.Weights, 2_000_000_000L), 3.0 -> Event.Finished(Step.Weights),
      3.0 -> Event.Started(Step.Trials, None), 4.0 -> Event.Advanced(Step.Trials, 1), 5.5 -> Event.Tick,
      9.0 -> Event.Advanced(Step.Trials, 11), 22.0 -> Event.Finished(Step.Trials),
    )
    assertEquals(
      written(terminal = false)(events*),
      s"  weights   2.0 GB in 3 s\n$Header\n  trials    1 measured so far, 2 s\n  trials    12 measured in 19 s\n",
    )
    assertEquals(
      written(terminal = true)(events*),
      s"  weights   2.0 GB   3 s\n$Header\n  trials    1 measured   2 s\r  trials    12 measured   6 s\r  trials    12 measured   19 s\n",
    )
  }

  test("plain lines have no control characters") {
    assert(written(terminal = false)(kernels*).forall(c => c == '\n' || !c.isControl))
  }

  test("encoder preparation reports the elapsed milliseconds and how many layers ran") {
    val events = Seq(0.0 -> Event.Started(Step.EncoderWarmup, Some(24)), 0.01 -> Event.Advanced(Step.EncoderWarmup, 3),
      0.125 -> Event.Finished(Step.EncoderWarmup))
    for terminal <- Seq(false, true) do
      assertEquals(written(terminal)(events*), "  encoder warm-up  3 of 24 layers submitted on one short input in 125 ms wall time (250 ms layer submission budget)\n")
  }

  test("a closed report ends a line still drawn and passes over what comes after") {
    val events = Seq(0.0 -> Event.Started(Step.Kernels, Some(2)), 3.0 -> Event.Tick, 3.5 -> Event.Closed, 4.0 -> Event.Started(Step.Trials, None), 9.0 -> Event.Tick)
    assertEquals(written(terminal = true)(events*), s"$Header\n  kernels   [----------]  0 of 2   3 s\n")
  }

  test("advances outside the step going on are passed over") {
    val events = Seq(0.0 -> Event.Advanced(Step.Kernels, 1), 0.0 -> Event.Started(Step.Weights, None), 1.0 -> Event.Advanced(Step.Trials, 5),
      2.5 -> Event.Finished(Step.Weights))
    assertEquals(written(terminal = false)(events*), "  weights   0 kB in 2 s\n")
  }

  test("a report whose steps are quick writes nothing, and its ticker ends with it") {
    // Only this report's ticker counts: the suites share one JVM, where another report may be open.
    def tickers = Thread.getAllStackTraces.keySet.asScala.filter(t => t.getName == "scallama-start" && t.isAlive).toSet
    val before = tickers
    val out    = ConcurrentLinkedQueue[String]()
    val report = StartReport(Board(terminal = true), out.add(_): Unit, () => System.nanoTime(), 5L)
    report.during(Step.Kernels, Some(1L))(report.advanced(Step.Kernels, 1))
    report.during(Step.Weights)(Thread.sleep(50))
    report.close()
    assertEquals(out.asScala.mkString, "")
    val left = tickers -- before
    assert(left.isEmpty, s"ticker threads still alive: $left")
  }

  test("a step that took long without a tick is said when it ends, on a terminal too") {
    val events = Seq(0.0 -> Event.Started(Step.Kernels, Some(2)), 3.0 -> Event.Finished(Step.Kernels))
    assertEquals(written(terminal = true)(events*), s"$Header\n  kernels   [----------]  0 of 2   3 s\n")
  }

  test("a step whose work fails is finished all the same, and the next one starts clean") {
    val out    = ConcurrentLinkedQueue[String]()
    val report = StartReport(Board(terminal = false, threshold = 0L), out.add(_): Unit, () => System.nanoTime(), 60_000L)
    intercept[IllegalStateException](report.during(Step.Kernels, Some(2L))(throw IllegalStateException("no compiler")))
    report.during(Step.Weights)(())
    report.close()
    val lines = out.asScala.mkString.linesIterator.toSeq
    assertEquals(lines.map(_.trim.takeWhile(_ != ' ')), Seq("Preparing", "kernels", "weights"))
  }

  test("bytes as a person reads them") {
    assertEquals(Seq(512_000L, 640_000_000L, 9_312_000_000L).map(StartReport.bytes), Seq("512 kB", "640 MB", "9.3 GB"))
  }
