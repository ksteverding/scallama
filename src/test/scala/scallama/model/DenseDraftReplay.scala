package scallama.model

import java.nio.file.{Files, Path}
import scala.annotation.tailrec
import scala.collection.mutable

/** A column is one possible next output on the recorded greedy continuation.
  * + and - are judged guesses, including shadows judged by an ordinary singleton.
  * A bonus or unprobed singleton supplies no verdict. At a gap we take a plain
  * step or cap a run of matches there. Guesses beyond a known rejection can be
  * priced in full since the target never consults their verdicts.
  */
private[model] object DenseDraftReplay:
  case class Result(tokens: Int, nanos: Long = 0, kept: Int = 0, proposed: Int = 0, rounds: Int = 0):
    def rate: Double = 1e9 * tokens / nanos

  def run(cost: DenseDraftCost, trace: String, catchup: Int = 0, limit: Int = 31): Result =
    require(trace.forall("+-?".contains(_)))
    val gate = cost.gate(Some(1))
    val step = cost.draftNanos.toLong
    @tailrec def next(at: Int, gap: Int, result: Result): Result =
      if at == trace.length then result else
        val room = (trace.length - at - 1).min(limit)
        val known = trace.slice(at, at + room).takeWhile(_ != '?')
        val available = if known.contains('-') then room else known.length
        val k = gate.start(available, at + 1, greedy = true)
        if k == 0 then
          gate.verified(1, cost.paired.toLong)
          next(at + 1, gap + 1, result.copy(nanos = result.nanos + cost.paired.toLong))
        else
          // Timing logs did not record softmax probabilities. Give both decisions
          // the family prior. Charge catch-up conservatively at serial step cost.
          val extra = gate.catchup(k, gap)
          def confidences(n: Int) = Vector.fill(n)(cost.agreement)
          val made = (1 until k).find(n => gate.lookahead(k, confidences(n), (extra + n) * step) <= n).getOrElse(k)
          val checked = gate.verify(confidences(made), (extra + made) * step)
          val kept = trace.slice(at, at + checked).takeWhile(_ == '+').length
          require(kept == checked || trace(at + kept) == '-')
          (0 until kept).foreach(i => gate.checked(i, true, Some(cost.agreement)))
          if kept < checked then gate.checked(kept, false, Some(cost.agreement))
          if checked == 0 then gate.checked(0, trace(at) == '+', Some(cost.agreement))
          (0 until made - (if extra > 0 then 1 else 0)).foreach(_ => gate.proposed(step))
          val pass = cost.target(checked + 1).toLong
          gate.verified(checked + 1, pass)
          val took = pass + (extra + made) * step
          gate.completed(at + 1, took, kept + 1, kept)
          next(at + kept + 1, if kept == made then 1 else 0, result.copy(
            nanos = result.nanos + took, kept = result.kept + kept, proposed = result.proposed + made, rounds = result.rounds + 1))
    next(0, catchup, Result(trace.length))

  /** Medians of complete verification passes. Interpolate service time only
    * between measured widths. The runner limits proposals to the measured range.
    */
  def prices(ms: Map[Int, Double], alone: Double, step: Double): DenseDraftCost =
    def target(n: Int): Double = ms.getOrElse(n, {
      val lo = ms.keys.filter(_ < n).max
      ms.keys.filter(_ > n).minOption.fold(ms(lo))(hi => ms(lo) + (ms(hi) - ms(lo)) * (n - lo) / (hi - lo))
    })
    DenseDraftCost(n => 1e6 * target(n), 1e6 * alone, 1e6 * step)

  private val Pass = raw"Dense pass rows=(\d+) position=(\d+) ms=([\d.]+).*".r
  private val Verdict = raw"Dense draft position=(\d+) proposed=(\d+) verified=(\d+) accepted=(\d+)".r
  private val Shadow = raw"Dense draft singleton position=(\d+) match=(true|false)".r

  private def median(values: Seq[Double]): Double =
    val sorted = values.sorted
    (sorted(sorted.size / 2) + sorted((sorted.size - 1) / 2)) / 2

  /** Extract the two raw requests after readiness. Earlier builds reveal a
    * rejection through the following target position. A terminal wide pass needs
    * a following position or an aggregate count to disambiguate its last token.
    */
  def logs(lines: Vector[String], tokens: Int): (Int, Vector[String], Map[Int, Double]) =
    val serving = lines.indexWhere(_.startsWith("serving "))
    require(serving >= 0, "need the server timing log")
    val work = lines.drop(serving + 1)
    val passes = work.zipWithIndex.collect { case (Pass(n, p, ms), i) => (i, n.toInt, p.toInt, ms.toDouble) }
    val prompt = passes.head._2
    val starts = passes.indices.filter(i => i == 0 || passes(i)._3 <= passes(i - 1)._3)
    val groups = starts.zip(starts.drop(1) :+ passes.length).map((a, b) => passes.slice(a, b))
    val times = mutable.Map.empty[Int, Vector[Double]].withDefaultValue(Vector.empty)
    val traces = groups.zipWithIndex.map { (ps, i) =>
      val trace = Array.fill(tokens - 1)('?')
      def mark(at: Int, accepted: Int, checked: Int): Unit =
        (0 until accepted).foreach(j => trace(at + j) = '+')
        if accepted < checked then trace(at + accepted) = '-'
      ps.filter(_._3 >= prompt).foreach { (_, n, _, ms) => times(n) :+= ms }
      val text = work.slice(ps.head._1, groups.lift(i + 1).fold(work.size)(_.head._1))
      if text.exists(_.startsWith("Dense draft position=")) then text.foreach {
        case Verdict(pos, _, verified, accepted) => mark(pos.toInt - prompt - 1, accepted.toInt, verified.toInt)
        case Shadow(pos, matched) => trace(pos.toInt - prompt - 1) = if matched == "true" then '+' else '-'
        case _ => ()
      }
      else ps.zip(ps.drop(1)).foreach { case ((_, rows, pos, _), (_, _, following, _)) =>
        if pos >= prompt && rows > 1 then mark(pos - prompt, following - pos - 1, rows - 1)
      }
      trace.mkString
    }
    val medians = times.view.mapValues(median).toMap
    (prompt, traces.toVector, medians)

  def main(args: Array[String]): Unit =
    require(args.length == 3, "usage: DenseDraftReplay DRAFT.LOG PLAIN.LOG|PLAIN_MS OUTPUT_TOKENS")
    def read(path: String) = Files.readString(Path.of(path)).linesIterator.toVector
    val lines = read(args(0))
    val (prompt, traces, ms) = logs(lines, args(2).toInt)
    val step = raw"Draft step ([\d.]+) ms".r.findFirstMatchIn(lines.mkString("\n")).get.group(1).toDouble
    val plain = args(1).toDoubleOption.getOrElse(median(read(args(1)).dropWhile(!_.startsWith("serving ")).collect {
      case Pass("1", p, ms) if p.toInt >= prompt.max(32) => ms.toDouble
    }))
    val cost = prices(ms, plain, step)
    println(f"Plain singleton $plain%.3f ms, paired ${ms(1)}%.3f ms, draft $step%.2f ms, measured verification widths ${ms.keys.toSeq.sorted.mkString(",")}")
    for (trace, i) <- traces.zipWithIndex do
      val r = run(cost, trace, if i == 0 then prompt else 0, ms.keys.max - 1)
      println(f"Request ${i + 1}, ${trace.count(_ != '?')} judged positions of ${trace.length}, ${r.kept}/${r.proposed} kept, ${r.rounds} paid rounds, ${r.rate}%.3f tok/s")
      println(trace)
