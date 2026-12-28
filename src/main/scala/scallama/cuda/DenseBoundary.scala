package scallama.cuda

import scallama.median
import scallama.backend.HostMemory
import scallama.backend.TrialReading.Result
import scala.collection.mutable
import scallama.VectorModule
import scallama.gguf.GgufFile

/** Different boundaries cannot be interleaved on one live KV cache. At admission,
  * the engine can release one candidate and open its rival. Each candidate gets
  * complete forward passes, including logits. Later requests keep the winning boundary.
  */
private[scallama] object DenseBoundary:
  final class Reopen extends RuntimeException("comparing dense layer placements")
  final case class Prices(processor: Double, staged: Double):
    def stage: Boolean = staged < processor
    def said: String = f"without staging ${processor / 1e6}%.1f ms, with staging ${staged / 1e6}%.1f ms"
  final case class Comparison(expected: Prices, actual: Prices):
    // On a tie, keep the predicted winner. The completed passes can overturn the
    // prediction in either direction: from staging to no staging, or back.
    def stage: Boolean = if expected.stage then actual.staged <= actual.processor else actual.staged < actual.processor
    def said: String = s"predicted ${expected.said}, completed passes ${actual.said}"
  private final class Visit:
    val times = mutable.Map.empty[(String, Boolean), Result[Double]]
    val predictions = mutable.Map.empty[String, Prices]
  private val active = LoadScope[Visit]()
  def comparing[A](load: => A): A = active.during(Visit())(DensePartner.comparing(load))

  def apply(file: GgufFile, identity: String, device: String, again: Boolean, demand: Boolean = true): Choice =
    // The key names the processor's vector species, a class of the vector module.
    if demand then VectorModule.demand(VectorModule.Place.ProcessorLayers, "this model")
    val id = file.mappedIdentity
    val key = Kept.key("dense-boundary-v4", id.getOrElse(file.path.toString), identity, device, ExpertHistory.processor(HostMemory.cpuQuota))
    Choice(if id.isDefined then Kept.byDefault else Kept(None), key, again)

  final class Choice(kept: Kept, key: String, again: Boolean = false):
    private val visit = active.value.getOrElse(Visit())
    private val record = ExpertHistory.Record(kept, "dense-boundary", key, 32)
    private val saved = Option.unless(again)(record.read()).flatten.flatMap { in =>
      val numbers = Vector.fill(4)(in.getDouble())
      Option.when(numbers.forall(n => n.isFinite && n > 0))(Comparison(Prices(numbers(0), numbers(1)), Prices(numbers(2), numbers(3))))
    }
    private def completed = for
      expected <- visit.predictions.get(key)
      cpu <- visit.times.get(key -> false)
      mixed <- visit.times.get(key -> true)
    yield cpu.basedOn(mixed).map(t => Comparison(expected, Prices(t, mixed.value)))
    private def measured = completed.map(_.value).orElse(saved)
    def reliable: Boolean = completed.forall(_.keep)
    // The staged candidate measures simultaneous CPU work and DMA for both forecasts.
    val stage: Boolean = measured.fold(!visit.times.contains(key -> true))(_.stage)
    def checking: Boolean = measured.isEmpty
    def predict(prices: => Prices): Unit = if checking && stage && !visit.predictions.contains(key) then
      val p = prices
      visit.predictions(key) = p
      val favored = if p.stage then "with staging" else "without staging"
      Console.err.println(s"Dense boundary prediction: ${p.said}, favoring $favored. Checking completed passes.")

    def confirm(samples: Result[Seq[Long]], mixed: Option[Long]): Unit = if checking then
      val time = samples.map(ts => mixed.getOrElse(ts.drop(2).median).toDouble)
      visit.times(key -> stage) = if stage && mixed.isEmpty then time.copy(reason = Some("no overlap trial")) else time
      if active.value.isDefined then completed match
        case None => throw Reopen()
        case Some(Result(c, reason)) =>
          if reason.isEmpty then record.write(out => out.putDouble(c.expected.processor).putDouble(c.expected.staged).putDouble(c.actual.processor).putDouble(c.actual.staged): Unit)
          if c.stage != stage then throw Reopen()

    def atWork(ns: Long, reporting: Boolean = false): Unit = if !reporting && reliable then measured.foreach { c =>
      val actual = if stage then c.actual.copy(staged = ns.toDouble) else c.actual.copy(processor = ns.toDouble)
      // A reversal of the chosen placement at the user's positions asks for a matched
      // comparison before the next admission. It cannot change the KV ownership in a
      // live request.
      val recheck = c.copy(actual = actual).stage != stage
      if recheck then kept.keep("dense-boundary", key, "measure again")
      Console.err.println(f"Dense placement while serving requests: ${ns / 1e6}%.1f ms for the chosen placement." +
        (if recheck then " Rechecking both placements on the next load." else ""))
    }
    def reason: String = measured.fold(visit.predictions.get(key).fold("measuring placement")(p => s"predicted ${p.said}"))(_.said)
