package scallama

import scallama.backend.{KvCacheType, KvPages, PagedQ8Tuning, TrialReading}
import scallama.cuda.PagedQ8
import scallama.model.{Input, Sources, Transformer}
import scallama.tokenizer.Tokenizer
import scala.util.Using

/** Measures complete decode passes for one number of sequences and one history length. Both ways
  * to read the pages get the same inputs and the same plans for the matrix products. A normal
  * model load only reads the saved result. A result holds for one band of history lengths, from
  * one power of two to the next.
  */
object TunePaged:
  private val Steps = 64
  // Smaller decode gains did not pay for calibration in the 14B HTTP trials.
  private inline val MinimumRatio = 1.05
  private[scallama] def winsBoth(gather1: Double, direct1: Double, direct2: Double, gather2: Double): Boolean =
    direct1 > gather1 * MinimumRatio && direct2 > gather2 * MinimumRatio

  def run(ref: String, options: EngineOptions, reach: Int, say: String => Unit = println): Unit =
    require(options.device != Device.Cpu && !options.exact && options.draftModel.isEmpty && options.assistantModel.isEmpty && options.projector.isEmpty,
      "paged Q8 tuning requires fast CUDA text generation")
    require(options.parallel >= 1 && options.parallel <= Transformer.MaxLogitRows, s"parallel must be 1 to ${Transformer.MaxLogitRows}")
    require(!options.prefixSharing.contains(false), "--paged-attention-at requires shared KV pages but --prefix-sharing is off")
    require(reach > 0 && reach <= options.contextSize, "requested history must fit in the context")
    if options.parallel == 1 || reach <= KvPages.BlockSize then say("Gather retained. This workload needs no multi-slot, cross-page calibration.")
    else
      val start = System.nanoTime()
      Using.resource(Engine.load(ref, options.copy(kvCacheType = KvCacheType.Q8, prefixSharing = Some(true)))) { engine =>
        engine.denseSaid.foreach(say)
        engine.expertsSaid.foreach(say)
        engine.tunePaged(reach, say)
      }
      say(f"Load and calibration took ${(System.nanoTime() - start) / 1e9}%.2f s.")

  private[scallama] def check(engine: Engine, reach: Int, say: String => Unit): Unit =
    require(engine.denseSaid.isEmpty, "paged attention tuning is unavailable on a dense split")
    require(engine.prefixSharing, Messages.sharingRefusal(engine.prefixSharingUnmet))
    say("This tuning trial uses shared KV pages.")
    engine.prefixSharingLeavesOut.foreach(what => say(s"For this trial, $what."))
    require(reach <= engine.contextSize, "requested history exceeds the model context")

  private[scallama] def measure(model: Transformer, tokenizer: Tokenizer, rows: Int, capacity: Int, reach: Int, say: String => Unit): Unit =
    val gpu = model.backend
    val lower = PagedQ8.lowerBound(reach)
    val upper = (2L * lower).min(capacity).toInt
    val steps = Steps.min(upper - lower)
    val first = reach.min(upper - steps + 1)
    if steps < 16 then say("Too few decode positions fit in this history band for a timing comparison.")
    else if gpu.pagedQ8Tuning.exists(_.settled(model.config.attention.toSeq.filter(_.kvHeads > 0).map(_.headDim))) then
      say("Nothing to measure: 8-bit pages of heads of 64, 80, 96, 128, 256 and 512 are always read through their page tables.")
    else gpu.pagedQ8Tuning.filter(_.select(rows, reach, direct = false)) match
      case None => say("No automatic Q8 paged choice is available for this configuration.")
      case Some(plan) =>
        say(s"${gpu.name}, $rows slots, visible positions $first to ${first + steps - 1}, routing band ${lower + 1} to ${2L * lower}")
        val slots = Vector.fill(rows)(model.newSession(capacity, paged = true, scallama.model.SessionCache.First, cuts = false, pages = false))
        val words = slots.indices.map(i => tokenizer.encode(s"Register $i lists a compass, river map, lantern and a numbered ticket."))
        val histories = words.map(ids => Input.tokens(Array.tabulate(first - 1)(i => ids(i % ids.length))))
        val input = slots.zip(words).map((s, ids) => s -> Array(Input.token(ids.last)))

        def route(direct: Boolean): Unit =
          require(plan.select(rows, reach, direct), "paged trial route unavailable")
          slots.foreach(_.truncate(first - 1))

        // Checks that every layer took the route under test. Otherwise a fast time of the other
        // route could make `direct` win.
        def checked[A](direct: Boolean, length: Int)(work: => A): A =
          val before = gpu.pagedAttentionUsage
          val result = work
          val after = gpu.pagedAttentionUsage
          val calls = length.toLong * model.config.layers
          require(after.batches - before.batches == (if direct then calls else 0L) &&
            after.directRows - before.directRows == (if direct then calls * rows else 0L) &&
            after.gatheredRows - before.gatheredRows == (if direct then 0L else calls * rows), "unexpected Q8 attention route during trial")
          result

        def logits(direct: Boolean): Seq[Array[Float]] =
          route(direct)
          checked(direct, 1)(model.evalTogether(input).map(_.clone()))

        def rate(direct: Boolean, length: Int): Double =
          route(direct)
          checked(direct, length) {
            val began = System.nanoTime()
            for _ <- 0 until length do model.evalTogetherTop(input, Sources.none, 1)
            rows * length / ((System.nanoTime() - began) / 1e9)
          }

        def prepare(shared: Boolean): Unit =
          slots.foreach(_.truncate(0))
          val prefix = (first - 1) / KvPages.BlockSize * KvPages.BlockSize
          for (s, lane) <- slots.zipWithIndex do
            val tail = if shared && lane > 0 then
              s.borrow(slots.head, histories.head, prefix)
              histories(lane).drop(prefix)
            else histories(lane)
            if tail.nonEmpty then s.eval(tail): Unit

        choose(plan, rows, reach, model.config.vocabSize, say, gpu.trialBasis)(prepare, logits) { kind =>
          for way <- Seq(false, true) do rate(way, steps)
          // Reverse the second pair so a warming card or JVM cannot win on order alone.
          val (g1, d1, d2, g2) = TrialReading.checked(() => model.backend.trialReading.withoutClocks) {
            (rate(false, steps), rate(true, steps), rate(true, steps), rate(false, steps))
          }(Comparison.disturbedPair.tupled)
          say(f"$kind tok/s, gather/direct $g1%.1f/$d1%.1f, direct/gather $d2%.1f/$g2%.1f, paired ratios ${d1 / g1}%.3f, ${d2 / g2}%.3f")
          winsBoth(g1, d1, d2, g2)
        }

  private[scallama] def choose(plan: PagedQ8Tuning, rows: Int, reach: Int, vocab: Int, say: String => Unit, basis: TrialReading.Result[Unit] = TrialReading.Result(()))(
      prepare: Boolean => Unit, logits: Boolean => Seq[Array[Float]],
  )(faster: String => Boolean): Unit =
    def save(direct: Boolean): String =
      val saved = plan.select(rows, reach, direct, keep = true)
      val name = if direct then "direct" else "gather"
      val where = if saved then "saved" else "cache write unavailable"
      s"$name $where"

    def trial(shared: Boolean): Option[Boolean] =
      prepare(shared)
      val kind = if shared then "shared prefix" else "independent prompts"
      val gather = logits(false)
      val direct = logits(true)
      val same = gather.zip(direct).forall((a, b) => a.indices.forall(i => a(i).isFinite && java.lang.Float.floatToRawIntBits(a(i)) == java.lang.Float.floatToRawIntBits(b(i))))
      // A mismatch disqualifies even a previously saved direct route, whatever happens next.
      val rejected = Option.unless(same)(save(false))
      say(s"$kind, ${rows.toLong * vocab} FP32 logits, full bits match = $same")
      rejected.foreach(say)
      Option.when(same)(faster(kind))

    try
      for independent <- trial(false); shared <- trial(true) do
        if basis.keep then say(save(independent && shared))
        else
          plan.select(rows, reach, false): Unit
          say("Using gather without saving it because load timings were incomplete.")
    catch case error: TrialReading.Disturbed =>
      plan.select(rows, reach, false): Unit
      say(s"Using gather without saving it after two attempts because ${error.getMessage}.")
