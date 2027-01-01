package scallama.simulation

import scala.concurrent.duration.*
import scala.util.Using
import java.nio.file.Path
import java.util.concurrent.{Callable, Executors}
import scala.jdk.CollectionConverters.*
import scallama.*
import scallama.sampling.SamplingParams

/** A draft saves passes and may not change what a model says. For an answer that is drawn and not the likeliest, that means:
  * with a seed it is the same with a drafter as without one, and without a seed every letter comes as often at every place.
  */
class SampledDraftsSuite extends CardSuite:
  override val cardLimit = 10.minutes

  private val Letters = 5
  private val Clients = 4
  private val Rounds  = 5
  private val Longest = 1.minute
  /** A processor that plays the card takes long for each pass. */
  private def answered(device: Device): Int = if device == Device.Cuda && SoftCard.present then 200 else 3000
  /** Two counts of one thing are so many standard deviations apart once in a billion runs. */
  private val Chance  = 6.0

  private def answers(engine: Engine, how: SamplingParams, seeds: Seq[Option[Long]]): Seq[CompletionResult] =
    Using.resource(Executors.newFixedThreadPool(Clients)) { pool =>
      // Each answer has a salt of its own. A layer that drafts goes on from a prompt it has read only if the first letter is the same again.
      pool.invokeAll(seeds.zipWithIndex.map((seed, i) => (() =>
        engine.complete(CompletionRequest(Prompt.Raw("abcabcab"), how.copy(seed = seed), maxTokens = Letters, pastEnd = true, cacheSalt = s"answer $i"))()
          .fold(refused => fail(s"refused: $refused"), identity)): Callable[CompletionResult]).asJava).asScala.map(_.get()).toSeq
    }

  private def counted(answers: Seq[CompletionResult], place: Int): Map[Char, Int] =
    answers.flatMap(_.text.lift(place)).groupMapReduce(identity)(_ => 1)(_ + _)

  /** How many standard deviations two counts of the same thing are apart: chi squared over the letters, which Wilson and Hilferty make a normal number. */
  private def apart(a: Map[Char, Int], b: Map[Char, Int]): Double =
    val (common, rare) = (a.keySet ++ b.keySet).toSeq.map(w => (a.getOrElse(w, 0), b.getOrElse(w, 0))).partition((x, y) => x + y >= 20)
    val bins    = common ++ Option.when(rare.nonEmpty)((rare.map(_._1).sum, rare.map(_._2).sum))
    val squares = bins.map((x, y) => math.pow(x - y, 2) / (x + y)).sum
    val free    = (bins.size - 1).max(1).toDouble
    (math.cbrt(squares / free) - (1 - 2 / (9 * free))) / math.sqrt(2 / (9 * free))

  /** Who drafts: a model that is often wrong, or the model for itself, which is never wrong and shows what a drafter keeps back. */
  private enum Drafter:
    case Other, Itself

  for
    family  <- Family.everyFamily
    device  <- Seq(Device.Cpu, Device.Cuda) if family.draftsOn(device) && (device == Device.Cuda || !family.cardOnly)
    drafter <- Drafter.values if drafter == Drafter.Other || !family.cardOnly && family.draft.isDefined
  do
    test(s"drafts leave the letters of a drawn answer as likely as they are: ${family.name} on $device, drafts of $drafter") {
      assume(device == Device.Cpu || Fixtures.hasCuda, "no CUDA device")
      def drafted(path: Path)(run: Option[String] => Unit): Unit =
        if drafter == Drafter.Itself then run(Some(path.toString)) else family.draft.fold(run(None))(_(small => run(Some(small.toString))))
      family.open { path => drafted(path) { small =>
        val count   = answered(device)
        val options = EngineOptions(device = device, contextSize = family.context, parallel = if family.assisted then 1 else Clients, promptLookup = false, prefixSharing = Some(false))
        // A drafter that is not sure stops: with a bound of twice an even share, which is among the likelihoods of the letters, it does so at some of them.
        def drafting(words: Int) = options.copy(assistantAsComes = true, adapting = false, draftModel = small, draftLength = 3, draftMinConfidence = 2f / words, assistantMinConfidence = 2f / words)
        Using.resource(Engine.load(path.toString, options)) { alone => Using.resource(Engine.load(path.toString, drafting(alone.tokenizer.vocabSize))) { beside =>
          // The layer of a model's own drafts only for answers from a short list of words.
          val open = SamplingParams(temperature = 1f, topK = if family.assisted then 40 else 0, topP = 1f)
          for how <- if device == Device.Cuda && SoftCard.present then Seq(open) else Seq(SamplingParams(), open) do
            // The sums of a card differ with the rows of a pass, so its answers part at a near tie.
            if device == Device.Cpu then
              val seeds = (1 to 200).map(n => Some(n.toLong))
              assertEquals(answers(beside, how, seeds).map(_.text), answers(alone, how, seeds).map(_.text), s"the same seeds, $how")
            // As many as the time allows, and then the same number with the drafter.
            val until  = Deadline.now + Longest
            val plain  = Iterator.continually(answers(alone, how, Seq.fill(count / Rounds)(None))).zipWithIndex.takeWhile((_, i) => i < Rounds && (i == 0 || until.hasTimeLeft())).flatMap(_._1).toSeq
            val helped = answers(beside, how, plain.map(_ => None))
            val (proposed, taken)  = (helped.map(_.draftedTokens).sum, helped.map(_.acceptedDraftTokens).sum)
            val (right, wrong)     = if family.untrained then (0, plain.size / 2) else (plain.size / 50, if drafter == Drafter.Itself then 0 else plain.size / 50)
            assert(taken >= right && proposed - taken >= wrong,
              s"of $proposed tokens drafted in ${plain.size} answers $taken were taken: too few to tell anything")
            for place <- 0 until Letters do
              val (a, b) = (counted(plain, place), counted(helped, place))
              assert(apart(a, b) < Chance, s"the letters at place $place, $how, $taken of $proposed taken:\n  alone  ${a.toSeq.sorted}\n  drafts ${b.toSeq.sorted}")
        } }
      } }
    }
