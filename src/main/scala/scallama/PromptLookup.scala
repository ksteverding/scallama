package scallama

import scala.collection.mutable
import scallama.backend.Measuring
import scallama.model.ModelConfig

/** Prompt-lookup drafting, as `research/experiments/model-routing/lookup_sim.py` measured it:
  * where a request's own text repeats (a file the answer edits, a passage the answer quotes),
  * what followed the same words earlier is proposed again, and the model's pass checks it as
  * any draft. No second model runs; the proposals cost a lookup in a table the request's
  * tokens fill as they are written, which is why it is kept per request instead of the text
  * being searched again at every step.
  *
  * At a point `L` of a request's sequence (its prompt and every token written, the pending one
  * included) the longest n-gram that has occurred before is tried first, from four tokens down
  * to one. An occurrence must end before the suffix itself (start at most `L - n - 1`). Of the
  * latest few the one wins that has the most tokens before it in common with the end, the most
  * recent among equals: where a file is written out again with changes, the latest place with the
  * same four tokens was right 15% of the time where others had gone on differently, the one with
  * the most in common 96%. The tokens after it, as far as they are written (up to `L`) and
  * never more than the pass has room to check, are the draft — which may reach behind `L`, into
  * what the request has already written: that is what makes a single token (`n` = 1) draft
  * behind text that repeats with a short period, as tool calls and JSON answers do. No
  * occurrence: no draft, and the request goes on as without one.
  *
  * Drafting so is Saxena's prompt lookup decoding (2023); that the latest few places are compared by
  * the context they share was learned from qwen4_fast (`NOTICE`).
  */
private[scallama] object PromptLookup:
  /** The most requests of a pass that lookup drafts for, or none where it is off: the engine's
    * choice is at most `FewRequests` for a model without experts (measured 8 December 2026,
    * `docs/performance.md`: edits and documents gain with one or two requests, four requests
    * lost on a fast card) and for one whose layers remember, with experts or without: such a model is
    * drafted for while a request is alone (`LookupDrafting`). For other mixtures of experts it is off:
    * qwen3:30b lost 6 to 16 % then, as drafted rows call on more experts. It is none for what `bench`
    * and `tune` measure: their
    * requests write on past the model's end, where the text repeats, and drafting from it gave
    * llama3.1:8b 529 tokens/s on an RTX 4090 that serves 170. `SCALLAMA_LOOKUP=1` drafts for
    * every model and pass, `0` for none. Tests and callers that build a scheduler themselves
    * say it as parameters.
    */
  def chosen(config: ModelConfig, setting: Option[String] = sys.env.get("SCALLAMA_LOOKUP"), measuring: Measuring = Measuring.AsKept): Option[Int] = setting match
    case Some("1") => Some(Int.MaxValue)
    case Some("0") => None
    case _ => Option.when((config.experts.isEmpty || config.remembers) && measuring == Measuring.AsKept)(FewRequests)

  /** Requests a pass may hold for lookup to draft by the engine's choice. */
  val FewRequests = 2

  /** Most tokens a lookup burst drafts: the verify pass checks one pending token plus its
    * proposals, and its room is shared with the other requests of the pass.
    */
  val Most = 8

  /** The longest n-gram looked up, with backoff to the shorter ones down to a single token. */
  val Longest = 4

  /** What followed the place that the end of a text repeats.
    *
    * @param trust its class by how likely that is to come again, the most likely last
    */
  final case class Proposal(tokens: Array[Int], trust: Int)

  /** The latest occurrences of an n-gram that are compared, and over how many tokens. */
  private val Places = 8
  private val Reach  = 16

  /** Classes of proposals, whose gates learn apart (`LookupDrafting`). */
  val Trusts = 4

  /** The class of a proposal from a place with `common` tokens in common with the end, where other places went on
    * differently (`split`) or not. In greedy answers of Qwen4 that change files and answer from pages the next token
    * was right for 14 to 38% of the first class, 34 to 57% of the second, 47 to 87% of the third and 81 to 100% of the
    * last; in free writing long matches hardly occur.
    */
  private def trust(common: Int, split: Boolean): Int =
    if common > 8 || common > 4 && !split then 3
    else if common > 1 && !split then 2
    else if common > 4 || !split then 1
    else 0

  /** One request's n-grams over its sequence so far: for each length `n`, the most recent start
    * of every n-gram that ends far enough behind. A token appended at position `p` registers
    * the n-gram that starts at `p - n` for each `n`, which is exactly what a rescan of the
    * whole text would find, without walking it again.
    *
    * The keys of lengths three and four are hashes, and the tokens behind a found start are
    * compared before its draft is taken: a collision can only lose a draft, never propose a
    * token the text does not have. Lengths one and two pack their tokens exactly.
    */
  private[scallama] final class Index(seed: Array[Int]):
    /** The request's sequence: its prompt, then every token written. */
    private val sequence = mutable.ArrayBuffer.empty[Int]
    private val found    = Array.fill(Longest + 1)(mutable.LongMap.empty[Int])
    /** For the n-gram at each start, the start of the one like it before that, or -1. */
    private val earlier  = Array.fill(Longest + 1)(mutable.ArrayBuffer.empty[Int])
    add(seed)

    /** How many tokens the index has, prompt and written. */
    def length: Int = sequence.length

    /** The tokens written since the index was made, in order. */
    def add(written: IterableOnce[Int]): Unit =
      val first = sequence.length
      sequence ++= written
      loop(first, sequence.length, 1) { at =>
        for n <- 1 to Longest do
          val start = at - n
          if start >= 0 then
            val name = key(start, n)
            earlier(n) += found(n).getOrElse(name, -1)
            found(n)(name) = start
      }

    /** The key of the n-gram of length `n` that starts at `start`. */
    private def key(start: Int, n: Int): Long = n match
      case 1 => sequence(start).toLong
      case 2 => (sequence(start).toLong << 32) | (sequence(start + 1).toLong & 0xffffffffL)
      case _ => (start until start + n).foldLeft(n.toLong * 0x51ed270b5232b1c3L)((mixed, at) => (mixed ^ sequence(at)) * 0xff51afd7ed558ccdL)

    /** Whether the n-gram at `start` is the one at `at`, token by token. */
    private def same(start: Int, at: Int, n: Int): Boolean =
      (0 until n).forall(i => sequence(start + i) == sequence(at + i))

    /** How many tokens before `at` are those before the end of the sequence, `Reach` at most. */
    private def common(at: Int): Int =
      val limit = sequence.length
      (1 to Math.min(at, Reach)).iterator.takeWhile(back => sequence(at - back) == sequence(limit - back)).size

    /** The draft for the next token: at most `k` of the tokens after the earlier occurrence of the
      * end of the sequence that has the most in common with it. None where no n-gram of the
      * sequence's end has occurred before.
      */
    def draft(k: Int): Option[Proposal] =
      val limit = sequence.length
      (Math.min(Longest, limit) to 1 by -1).iterator.map { n =>
        // The places behind the latest occurrences, the most recent first.
        Iterator.iterate(found(n).getOrElse(key(limit - n, n), -1))(earlier(n)).takeWhile(_ >= 0).take(Places)
          .filter(same(_, limit - n, n)).map(_ + n).toVector
      }.find(_.nonEmpty).map { places =>
        val (from, shared) = places.map(at => at -> common(at)).maxBy(_._2)
        Proposal(sequence.slice(from, Math.min(from + k, limit)).toArray, trust(shared, split = places.exists(at => sequence(at) != sequence(from))))
      }
