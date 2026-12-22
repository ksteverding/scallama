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
  * to one: the most recent earlier occurrence wins, and it must end before the suffix itself
  * (start at most `L - n - 1`). The tokens after it, as far as they are written (up to `L`) and
  * never more than the pass has room to check, are the draft — which may reach behind `L`, into
  * what the request has already written: that is what makes a single token (`n` = 1) draft
  * behind text that repeats with a short period, as tool calls and JSON answers do. No
  * occurrence: no draft, and the request goes on as without one.
  */
private[scallama] object PromptLookup:
  /** The most requests of a pass that lookup drafts for, or none where it is off: the engine's
    * choice is a model without experts and at most `FewRequests` (measured 8 December 2026,
    * `docs/performance.md`): edits and rag gained 35 to 52 % with one or two requests on dense
    * models, four requests lost on a fast card, and a mixture of experts lost everywhere, as
    * drafted rows call on more experts. It is none for what `bench` and `tune` measure: their
    * requests write on past the model's end, where the text repeats, and drafting from it gave
    * llama3.1:8b 529 tokens/s on an RTX 4090 that serves 170. `SCALLAMA_LOOKUP=1` drafts for
    * every model and pass, `0` for none. Tests and callers that build a scheduler themselves
    * say it as parameters.
    */
  def chosen(config: ModelConfig, setting: Option[String] = sys.env.get("SCALLAMA_LOOKUP"), measuring: Measuring = Measuring.AsKept): Option[Int] = setting match
    case Some("1") => Some(Int.MaxValue)
    case Some("0") => None
    case _ => Option.when(config.experts.isEmpty && measuring == Measuring.AsKept)(FewRequests)

  /** Requests a pass may hold for lookup to draft by the engine's choice. */
  val FewRequests = 2

  /** Most tokens a lookup burst drafts: the verify pass checks one pending token plus its
    * proposals, and its room is shared with the other requests of the pass.
    */
  val Most = 8

  /** The longest n-gram looked up, with backoff to the shorter ones down to a single token. */
  val Longest = 4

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
          if start >= 0 then found(n)(key(start, n)) = start
      }

    /** The key of the n-gram of length `n` that starts at `start`. */
    private def key(start: Int, n: Int): Long = n match
      case 1 => sequence(start).toLong
      case 2 => (sequence(start).toLong << 32) | (sequence(start + 1).toLong & 0xffffffffL)
      case _ => (start until start + n).foldLeft(n.toLong * 0x51ed270b5232b1c3L)((mixed, at) => (mixed ^ sequence(at)) * 0xff51afd7ed558ccdL)

    /** Whether the n-gram at `start` is the one at `at`, token by token. */
    private def same(start: Int, at: Int, n: Int): Boolean =
      (0 until n).forall(i => sequence(start + i) == sequence(at + i))

    /** The draft for the next token: the tokens after the most recent earlier occurrence of the
      * end of the sequence, at most `k` of them. None where no n-gram of the sequence's end
      * has occurred before.
      */
    def draft(k: Int): Option[Array[Int]] =
      val limit = sequence.length
      (Math.min(Longest, limit) to 1 by -1).iterator.flatMap { n =>
        val start = found(n).getOrElse(key(limit - n, n), -1)
        if start >= 0 && same(start, limit - n, n) then
          val from = start + n
          Some(sequence.slice(from, Math.min(from + k, limit)).toArray)
        else None
      }.nextOption()
