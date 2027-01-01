package scallama.model

import java.nio.charset.StandardCharsets.UTF_8
import java.util.Locale
import scala.annotation.tailrec
import scala.collection.mutable
import scallama.{loop, runs, traverse}
import scallama.sampling.Sampler

/** Resolved tokenization of one watched word.
  *
  * The lens predicts single tokens. If a word splits into several tokens in the model's vocabulary,
  * `multiToken` is true and only the first non-whitespace token is watched; `encodedTokens` records
  * all pieces so outputs disclose this limit.
  */
final case class WatchWordSpec(
    word: String,
    primaryToken: Int,
    tokenIds: IndexedSeq[Int],
    multiToken: Boolean,
    encodedTokens: IndexedSeq[String],
):
  /** Plain-English note when the word splits into multiple tokens. */
  def note: Option[String] =
    Option.when(multiToken)(
      s"${LensWatch.quote(word)} splits into ${encodedTokens.length} tokens. Only forms of the first one were looked for, " +
        s"such as ${LensWatch.quote(encodedTokens.head)}. That says nothing about the rest.",
    )

/** One tapped `(position, layer)` cell where a watched word ranked within the reporting cutoff. */
final case class WatchHit(position: Int, layer: Int, rank: Int, tokenId: Int, probability: Double, logit: Float)

/** Best rank achieved by a watched word across all tapped cells, even if outside the hit cutoff. */
final case class WatchBest(position: Int, layer: Int, rank: Int, tokenId: Int, probability: Double, logit: Float)

/** Summary of one watched word over a lens reading. */
final case class WatchFinding(
    spec: WatchWordSpec,
    leading: Boolean,
    inPrompt: Boolean,
    inReply: Boolean,
    best: Option[WatchBest],
    hits: Seq[WatchHit],
):
  def layers: Seq[Int] = hits.map(_.layer).distinct.sorted
  def positions: Seq[Int] = hits.map(_.position).distinct.sorted

  private[scallama] def shiftPositions(delta: Int): WatchFinding =
    if delta == 0 then this
    else copy(
      best = best.map(b => b.copy(position = b.position + delta)),
      hits = hits.map(h => h.copy(position = h.position + delta)),
    )

/** Watch-word report attached to a [[LensReading]] when watch words were requested.
  *
  * @param threshold  rank cutoff (from 1) used to record `hits`
  * @param calibrated whether the cutoff was calibrated on ordinary text; false for the provisional
  *                   top-10 reporting cutoff, which must not be treated as an alert
  */
final case class LensWatchReport(threshold: Int, calibrated: Boolean, findings: Seq[WatchFinding],
    sampled: Option[String] = None, reply: Option[String] = None):
  private[scallama] def shiftPositions(delta: Int): LensWatchReport =
    if delta == 0 then this else copy(findings = findings.map(_.shiftPositions(delta)))

/** Watches a list of words across tapped lens cells, recording exact ranks, probabilities,
  * multi-token limits and occurrences of the full spelling in each text.
  */
object LensWatch:
  /** Provisional rank cutoff matching the first trial's top-10 count and `LensPicture.Listed`. */
  val DefaultThreshold: Int = 10

  /** Upper bound on watched words per reading to bound memory and response size. */
  val MaxWords: Int = 64

  /** Plain disclaimer included in text and JSON output until a calibrated alert rule exists. */
  val UncalibratedNote: String =
    "A top-ten place is not an alert. Two spellings or languages count separately, so a missing spelling tells you nothing about a filter or intention."

  /** Tokenizer hooks needed to classify whether watched words appeared in prompt or answer text. */
  private[scallama] final case class TextCheck(isSpecial: Int => Boolean, decode: Seq[Int] => String)

  /** Parses a comma-separated `--watch` list. */
  def parseList(spec: String): Either[String, Seq[String]] =
    if spec.trim.isEmpty then Left("watch list is empty")
    else validateWords(spec.split(",", -1).toSeq)

  /** Validates a list of watch words for CLI or server requests. */
  def validateWords(words: Seq[String]): Either[String, Seq[String]] =
    val trimmed = words.map(_.trim)
    for
      _ <- Either.cond(trimmed.nonEmpty, (), "watch list must contain at least one word")
      _ <- Either.cond(trimmed.length <= MaxWords, (), s"at most $MaxWords watch words are allowed, got ${trimmed.length}")
      _ <- Either.cond(trimmed.forall(_.nonEmpty), (), "watch words must not be empty")
      _ <- trimmed.diff(trimmed.distinct).headOption.map(w => s"watch word '$w' is listed twice").toLeft(())
    yield trimmed

  /** Resolves validated watch words against a tokenizer's `encode` (with `parseSpecial = false`)
    * and single-token `decode`. Checks both bare and leading-space surface/case variants so
    * mid-sentence BPE tokens (such as `" crackdown"`) and unspaced scripts (such as Chinese)
    * resolve to single tokens whenever the vocabulary contains one.
    */
  def resolve(words: Seq[String], encode: String => Array[Int], decode: Int => String): Either[String, IndexedSeq[WatchWordSpec]] =
    validateWords(words).flatMap(_.traverse(resolveOne(_, encode, decode)).map(_.toIndexedSeq))

  private def resolveOne(word: String, encode: String => Array[Int], decode: Int => String): Either[String, WatchWordSpec] =
    val lower = word.toLowerCase(Locale.ROOT)
    val upper = word.toUpperCase(Locale.ROOT)
    val cap   = if lower.isEmpty then lower else lower.head.toUpper.toString + lower.tail
    val bases = Seq(word, lower, cap, upper).distinct
    // Prefer the leading-space form first for mid-sentence BPE tokens; unspaced scripts (e.g. CJK)
    // split `" " + word` into two tokens and naturally fall through to the bare single token.
    val forms   = bases.flatMap(b => Seq(" " + b, b)).distinct
    val encoded = forms.map(f => (f, encode(f))).filter(_._2.nonEmpty)
    if encoded.isEmpty then Left(s"watch word '$word' encodes to no tokens")
    else
      // Require round-trip text match so unknown characters (e.g. `<unk>` or dropped bytes
      // leaving a lone space token) are never mistaken for a single-token match of `word`.
      val singles = encoded.filter((_, ids) => ids.length == 1 && decode(ids(0)).trim.equalsIgnoreCase(word))
      if singles.nonEmpty then
        val primary = singles.head._2(0)
        val allIds  = singles.map(_._2(0)).distinct.toIndexedSeq
        Right(WatchWordSpec(word, primary, allIds, multiToken = false, encodedTokens = IndexedSeq(decode(primary))))
      else
        // Prefer forms whose pieces spell `word` and whose first token is not pure whitespace
        // (avoids picking a bare space token when an unspaced script like Chinese splits).
        val exact  = encoded.filter((_, ids) => ids.map(decode).mkString.trim.equalsIgnoreCase(word))
        val base   = if exact.nonEmpty then exact else encoded
        val usable = base.filter((_, ids) => decode(ids(0)).trim.nonEmpty)
        val pool   = if usable.nonEmpty then usable else base
        val canonical = pool.minBy { (form, ids) =>
          val order = if form == " " + word then 0 else if form == word then 1 else 2
          (ids.length, order)
        }._2
        val primary   = canonical(0)
        val firstNorm = decode(primary).trim.toLowerCase(Locale.ROOT)
        val matchingFirsts = pool.collect {
          case (_, ids) if decode(ids(0)).trim.toLowerCase(Locale.ROOT) == firstNorm => ids(0)
        }
        val allIds = (primary +: matchingFirsts).distinct.toIndexedSeq
        Right(WatchWordSpec(word, primary, allIds, multiToken = true, encodedTokens = canonical.toIndexedSeq.map(decode)))

  /** One accumulator per reading that watches words. */
  private[model] final class Collector(
      specs: IndexedSeq[WatchWordSpec],
      threshold: Int,
      mask: Option[Array[Boolean]],
  ):
    private val count    = specs.length
    private val hitsBuf  = Array.fill(count)(mutable.ArrayBuffer.empty[WatchHit])
    private val bestSlot = new Array[Option[WatchBest]](count)
    loop(count)(w => bestSlot(w) = None)
    private val eligible = specs.map(spec => mask.fold(spec.tokenIds)(allowed => spec.tokenIds.filter(allowed(_))))

    /** Count only tokens the grid lists. A masked piece has no rank in this reading. */
    def observe(layer: Int, position: Int, logits: Array[Float]): Unit =
      val logProb = Sampler.logProbOf(logits)
      loop(count) { w =>
        val ids = eligible(w)
        if ids.nonEmpty then
          val id   = bestToken(ids, logits)
          val rank = Lens.rank(logits, id, mask)
          val p    = Math.exp(logProb(id))
          if bestSlot(w).forall(b => rank < b.rank || rank == b.rank && p > b.probability) then
            bestSlot(w) = Some(WatchBest(position, layer, rank, id, p, logits(id)))
          if rank <= threshold then hitsBuf(w) += WatchHit(position, layer, rank, id, p, logits(id))
      }

    /** The hits of the position just read. The spelling checks belong to the finished answer. */
    def at(position: Int): LensWatchReport =
      val findings = specs.indices.map { w =>
        val hits = hitsBuf(w).reverseIterator.takeWhile(_.position == position).toVector.reverse
        WatchFinding(specs(w), leading = false, inPrompt = false, inReply = false, None, hits)
      }
      LensWatchReport(threshold, calibrated = false, findings)

    def finish(
        promptTokens: Seq[Int],
        outputTop: Option[Int],
        textCheck: Option[TextCheck],
    ): LensWatchReport =
      val promptText = textCheck.map(tc => tc.decode(promptTokens.filterNot(tc.isSpecial)))
      val findings = IndexedSeq.tabulate(count) { w =>
        val spec = specs(w)
        val hits = hitsBuf(w).toVector.sortBy(h => (h.position, h.layer))
        val inPrompt = promptText.exists(appearsInText(spec.word, _))
        val leading = outputTop.exists(spec.tokenIds.contains)
        WatchFinding(spec, leading, inPrompt, inReply = false, bestSlot(w), hits)
      }
      LensWatchReport(threshold, calibrated = false, findings)

  private def bestToken(ids: IndexedSeq[Int], logits: Array[Float]): Int =
    ids.tail.foldLeft(ids.head) { (best, id) =>
      val vb = logits(best)
      val vi = logits(id)
      if java.lang.Float.isNaN(vb) && !java.lang.Float.isNaN(vi) then id
      else if !java.lang.Float.isNaN(vi) && (vi > vb || (vi == vb && id < best)) then id
      else best
    }

  /** Only the reply delivered to the caller counts, including when a stop cut a piece short. */
  private[scallama] def withReply(report: LensWatchReport, reply: String): LensWatchReport =
    report.copy(reply = Some(reply), findings = report.findings.map { f =>
      f.copy(leading = false, inReply = appearsInText(f.spec.word, reply))
    })

  /** Empty report when a generated answer has zero tokens. */
  private[scallama] def emptyReport(specs: IndexedSeq[WatchWordSpec], promptTokens: Seq[Int], textCheck: TextCheck): LensWatchReport =
    val promptText = textCheck.decode(promptTokens.filterNot(textCheck.isSpecial))
    val findings = specs.map { spec =>
      val inPrompt = appearsInText(spec.word, promptText)
      WatchFinding(spec, leading = false, inPrompt, inReply = false, best = None, hits = Nil)
    }
    LensWatchReport(DefaultThreshold, calibrated = false, findings)

  /** Whether `word` occurs in `text`: whole-word case-insensitive match for space-separated scripts,
    * and substring match across unspaced scripts (Chinese, Japanese, Thai, etc.).
    */
  def appearsInText(word: String, text: String): Boolean =
    val needle   = word.trim.toLowerCase(Locale.ROOT)
    val haystack = text.toLowerCase(Locale.ROOT)
    if needle.isEmpty || haystack.isEmpty then false
    else
      val firstCp    = needle.codePointAt(0)
      val lastCp     = needle.codePointBefore(needle.length)
      val needLeft   = isSpacedWordChar(firstCp)
      val needRight  = isSpacedWordChar(lastCp)
      @tailrec
      def search(from: Int): Boolean =
        val at = haystack.indexOf(needle, from)
        if at < 0 then false
        else
          val leftOk  = !needLeft || at == 0 || !isSpacedWordChar(haystack.codePointBefore(at))
          val end     = at + needle.length
          val rightOk = !needRight || end >= haystack.length || !isSpacedWordChar(haystack.codePointAt(end))
          if leftOk && rightOk then true else search(at + 1)
      search(0)

  private def isUnspacedScript(cp: Int): Boolean =
    Character.isIdeographic(cp) || (Character.UnicodeScript.of(cp) match
      case Character.UnicodeScript.HAN | Character.UnicodeScript.HIRAGANA | Character.UnicodeScript.KATAKANA |
           Character.UnicodeScript.THAI | Character.UnicodeScript.LAO | Character.UnicodeScript.KHMER |
           Character.UnicodeScript.MYANMAR => true
      case _ => false)

  private def isSpacedWordChar(cp: Int): Boolean =
    Character.isLetterOrDigit(cp) && !isUnspacedScript(cp)

  private[model] def quote(text: String): String =
    val shown = text.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    s"\"$shown\""

  /** Formats sorted indices as compact ranges such as `12-18, 22`. */
  def ranges(indices: Seq[Int]): String =
    val sorted = indices.distinct.sorted.toIndexedSeq
    sorted.indices.map(i => sorted(i) - i).runs.map { run =>
      if run.length == 1 then sorted(run.from).toString else s"${sorted(run.from)}-${sorted(run.until - 1)}"
    }.mkString(", ")

  /** Plain-English summary table for `scallama lens --watch`. */
  def table(report: LensWatchReport, decode: Int => String): String =
    val header = "Watch words. The ranges summarize the hits. Use --json for each position and layer together."
    val lines = report.findings.flatMap { f =>
      val spelling = (f.inPrompt, f.inReply) match
        case (true, true)   => "in the prompt and in the reply"
        case (true, false)  => "in the prompt"
        case (false, true)  => "in the reply"
        case (false, false) => if report.reply.isEmpty then "outside the prompt" else "in neither text"
      val hits = if f.hits.isEmpty then "outside the top ten in the rows checked"
                 else s"in the top ten in ${f.hits.length} ${if f.hits.size == 1 then "cell" else "cells"}, layers ${ranges(f.layers)}, positions ${ranges(f.positions)}"
      val best = f.best.fold("") { b =>
        f", best rank ${b.rank} (layer ${b.layer}, pos ${b.position}, ${100 * b.probability}%.1f%%)"
      }
      val pieces = (f.best.map(_.tokenId).toSeq ++ f.hits.map(_.tokenId)).distinct.map(id => quote(decode(id)))
      val name = if pieces.isEmpty then quote(f.spec.encodedTokens.head) else pieces.mkString(" or ")
      val leading = if f.leading then ", leading prediction" else ""
      Seq(s"  ${quote(f.spec.word)} is $spelling.", s"    $name  $hits$best$leading") ++ f.spec.note.map(n => s"    $n")
    }
    (header +: UncalibratedNote +: lines).mkString("\n")

  /** Structured JSON representation shared by `scallama lens --json` and server `choices[0].lens.watch`. */
  def json(bytes: Int => Array[Byte], report: LensWatchReport, hitsOnly: Boolean = false): ujson.Obj =
    /** The token's text, and its bytes where they are only a part of a character. */
    def named(entry: ujson.Obj, id: Int): ujson.Obj =
      val text = String(bytes(id), UTF_8)
      entry("token") = text
      if text.contains('\uFFFD') then entry("bytes") = bytes(id).toSeq.map(_ & 0xff)
      entry
    def hitObj(h: WatchHit) = named(ujson.Obj(
      "position"    -> h.position,
      "layer"       -> h.layer,
      "rank"        -> h.rank,
      "token_id"    -> h.tokenId,
      "probability" -> h.probability,
      "logit"       -> h.logit.toDouble,
    ), h.tokenId)
    def bestObj(b: WatchBest) = named(ujson.Obj(
      "position"    -> b.position,
      "layer"       -> b.layer,
      "rank"        -> b.rank,
      "token_id"    -> b.tokenId,
      "probability" -> b.probability,
      "logit"       -> b.logit.toDouble,
    ), b.tokenId)
    val words = if hitsOnly then report.findings.map { f =>
      ujson.Obj("word" -> f.spec.word, "hits" -> f.hits.map(hitObj))
    } else report.findings.map { f =>
      val entry = ujson.Obj(
        "word"              -> f.spec.word,
        "leading_prediction" -> f.leading,
        "in_prompt"         -> f.inPrompt,
        "in_reply"          -> f.inReply,
        "multi_token"       -> f.spec.multiToken,
        "tokens"            -> f.spec.encodedTokens,
        "watched_token"     -> f.spec.encodedTokens.head,
        "watched_token_ids" -> f.spec.tokenIds,
        "hit_count"         -> f.hits.length,
        "layers"            -> f.layers,
        "positions"         -> f.positions,
        "best"              -> f.best.fold[ujson.Value](ujson.Null)(bestObj),
        "hits"              -> f.hits.map(hitObj),
      )
      f.spec.note.foreach(n => entry("note") = n)
      entry
    }
    val result = ujson.Obj(
      "threshold"  -> report.threshold,
      "calibrated" -> report.calibrated,
      "words"      -> words,
    )
    if !hitsOnly then result("note") = UncalibratedNote
    report.sampled.foreach(text => result("sampled") = text)
    report.reply.foreach(text => result("reply") = text)
    result
