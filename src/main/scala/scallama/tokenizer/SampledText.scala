package scallama.tokenizer

/** A special token: its sampled vocabulary ID and its half-open UTF-16 interval. The
  * interval can extend beyond a chunk when delivery splits the token or a stop string cuts it.
  */
final case class SpecialToken(id: Int, from: Int, until: Int):
  private[scallama] def relativeTo(start: Int): SpecialToken = copy(from = from - start, until = until - start)

/** A decoded stream in sampling order. Every character outside a special token is ordinary. */
sealed abstract case class SampledText private (text: String, specials: Vector[SpecialToken]):
  /** UTF-16 offsets must fall between code points. A special token that is only partly in the
    * slice keeps its original interval.
    */
  def slice(from: Int, until: Int): SampledText =
    def splitsPair(at: Int) = at > 0 && at < text.length && Character.isSurrogatePair(text(at - 1), text(at))
    require(!splitsPair(from) && !splitsPair(until), "a sampled text slice splits a surrogate pair")
    val part = text.substring(from, until)
    if part.isEmpty then SampledText(part)
    else SampledText(part, specials.filter(s => s.from < until && s.until > from).map(_.relativeTo(from)))

  /** Calls `ordinary` for each run of ordinary text and `special` for each fragment of a
    * special token. A fragment on either side of a split still carries the token's identity.
    * Only the final fragment completes the token.
    */
  private[tokenizer] def visit(ordinary: String => Unit, special: (SpecialToken, String) => Unit): Unit =
    val end = specials.foldLeft(0) { (at, token) =>
      val from = token.from.max(0)
      val until = token.until.min(text.length)
      if at < from then ordinary(text.substring(at, from))
      if from < until then special(token, text.substring(from, until))
      until
    }
    if end < text.length then ordinary(text.substring(end))

object SampledText:
  def apply(text: String): SampledText = apply(text, Vector.empty)

  private[scallama] def apply(text: String, specials: Vector[SpecialToken]): SampledText =
    new SampledText(text, specials) {}

  /** The template's opening, with exactly the IDs used to encode caller names and controls. */
  private[scallama] def opening(parts: PromptText, tokenizer: Tokenizer): SampledText =
    val ids = tokenizer.encode(parts)
    val out = Vector.newBuilder[SpecialToken]
    val decoded = new StringBuilder
    val utf8 = Utf8Assembler()
    ids.foreach { id =>
      decoded ++= utf8.feed(tokenizer.rawBytes(id))
      if tokenizer.isSpecial(id) then out += tokenizer.span(id, decoded.length)
    }
    SampledText(decoded.result(), out.result())

/** Joins a special token that is split across callback boundaries. A stop-string cut or a
  * slice of a reply may expose only a fragment. Such characters can only be delivered as text.
  */
private[tokenizer] final class TokenFragments:
  private case class Pending(id: Int, length: Int, text: String)
  private var pending = Option.empty[Pending]

  def flush(ordinary: String => Unit): Unit =
    pending.foreach(p => ordinary(p.text))
    pending = None

  def read(chunk: SampledText)(ordinary: String => Unit, special: (Int, String) => Unit): Unit =
    chunk.visit(text => { flush(ordinary); ordinary(text) }, (token, part) =>
      val length = token.until - token.from
      val start = (-token.from).max(0)
      val before = pending.filter(p => p.id == token.id && p.length == length && p.text.length == start)
      if before.isEmpty then flush(ordinary)
      val text = before.fold(part)(_.text + part)
      pending = None
      if start > 0 && before.isEmpty then ordinary(part)
      else if text.length == length then special(token.id, text)
      else pending = Some(Pending(token.id, length, text))
    )
