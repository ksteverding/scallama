package scallama.tokenizer

import templates.Harmony
import java.util.regex.Pattern

/** A small vocabulary for constructing sampled transcripts independently of the reader. */
private[scallama] object HarmonySamples:
  val ids = Harmony.frameTokens.zipWithIndex.toMap
  val controls = ids.map(_.swap)
  private val marker = Harmony.frameTokens.map(Pattern.quote).mkString("|").r

  def sampled(tokens: Seq[(String, Boolean)]): SampledText =
    val text = new StringBuilder
    val spans = Vector.newBuilder[SpecialToken]
    tokens.foreach { (word, special) =>
      val from = text.length
      text ++= word
      if special then spans += SpecialToken(ids(word), from, text.length)
    }
    SampledText(text.result(), spans.result())

  // Only the fixture author's template literals designate special IDs.
  def template(text: String): SampledText =
    SampledText(text, marker.findAllMatchIn(text).map(m => SpecialToken(ids(m.matched), m.start, m.end)).toVector)

  def header(before: String, name: String, after: String): SampledText =
    val start = template(before)
    val rest = template(after)
    SampledText(before + name + after, start.specials ++ rest.specials.map(_.relativeTo(-before.length - name.length)))

  def feed(reader: ResponseReader, input: SampledText, width: Int): Seq[ResponseEvent] =
    (0 until input.text.length by width).flatMap(at => reader.feed(input.slice(at, (at + width).min(input.text.length))))
