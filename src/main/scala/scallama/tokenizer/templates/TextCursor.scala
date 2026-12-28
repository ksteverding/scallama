package scallama.tokenizer.templates

import scala.annotation.tailrec

/** A place in a text that is read from front to back. Each step returns the place behind what it
  * read, or `None` if something else stands there.
  */
private[templates] final case class TextCursor(text: String, at: Int = 0):
  /** This place, if nothing follows. */
  def end: Option[TextCursor] = Option.when(at == text.length)(this)

  /** The next place that is not white space. */
  def skipSpace: TextCursor =
    val next = text.indexWhere(!_.isWhitespace, at)
    copy(at = if next < 0 then text.length else next)

  /** The place behind `mark`, which has to stand here. */
  def past(mark: String): Option[TextCursor] = Option.when(text.startsWith(mark, at))(copy(at = at + mark.length))

  /** The text before the next `mark`, and the place behind that mark. */
  def upTo(mark: String): Option[(String, TextCursor)] =
    val found = text.indexOf(mark, at)
    Option.when(found >= 0)((text.substring(at, found), copy(at = found + mark.length)))

  /** Reads items one after the other until `end` fits. White space may stand before each of them. */
  def repeated[A](end: TextCursor => Option[TextCursor])(item: TextCursor => Option[(A, TextCursor)]): Option[(Vector[A], TextCursor)] =
    @tailrec def next(from: TextCursor, done: Vector[A]): Option[(Vector[A], TextCursor)] =
      val here = from.skipSpace
      end(here) match
        case Some(rest) => Some((done, rest))
        case None => item(here) match
          case Some((read, rest)) => next(rest, done :+ read)
          case None               => None
    next(this, Vector.empty)
