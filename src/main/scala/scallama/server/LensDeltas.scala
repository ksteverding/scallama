package scallama.server

import java.nio.charset.StandardCharsets.{ISO_8859_1, UTF_8}
import scallama.ResponseMemory
import scallama.model.{GeneratedLens, LensReading}
import scallama.tokenizer.{JsonToolStream, ResponseEvent, Tokenizer}
import scala.collection.mutable

/** The HTTP writer owns these positions until their text goes out. Compare bytes, since a
  * token can be half a character, and a chat template can discard part of a token. Each
  * byte is one character in the search buffer, including when the UTF-8 is incomplete.
  */
private[server] final class LensDeltas(tokenizer: Tokenizer, name: Option[String], forced: Boolean):
  private case class Span(from: Long, until: Long, reading: LensReading)
  private val waiting = mutable.ArrayDeque.empty[Span]
  // A forced tool starts with a brace the server supplied, before the first sampled byte.
  private val bytes = new StringBuilder(if forced then "{" else "")
  private val released = new StringBuilder

  // The reader can choose the original call even after a second answer has been written.
  private val retry = mutable.ArrayBuffer.empty[(Seq[LensReading], String)]
  def add(rows: Seq[LensReading], text: String, original: Boolean): Unit =
    if original then
      append(rows)
      released ++= String(text.getBytes(UTF_8), ISO_8859_1)
    else retry += rows -> text

  private def release(rows: Iterator[LensReading]): Unit =
    ResponseMemory.current.foreach(_.charge(-rows.map(GeneratedLens.buffered).sum))

  def useRetry(): Unit =
    release(waiting.iterator.map(_.reading))
    waiting.clear()
    bytes.clear()
    released.clear()
    retry.foreach((rows, text) => add(rows, text, original = true))
    retry.clear()

  def finish(): Unit =
    release(waiting.iterator.map(_.reading) ++ retry.iterator.flatMap(_._1))
    waiting.clear()
    retry.clear()

  private def append(rows: Seq[LensReading]): Unit = rows.foreach { row =>
    val token = String(tokenizer.rawBytes(row.answer.get.head), ISO_8859_1)
    val from = waiting.lastOption.fold(0L)(_.until)
    bytes ++= token
    waiting += Span(from, from + token.length, row)
  }

  private def take(text: String, toolName: Boolean = false): Seq[LensReading] =
    val sent = String(text.getBytes(UTF_8), ISO_8859_1)
    // The reader can drop a marker containing the same letters as the following text.
    // Search only what the stop filter released. A held suffix can repeat those letters too.
    val header = if toolName then JsonToolStream.nameAt(released, sent) else None
    val start = header.getOrElse {
      if released.startsWith(sent) then 0
      else if released.endsWith(sent) then released.length - sent.length
      else released.indexOf(sent)
    }
    if sent.isEmpty || start < 0 || waiting.isEmpty || !bytes.startsWith(sent, start) then Nil
    else
      val from = waiting.last.until - bytes.length + start
      val end = from + sent.length
      // A gap is syntax the reader consumed. A token across it cannot be shown in full.
      val done = waiting.removeHeadWhile(s => s.until <= end || start > 0 && s.from < from)
      released.delete(0, start + sent.length)
      bytes.delete(0, start + sent.length)
      release(done.iterator.map(_.reading))
      done.collect { case s if (start == 0 || s.from >= from) && s.until <= end && s.from < s.until => s.reading }.toVector

  def write(event: ResponseEvent)(send: Option[ujson.Obj] => Unit): Unit =
    val rows = event match
      case ResponseEvent.Content(text) => take(text)
      case ResponseEvent.Reasoning(text) => take(text)
      case ResponseEvent.Commentary(text) => take(text)
      case ResponseEvent.Arguments(text) => take(text)
      case ResponseEvent.CallStart(tool) => if forced then Nil else take(tool, toolName = true)
      case ResponseEvent.Calls(calls) => calls.flatMap(c => take(c.name, toolName = true) ++ take(c.argumentsJson))
      case ResponseEvent.CallEnd(_) => Nil
    if rows.isEmpty then send(None)
    else
      val watch = rows.head.watch.map { first =>
        val hits = rows.flatMap(_.watch.toSeq.flatMap(_.findings)).groupMap(_.spec.word)(_.hits)
        first.copy(findings = first.findings.map(f => f.copy(hits = hits(f.spec.word).flatten)))
      }
      val reading = rows.head.copy(cells = rows.flatMap(_.cells), answer = Some(rows.flatMap(_.answer.get)), watch = watch)
      def emit() = send(Some(LensOption.content(tokenizer, reading, name, live = true)))
      ResponseMemory.current.fold(emit())(_.writing(GeneratedLens.buffered(reading))(emit()))
