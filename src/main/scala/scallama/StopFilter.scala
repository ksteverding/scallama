package scallama

import scala.annotation.tailrec
import java.util.Arrays

/** Stops at the first completed stop string. When matches end together, the one with the
  * earliest start is used.
  */
final class StopFilter(stops: Seq[String]):
  import StopFilter.{Passed, Pattern}

  private val active = stops.iterator.filter(_.nonEmpty).map(Pattern(_)).toVector
  // Each position tracks the prefix of that pattern at the end of the decoded stream.
  private val matched = new Array[Int](active.size)
  private val held = new java.lang.StringBuilder

  private def complete(i: Int): Boolean = matched(i) == active(i).text.length
  private def stopped: Boolean = active.indices.exists(complete)
  private[scallama] def pendingLength: Int = held.length

  /** Which stop string matched, if one did. */
  def matchedStop: Option[String] =
    active.indices.filter(complete).maxByOption(i => (matched(i), -i)).map(i => active(i).text)

  /** Takes more text and passes on what is safe to emit. */
  def feed(text: String): Passed =
    if active.isEmpty then Passed(text, stopped = false)
    else if stopped then Passed("", stopped = true)
    else
      val stopIndex = text.indices.find { at =>
        loop(active.size)(i => matched(i) = active(i).advance(matched(i), text(at)))
        stopped
      }
      stopIndex match
        case Some(at) =>
          held.append(text, 0, at + 1)
          val longest = active.indices.filter(complete).map(i => matched(i)).max
          val safe = held.substring(0, held.length - longest)
          held.setLength(0)
          Passed(safe, stopped = true)
        case None =>
          held.append(text)
          val count = held.length - matched.max
          val safe = held.substring(0, count)
          held.delete(0, count)
          Passed(safe, stopped = false)

  /** Releases an unmatched prefix at end of stream. A completed stop remains final. */
  def flush(): String =
    val safe = held.toString
    held.setLength(0)
    if !stopped then Arrays.fill(matched, 0)
    safe

object StopFilter:
  /** On a mismatch, resume at the longest proper prefix of the prefix just matched. */
  private final class Pattern(val text: String):
    private val fallback = new Array[Int](text.length)
    loop(1, text.length, 1)(i => fallback(i) = advance(fallback(i - 1), text(i)))

    @tailrec final def advance(prefix: Int, next: Char): Int =
      if text(prefix) == next then prefix + 1
      else if prefix == 0 then 0
      else advance(fallback(prefix - 1), next)

  /** Text that may be emitted, and whether a stop string was reached after it. */
  final case class Passed(text: String, stopped: Boolean)
