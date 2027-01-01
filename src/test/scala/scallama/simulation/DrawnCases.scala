package scallama.simulation

import scala.util.Try
import scala.util.hashing.byteswap32
import scallama.{CardSuite, Fixtures}
import scallama.properties.Draw

/** Cases drawn by their number on a card. A failure names its case, which `SCALLAMA_SIMULATE=FROM-TO` runs again. */
private[simulation] trait DrawnCases:
  self: CardSuite =>

  protected def check[A](cases: Int)(drawn: (Int, Draw) => A)(wrong: A => Option[String]): Unit =
    assume(Fixtures.hasCuda, "no CUDA device")
    val found = for
      number <- Scenario.chosen.getOrElse(Family.share(1 to cases))
      // Neighbouring seeds begin alike: the bytes of the number are mixed first.
      layer = drawn(number, Draw(byteswap32(number)))
      problem <- Try(wrong(layer)).fold(e => Some(s"raised $e at ${e.getStackTrace.take(6).mkString(" < ")}"), identity)
    yield s"case $number, $layer: $problem"
    assert(found.isEmpty, found.mkString("\n"))
