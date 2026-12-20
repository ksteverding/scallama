package scallama.tokenizer

import java.util.regex.Pattern
import scala.util.Random

class LiteralsSuite extends munit.FunSuite:
  // Texts that share beginnings, contain one another and overlap, as special tokens do.
  private val texts = Seq("<|a|>", "<|a|><|b|>", "<|ab|>", "<|", "|>", "<|reserved_1|>", "<|reserved_10|>", "\n\n", "\n", "x")

  /** Every match of the alternation that the search replaces, as its start and end. */
  private def byPattern(text: String): List[(Int, Int)] =
    val matcher = Pattern.compile(texts.sortBy(-_.length).map(Pattern.quote).mkString("|")).matcher(text)
    Iterator.continually(matcher).takeWhile(_.find()).map(m => (m.start, m.end)).toList

  private def byLiterals(text: String): List[(Int, Int)] =
    val literals = Literals(texts)
    Iterator.unfold(0)(from => literals.find(text, from).map(found => ((found.start, found.end), found.end))).toList

  test("the literal search finds what an alternation of the texts, the longest first, finds") {
    val random = Random(9)
    val pieces = texts ++ Seq("<", "|", ">", "a", "b", "_", "1", "0", "reserved", " ", "y")
    for _ <- 1 to 2000 do
      val text = Seq.fill(random.nextInt(14))(pieces(random.nextInt(pieces.length))).mkString
      assertEquals(byLiterals(text), byPattern(text), text)
    assertEquals(byLiterals(""), Nil)
    assertEquals(byLiterals("<|a|><|b|><|a|>"), List((0, 10), (10, 15)))
  }

  test("among a vocabulary's twelve hundred special tokens the one at the end of a long prompt is found") {
    val specials = (0 until 1200).map(i => s"<|reserved_$i|>") ++ Seq("<|start|>", "<|end|>", "<|message|>")
    val prompt   = Seq.fill(5000)("river <engine| forest").mkString(" ") + "<|end|>"
    assertEquals(Literals(specials).find(prompt, 0), Some(Literals.Found(prompt.length - 7, prompt.length)))
  }
