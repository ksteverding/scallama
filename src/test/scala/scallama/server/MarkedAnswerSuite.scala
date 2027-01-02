package scallama.server

import scala.collection.mutable
import scala.util.Random
import scallama.{CompletionRequest, Encoded, FinishReason, Job, Metrics, Prompt}
import scallama.Fixtures.ok
import scallama.model.Input
import scallama.sampling.SamplingParams
import scallama.tokenizer.{SampledText, SpecialToken}

/** Drawn answers with control tokens and stop words. Readers of tool calls go by where a control token
  * stands in the text, and a stop word holds text back, so that the two have to agree at every piece.
  */
class MarkedAnswerSuite extends munit.FunSuite:
  import MistralNamedSuite.tokenizer

  private val markers = Vector("[TOOL_CALLS]", "[ARGS]", "[THINK]").map(tokenizer.specialToken(_).get)
  private val letters = tokenizer.encode("abc").toVector

  /** The control tokens that do not stand at the place they are said to stand at. */
  private def misplaced(text: String, specials: Seq[SpecialToken]): Seq[SpecialToken] =
    specials.filter(s => s.from >= 0 && s.until <= text.length && text.substring(s.from, s.until) != tokenizer.decode(Seq(s.id)))

  test("a control token stands where the answer says, in each piece and in the whole, whatever a stop word holds back") {
    for seed <- 1 to 300 do
      val random = Random(seed)
      def drawn[A](from: Vector[A]): A = from(random.nextInt(from.length))
      val stops = Vector.fill(1 + random.nextInt(2))(Vector.fill(2 + random.nextInt(3))(drawn(Vector("a", "b", "c", "["))).mkString)
      val pieces = mutable.ArrayBuffer.empty[SampledText]
      val request = CompletionRequest(Prompt.Raw("a"), SamplingParams.Greedy, maxTokens = 40, stop = stops)
      val job = Job(request, Encoded(Input.tokens(Array(letters.head)), Nil), pieces += _, Metrics(), tokenizer)
      val tokens = Iterator.continually(if random.nextInt(4) == 0 then drawn(markers) else drawn(letters)).take(40)
      val stopped = tokens.exists(token => job.accept(token))
      job.finish(if stopped then FinishReason.Stop else FinishReason.Length)
      val whole = job.result.join().ok.sampled
      assertEquals(pieces.map(_.text).mkString, whole.text)
      assertEquals(misplaced(whole.text, whole.specials), Nil, clues(seed, stops, whole))
      for piece <- pieces do assertEquals(misplaced(piece.text, piece.specials), Nil, clues(seed, stops, piece))
  }
