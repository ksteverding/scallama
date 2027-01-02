package scallama

import scallama.model.Input
import scallama.sampling.{Sampler, SamplingParams}
import scala.collection.mutable

class TalkSuite extends munit.FunSuite:
  private val marks = SpeechTokens(audioStart = 1, mixedStart = 2, textEnd = 3, turnEnd = 4)

  /** A voice that finds every code as likely as the others. */
  private object Even extends Voice:
    val (codebooks, codes, endCode, rate) = (12, 4, 3, 24000)
    val (temperature, topK, penalty, penaltyFrames) = (0f, 1, 1f, 0)
    def propose(from: Array[Float], known: Array[Int]): Array[Float] = Array.fill(codebooks * codes)(0f)
    def said(frame: Array[Int]): Array[Float] = Array(0f)
    def sounding(): Voice.SpeechSynth = new Voice.SpeechSynth:
      def more(frames: Array[Int], before: Int): Array[Float] = Array.fill(frames.length / codebooks)(1f)
      def end(): Array[Float] = Array.empty

  /** The steps of an answer whose model always wants to write `token`, and how many frames of it were heard. */
  private def answer(opening: Int, token: Int, steps: Int): (Seq[Talk.Step], Int) =
    val heard = mutable.ArrayBuffer.empty[Float]
    val talk = Talk(Even, marks, Input.token(opening), SpeechSink(continuing = false, heard ++= _), Sampler(SamplingParams.Greedy), Some(1L))
    val logits = Array.tabulate(8)(i => if i == token then 1f else 0f)
    val made = Seq.fill(steps)(talk.next(logits, () => Array(0f)))
    talk.close()
    (made, heard.length)

  test("an answer that was asked for in speech does not end before any of it was spoken") {
    val (steps, heard) = answer(opening = marks.mixedStart, token = marks.turnEnd, steps = 3)
    assertEquals(steps.head, Talk.Step.Word(marks.textEnd))
    assert(steps.tail.forall { case Talk.Step.Frame(_) => true; case _ => false }, steps)
    assertEquals(heard, 2)
  }

  test("a written answer ends where the model ends its turn") {
    assertEquals(answer(opening = 0, token = marks.turnEnd, steps = 1), (Seq(Talk.Step.Over(Some(marks.turnEnd))), 0))
  }
