package scallama.server

import scallama.{CompletionRequest, Encoded, FinishReason, Fixtures, Job, MadeUpGguf, Metrics, Prompt}
import scallama.MadeUpGguf.Meta.*
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer
import scallama.tokenizer.templates.Harmony

/** The stop rule the greeting test used to reach through the model's text: a stop string
  * inside a Harmony analysis frame is delivered, not applied, until the frame closes. The
  * engine path is `Steps.advance` passing `inForcedThought` to `Job.accept`, which skips the
  * stop filter there; neither the row route a load measured nor the model's near tie is part
  * of what this says.
  */
class HarmonyStopThoughtSuite extends munit.FunSuite:
  import Fixtures.ok

  // The byte tokens satisfy the tokenizer's completeness check; the two ordinary entries are
  // GPT-2's byte-level spellings of a newline and of 'A', the only bytes these cases write.
  private def withTokenizer[A](body: Tokenizer => A): A =
    val bytes    = (0 until 256).map(i => f"<0x$i%02X>")
    val ordinary = Seq("\u010A", "A")
    val specials = Seq(Harmony.Start, Harmony.End, Harmony.Call)
    val tokens   = bytes ++ ordinary ++ specials
    val kinds    = Seq.fill(bytes.size)(6) ++ Seq.fill(ordinary.size)(1) ++ Seq.fill(specials.size)(3)
    val meta = Seq(
      "tokenizer.ggml.model" -> Str("gpt2"),
      "tokenizer.ggml.tokens" -> Strings(tokens),
      "tokenizer.ggml.token_type" -> Ints(kinds),
      "tokenizer.ggml.eos_token_id" -> Num(bytes.size + ordinary.size + 1),
    )
    MadeUpGguf.withFile(meta, Nil)(file => body(Tokenizer.fromGguf(file)))

  /** The ordinary entry for a newline; `withTokenizer` puts it right after the byte entries. */
  private def newlineOf(tokenizer: Tokenizer): Int = 256

  private def job(tokenizer: Tokenizer): Job =
    Job(CompletionRequest(Prompt.Raw("Hello"), SamplingParams.Greedy, maxTokens = 8, stop = Seq("\n\n")),
      Encoded(Array.empty, Nil), _ => (), Metrics(), tokenizer)

  test("a stop string is delivered inside a reasoning frame and applied after it") {
    withTokenizer { tokenizer =>
      val newline = newlineOf(tokenizer)
      val thought = job(tokenizer)
      assertEquals(thought.accept(newline, inThought = true), false)
      assertEquals(thought.accept(newline, inThought = true), false)
      thought.finish(FinishReason.Length)
      assertEquals(thought.result.join().ok.text, "\n\n")
      val answer = job(tokenizer)
      assertEquals(answer.accept(newline), false)
      assertEquals(answer.accept(newline), true)
      answer.finish(FinishReason.Stop)
      assertEquals(answer.result.join().ok.text, "")
    }
  }

  test("the sampler that forces the call reports the forced thought until the frame closes") {
    withTokenizer { tokenizer =>
      val end = tokenizer.specialToken(Harmony.End).get
      // A stop token would be masked inside the thought; the frame closes on a special one.
      val stop = tokenizer.specialToken(Harmony.Call).get
      val sampler = ConstrainedSampler.afterThought(GrammarVocabulary(tokenizer, Set(stop)), Harmony.End,
        framed = true, Seq(Array.empty[Int]), None)
      assert(sampler.inForcedThought)
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(end) = 1f
      assertEquals(sampler.sample(scores, Sampler(SamplingParams.Greedy)), end)
      assert(!sampler.inForcedThought)
    }
  }
