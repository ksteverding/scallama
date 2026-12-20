package scallama

import scala.concurrent.duration.Duration
import scala.util.{Failure, Success, Try, Using}
import Fixtures.ok
import scallama.backend.CpuBackend
import scallama.model.{Input, LongRope, SlidingWindowFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.PromptParityCases

/** Phi against Microsoft's own weights: after each text of `src/test/resources/phi/logits.json`
  * (written by `tools/measure/phi_logits.py` from the checkpoint in bfloat16) the engine's
  * likeliest token is the reference's, with a probability near it. The files here are
  * quantized to four bits, so the values are near and not equal. What the comparison is for:
  * a gain on the wrong components of a head, or the wrong set of rotary factors, moves the
  * probabilities by a third and changes the first choice of the first text.
  * Skipped without the model or a CUDA device.
  */
class PhiLogitsSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  test("G12-013 a default Phi transformer cannot silently serve long sessions with short factors") {
    val settings = Seq("embedding_length" -> 4, "block_count" -> 1, "attention.head_count" -> 1,
      "feed_forward_length" -> 4, "context_length" -> 12, "rope.scaling.original_context_length" -> 4)
    val tensors = Seq("token_embd.weight" -> Seq(8, 4), "output_norm.weight" -> Seq(4),
      "blk.0.attn_norm.weight" -> Seq(4), "blk.0.attn_qkv.weight" -> Seq(12, 4),
      "blk.0.attn_output.weight" -> Seq(4, 4), "blk.0.ffn_norm.weight" -> Seq(4),
      "blk.0.ffn_up.weight" -> Seq(8, 4), "blk.0.ffn_down.weight" -> Seq(4, 4),
      LongRope.Short -> Seq(2), LongRope.Long -> Seq(2))
    SlidingWindowFixture.tensorFile(31, tensors, settings.size + 1,
        fixedValues = Map(LongRope.Short -> 1f, LongRope.Long -> 8f)) { (bytes, string) =>
      string("general.architecture")
      bytes.putInt(8)
      string("phi3")
      settings.foreach { (key, value) =>
        string(s"phi3.$key")
        bytes.putInt(5).putInt(value)
      }
    } { file =>
      Using.resource(CpuBackend()) { cpu =>
        val default = Transformer(cpu, file, maxBatch = 8)
        val short = Transformer(cpu, file, maxBatch = 8, positions = 4)
        val long = Transformer(cpu, file, maxBatch = 8, positions = 8)
        val prompt = Input.tokens(Array(1, 3, 2, 5, 6))
        assertEquals(default.newSession(4).eval(prompt.take(4)).toList, short.newSession(4).eval(prompt.take(4)).toList)
        val expected = long.newSession(8).eval(prompt)
        // Even before crossing position four, the long session must have chosen its table.
        val longPrefix = long.newSession(8).eval(prompt.take(4))
        assert(Fixtures.relativeError(longPrefix, short.newSession(4).eval(prompt.take(4))) > 1e-5)
        Try(default.newSession(8)) match
          case Success(session) => assert(Fixtures.relativeError(session.eval(prompt), expected) < 1e-5)
          case Failure(_: IllegalArgumentException) => () // A transformer can enforce its configured regime at admission.
          case Failure(error) => throw error
      }
    }
  }

  private lazy val reference = ujson.read(Using.resource(getClass.getResourceAsStream("/phi/logits.json"))(_.readAllBytes()))

  /** How far a four-bit file's log-probability of the likeliest token may be from the reference (0.20 and 0.24 were seen on the first two texts). */
  private val Near = 0.4

  for (model, checkpoint) <- Seq("phi4-mini:latest" -> "phi4-mini") do
    test(s"$model chooses after a text what Microsoft's weights choose, with a probability near theirs"):
      assume(PromptParityCases.path(model).nonEmpty, s"$model is unavailable")
      assume(Fixtures.hasCuda, "no CUDA device")
      Using.resource(Engine.load(model)) { engine =>
        val wrong = for
          entry <- reference(checkpoint)("cases").arr.toSeq
          wanted = entry("top")(0)
          result = engine.complete(CompletionRequest(Prompt.Raw(entry("text").str), SamplingParams.Greedy, maxTokens = 1, logProbs = Some(5)))().ok
          first  = result.logProbs.head
          if result.promptTokens != entry("ids").arr.length || first.token != wanted("id").num.toInt || Math.abs(first.logProb - wanted("logprob").num) > Near
        yield s"${entry("text").str}: ${result.promptTokens} prompt tokens, chose ${first.token} at ${first.logProb}; wanted ${entry("ids").arr.length} tokens, ${wanted("id").num.toInt} (${wanted("piece").str}) at ${wanted("logprob").num}"
        assert(wrong.isEmpty, wrong.mkString("\n", "\n", "\n"))
      }
