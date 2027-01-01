package scallama

import scallama.MadeUpGguf.Meta
import scallama.model.SlidingWindowFixture
import scallama.sampling.SamplingParams
import scallama.tokenizer.ChatTemplate
import scala.util.Using

/** What of the tokens that a model samples is the text of its answer, through a whole engine. */
class AnswerTextSuite extends munit.FunSuite:
  private val Words = 26

  // A model that was never trained samples any token of its vocabulary at this temperature, the markers too.
  private val Anything = CompletionRequest(Prompt.Raw("abc"), SamplingParams(temperature = 2f, topK = 0, topP = 1f, seed = Some(3)), maxTokens = 200,
    pastEnd = true, logProbs = Some(0))

  for family <- Seq("qwen3vl", "gemma4", "gemma3") do
    test(s"no marker of a picture that a model samples gets into the text of its answer: $family") {
      val markers = ChatTemplate.select(family, _ => true).flatMap(_.imageMarkers).toSeq.flatMap(m => Seq(m.open, m.close))
      val entries = Seq.tabulate(Words - markers.size)(i => ('a' + i).toChar.toString) ++ markers
      SlidingWindowFixture.modelFile(38, everywhere = true, independent = true, trained = 256, family = family, vocabulary = Words) { file =>
        val (metadata, tensors) = MadeUpGguf.parts(file.path)
        val vocabulary = Map("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.tokens" -> Meta.Strings(entries),
          "tokenizer.ggml.token_type" -> Meta.Ints(entries.map(e => if markers.contains(e) then 3 else 1)), "tokenizer.ggml.eos_token_id" -> Meta.Num(0))
        MadeUpGguf.withFile((metadata.toMap ++ vocabulary).toSeq, tensors) { whole =>
          val answer = Using.resource(Engine.load(whole.path.toString, EngineOptions(device = Device.Cpu, contextSize = 256)))(_.complete(Anything)().fold(r => fail(r.toString), identity))
          val sampled = answer.logProbs.map(_.text)
          assertEquals(markers.filterNot(sampled.contains), Nil, "the model sampled no such marker, and nothing was tested")
          assertEquals(answer.text, sampled.filterNot(markers.contains).mkString)
        }
      }
    }
