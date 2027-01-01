package scallama.model

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.sampling.Sampler
import scallama.tokenizer.Tokenizer

/** DeepSeek R1 0528 8B is a Qwen3 whose positions YaRN stretches by four.
  * The references are single FP64 passes of `tools/reference/logits.py`, see docs/model-validation.md.
  * The processor backend would hold the 8B in 32 GB of floats, so the card alone is checked.
  */
class DeepSeekLogitsSuite extends CardSuite:
  override val cardLimit = 10.minutes

  private val sentence = "The capital of France is"
  private val boxes    = (1 to 100).map(i => s"Box $i holds ${i * 7919 % 10007} coins.\n").mkString + "Box 34 holds "

  private def check(text: String, length: Int, tolerance: Double)(expected: (Int, Double)*): Unit =
    assume(Fixtures.hasCuda, "requires CUDA")
    val path = ModelStore.resolve("deepseek-r1:8b").toOption
    val digest = "sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d"
    assume(path.exists(_.getFileName.toString == digest), "requires the recorded DeepSeek R1 8B GGUF")
    Using.resource(GgufFile.open(path.get)) { file =>
      val ids = Tokenizer.fromGguf(file).encode(text)
      assertEquals(ids.length, length)
      Using.resource(CudaBackend(exact = true)) { device =>
        val model = Transformer(device, file, maxBatch = 512)
        Using.resource(model.newSession(ids.length)) { session =>
          val actual = Sampler.topLogProbs(session.eval(Input.tokens(ids)), expected.size)
          assertEquals(actual.map(_._1), expected.map(_._1), clues(actual))
          for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, tolerance, clues(actual))
        }
      }
    }

  test("DeepSeek R1 8B agrees with FP64 after a sentence") {
    check(sentence, 5, 0.0002)(264 -> -1.1056022, 22865 -> -1.3921957, 32671 -> -2.8302464)
  }

  test("DeepSeek R1 8B agrees with FP64 over 1,189 positions") {
    check(boxes, 1189, 0.0005)(24 -> -0.0352883, 21 -> -4.7662042, 23 -> -5.1205309)
  }
