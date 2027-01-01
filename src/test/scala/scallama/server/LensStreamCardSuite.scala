package scallama.server

import scala.util.Using
import scallama.{CardSuite, CompletionRequest, Device, Engine, EngineOptions, Fixtures, OutputHandover, Prompt, ResponsePart}
import scallama.model.{LensAsk, LensPositions, SlidingWindowFixture}
import scallama.sampling.SamplingParams

class LensStreamCardSuite extends CardSuite:
  test("stable batching keeps the same seeded tokens with a lens on the last prompt row and decode rows") {
    assume(Fixtures.hasCuda, "needs CUDA")
    SlidingWindowFixture.modelFile(7, trained = 128, everywhere = true, assistant = true, attentionShape = Some(2 -> 32), eos = 16) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 128, parallel = 2, stableBatching = true)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        assertEquals(engine.stableBatchingUnmet, Nil)
        val request = CompletionRequest(Prompt.Raw("bc" * 17), SamplingParams(seed = Some(17L)), maxTokens = 5, pastEnd = true, logProbs = Some(3))
        val plain = engine.complete(request)().toOption.get
        val read = request.copy(lens = Some(LensAsk(positions = LensPositions.Generated, top = 3)), cacheSalt = "lens")
        val ring = OutputHandover(128, 1L << 20, () => fail("unexpected backlog"))
        val ids = Vector.newBuilder[Int]
        val result = ring.reading({
          case ResponsePart.Text(_, _, rows) => rows.foreach(row => ids ++= row.answer.get)
          case _ => fail("unexpected sound")
        })(engine.complete(read)()).toOption.get
        assertEquals(plain.logProbs.size, 5)
        assertEquals(result.logProbs.map(_.token), plain.logProbs.map(_.token))
        assertEquals(ids.result(), plain.logProbs.map(_.token).toVector)
      }
    }
  }
