package scallama

import scallama.model.SlidingWindowFixture
import scala.concurrent.duration.*
import scala.util.Using

class DraftCardSuite extends munit.FunSuite:
  // The first load on a card compiles its kernels, for the target alone and for the pair.
  override def munitTimeout: Duration = 3.minutes

  private def compare(device: Device, slots: Int): Unit =
    SlidingWindowFixture.modelFile(33, everywhere = true, trained = 512, assistant = true) { target =>
      SlidingWindowFixture.modelFile(55, everywhere = true, trained = 512, assistant = true) { small =>
        val options = EngineOptions(device = device, parallel = slots, contextSize = 400, exact = true,
          draftModel = Some(small.path.toString), draftMinConfidence = 0, promptLookup = false)
        def run(paired: Boolean) = Using.resource(DraftBench.session(target.path.toString, options, paired)) { session =>
          assertEquals(session.refusal, None)
          val request = CompletionRequest(Prompt.Raw("abc"), sampling.SamplingParams.Greedy, 32, pastEnd = true)
          val result = session.complete(request)
          assertEquals(result.draftedTokens > 0, paired)
          (Option.when(device == Device.Cuda)(session.key), result.sampled)
        }
        val (plain, text) = run(false)
        val (together, answer) = run(true)
        if device == Device.Cuda then
          assertEquals(plain.get.target, together.get.target)
          assertNotEquals(plain.get.run, together.get.run)
        else Using.resource(Engine.load(target.path.toString, options)) { engine =>
          assertEquals(DraftHint.line(engine, options), Some(DraftList.Memory))
        }
        assertEquals(answer, text)
      }
    }

  test("the comparison loads a real pair for one and several slots and warns about context on the processor") {
    for slots <- Seq(1, 4) do compare(Device.Cpu, slots)
  }

  test("the two loads on a card share a target key and give the same exact greedy answer") {
    assume(Fixtures.hasCuda, "no CUDA device")
    compare(Device.Cuda, 1)
  }
