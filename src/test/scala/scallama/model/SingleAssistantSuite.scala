package scallama.model

import scallama.*
import scallama.Fixtures.ok
import scallama.backend.CpuBackend
import scallama.sampling.{DrawnAs, Sampler, SamplingParams}
import scallama.tokenizer.Tokenizer
import scala.util.Using

class SingleAssistantSuite extends munit.FunSuite:
  import SlidingWindowFixture.*

  private enum End:
    case Bonus, Limit, StopToken, StopString, Cancel

  // Both models give a and b equal probability. With this seed the target starts with b,
  // the assistant proposes a twice, and after both acceptance draws the bonus is b.
  private val sampling = SamplingParams(temperature = 1f, topK = 2, topP = 1f, seed = DrawnAs(3))
  private val options = EngineOptions(device = Device.Cpu, contextSize = context, draftLength = 2, assistantMinConfidence = 0)
  private val prompt = Encoded(Input.tokens(Array(1, 2, 3)), Nil)
  private object Assistant extends NativeDraft:
    def seed(row: Int): Unit = assertEquals(row, 0)
    def logits(token: Int): Array[Float] = Array.fill(vocab)(0f)

  for ending <- End.values do
    test(s"one assistant verifies both proposals together and retains only the consumed prefix ($ending)") {
      modelFile(94, everywhere = true, assistant = true, constantOutput = true) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = context)
          Using.resource(model.newSession(context)) { session =>
            val request = CompletionRequest(Prompt.Raw("bcd"), sampling, maxTokens = if ending == End.Limit then 3 else 4,
              stop = if ending == End.StopString then Seq("a") else Nil, pastEnd = ending != End.StopToken)
            val streamed = new StringBuilder
            lazy val job: Job = Job(request, prompt, part => {
              streamed.append(part.text)
              if ending == End.Cancel && streamed.length == 2 then job.result.cancel(false): Unit
            }, Metrics(), Tokenizer.fromGguf(file))
            SpeculativeCompletion.run(job, session, Right(Assistant), options, Set(0), () => false)
            assert(job.ended)
            assertEquals(job.drafts.verifyPasses, 1L)

            def counts(tokens: Int, drafted: Int, accepted: Int, retained: Int, draws: Int): Unit =
              assertEquals((job.completionTokens, job.drafts.drafted, job.drafts.accepted), (tokens, drafted, accepted))
              val kept = prompt.inputs ++ Input.tokens(Array(1, 0, 0).take(retained))
              assertEquals(session.position, kept.length)
              assertEquals(session.commonPrefix(kept), kept.length)
              val reference = Sampler.random(sampling.seed)
              assertEquals(job.sampler.uniform(), Iterator.continually(reference.nextDouble()).drop(draws).next())

            def result(text: String, finish: FinishReason): Unit =
              val done = job.result.join().ok
              assertEquals((done.text, done.finish, streamed.result()), (text, finish, text))
              assertEquals(done.acceptedDraftTokens, job.drafts.accepted)

            ending match
              case End.Bonus =>
                result("baab", FinishReason.Length)
                counts(tokens = 4, drafted = 2, accepted = 2, retained = 3, draws = 6)
              case End.Limit =>
                result("baa", FinishReason.Length)
                counts(tokens = 3, drafted = 2, accepted = 2, retained = 3, draws = 5)
              case End.StopToken =>
                result("b", FinishReason.Stop)
                assertEquals(job.result.join().ok.stoppedBy, Some(0))
                counts(tokens = 1, drafted = 1, accepted = 1, retained = 1, draws = 3)
              case End.StopString =>
                result("b", FinishReason.Stop)
                assertEquals(job.result.join().ok.stopSequence, Some("a"))
                counts(tokens = 2, drafted = 2, accepted = 1, retained = 2, draws = 6)
              case End.Cancel =>
                assert(job.result.isCancelled)
                assertEquals(streamed.result(), "ba")
                counts(tokens = 2, drafted = 2, accepted = 1, retained = 2, draws = 6)
          }
        }
      }
    }
