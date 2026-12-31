package scallama.model

import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scallama.*
import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import scallama.vision.{Image, ImageEncoder, PreparedImage}
import scala.collection.mutable
import scala.concurrent.duration.DurationInt
import scala.util.Using

/** Muse Glimmer's DFlash2 behind the scheduler, which shows it the passes that requests share. */
class DFlashServingSuite extends munit.FunSuite, DFlashChecks:
  // The first use of a card compiles its kernels.
  override val munitTimeout = 2.minutes

  private val pair    = TinyDFlash()
  private val longest = pair.blockSize - 1
  private val batch   = pair.blockSize

  /** Words of the first prompt that a test gives as an image. Its rows are the embeddings of these words, so
    * the model computes what it does for the text.
    */
  private val seen    = 5 until 17
  private val source  = SourceId(1, Reading.InOrder)
  private val picture = PreparedImage(Image(1, 1, new Array[Byte](3)), seen.length, 1, "words")

  /** The tokens of what a session holds, for a row of the image those of its word. */
  private def tokens(held: Array[Input]): Array[Int] =
    held.map(_.fold(identity)((_, row) => prompt(30, step = 13)(seen(row))))

  /** Compares each draft with what all rows of its sequence give, and notes what every sequence held last.
    *
    * @param greedy whether the proposals are the likeliest candidates. Only then does the reference choose the
    *               same ones, on which the later rows of a draft depend
    * @param within what rounding may change on the backend
    */
  private final class Compared[M <: Transformer & Singleton](val drafter: DFlashDrafter[M], greedy: Boolean, within: Double)(
      states: Array[Int] => Array[Float]) extends Proposer[M]:
    val model: drafter.model.type = drafter.model
    val held = mutable.Map.empty[Transformer#Session, Array[Input]]
    var together = 0

    override def takesMedia: Boolean = drafter.takesMedia
    override def whole: Boolean = drafter.whole
    override def most: Int = drafter.most
    override def follows(session: model.Session): Boolean = drafter.follows(session)
    override def follow(session: model.Session, kept: Int, next: Option[Int], first: Int): Unit =
      drafter.follow(session, kept, next, first)
      held(session) = Array.tabulate(session.position)(session.history(_))

    def draftBatch(starts: Seq[Start], length: Int, k: Option[Int])(propose: (Int, Array[Float] | Top) => Option[Int]): Unit =
      val seen = starts.map(_ => mutable.ArrayBuffer.empty[Top])
      drafter.draftBatch(starts.map(s => drafter.Start(s.session, s.row, s.token)), length, k) {
        case (i, top: Top) =>
          seen(i) += top
          propose(i, top)
        case (_, _: Array[Float]) => fail("the draft gives candidates, not all logits")
      }
      together = together.max(starts.size)
      for (start, tops) <- starts.zip(seen) do
        val rows     = if greedy then tops.size else 1
        val expected = DFlashReference(pair, states(tokens(held(start.session))), start.token, rows).selected
        agree(tops.take(rows).toSeq, expected, s"a draft behind ${start.session.position} rows", within)

  private final case class Answers(texts: Seq[String], drafted: Int, accepted: Int, together: Int, next: Array[Int])

  /** Where a test runs, and what rounding may change there. */
  private final case class Place(backend: () => Backend, within: Double)
  private val processor = Place(() => CpuBackend(), Rounding)
  // Without --exact two passes of different width can part at a near tie, and then the answers do too.
  private val card = Place(() => CudaBackend(exact = true), OnCard.toMap.apply(true))

  /** Runs two requests together, and the next turn of the first while the second still writes. With `image`, the
    * first conversation has some of its words as an image.
    */
  private def serve(target: GgufFile, draft: GgufFile, sampling: SamplingParams, on: Place, image: Boolean = false): Answers =
    Using.resource(on.backend()) { backend =>
      val model     = Transformer(backend, target, maxBatch = batch)
      val config    = DFlashConfig.from(draft, target, model.config)
      val options   = EngineOptions(contextSize = pair.context, parallel = 2)
      val drafter   = DFlashDrafter[model.type](model, draft, config, options.parallel, longest)
      val compared  = Compared[model.type](drafter, greedy = sampling.temperature <= 0 || sampling.seed.isDefined, on.within)(states(pair, target, config.taps, _))
      val tokenizer = Tokenizer.fromGguf(target)
      val metrics   = Metrics()
      val inbox     = new LinkedBlockingQueue[Command]
      drafter.rehearse(pair.context)
      val eyes: ImageEncoder = _ =>
        val rows = new Array[Float](seen.length * pair.dim)
        for (at, row) <- seen.zipWithIndex do model.embedding(prompt(30, step = 13)(at), rows, row * pair.dim)
        rows

      def job(prompt: Array[Input], answer: Int) =
        val sources = prompt.toSeq.flatMap(_.source).distinct.map(_ -> Prepared.Picture(picture, 0))
        Job(CompletionRequest(Prompt.Raw("made up"), sampling, answer, pastEnd = true), Encoded(prompt, sources), _ => (), metrics, tokenizer)
      val opening = Input.tokens(prompt(30, step = 13)).zipWithIndex.map((word, at) => if image && seen.contains(at) then Input.row(source, at - seen.head) else word)
      val first  = job(opening, answer = 12)
      val second = job(Input.tokens(prompt(27, step = 29)), answer = 60)
      // The slot still holds all of the first conversation but its last token, which no pass read.
      lazy val next = compared.held.values.find(_.startsWith(opening)).get ++ Input.tokens(prompt(9, step = 5))
      lazy val turn = job(next, answer = 14)
      val turns = CompletableFuture[Either[Rejection, Unit]]()
      first.result.whenComplete { (_, _) =>
        // It ends inside its last pass. The command runs after that pass.
        inbox.put(Command.BetweenPasses(() => inbox.put(Command.Generate(turn)), turns))
      }: Unit
      Seq(first, second).foreach(job => inbox.put(Command.Generate(job)))
      turns.thenCompose(_ => CompletableFuture.allOf(second.result, turn.result)).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Scheduler(model, None, Some(eyes), None, None, options, false, metrics, Set.empty, inbox, ahead = Some(compared)).run()
      val results = Seq(first, second, turn).map(_.result.join().ok)
      assertEquals(results.last.cachedTokens, next.length - 9, "the next turn continues in its slot")
      Answers(results.map(_.text), results.map(_.draftedTokens).sum, results.map(_.acceptedDraftTokens).sum, compared.together, tokens(next))
    }

  private def prompt(rows: Int, step: Int): Array[Int] = Array.tabulate(rows)(i => (i * step + i / 5 * 3) % pair.mask)

  private def alone(target: GgufFile, prompt: Array[Int], answer: Int, on: Place, sampling: SamplingParams = SamplingParams.Greedy): String =
    Using.resource(on.backend()) { backend =>
      val inbox = new LinkedBlockingQueue[Command]
      val job   = Job(CompletionRequest(Prompt.Raw("made up"), sampling, answer, pastEnd = true),
        Encoded(Input.tokens(prompt), Nil), _ => (), Metrics(), Tokenizer.fromGguf(target))
      inbox.put(Command.Generate(job))
      job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
      Scheduler(Transformer(backend, target, maxBatch = batch), None, None, None, None, EngineOptions(contextSize = pair.context), false, Metrics(), Set.empty, inbox).run()
      job.result.join().ok.text
    }

  private def everywhere(name: String)(run: Place => Unit): Unit =
    test(name)(run(processor))
    test(s"$name, on the card") {
      assume(Fixtures.hasCuda, "no CUDA device")
      run(card)
    }

  everywhere("requests that share passes get the answers they get without a draft") { on =>
    pair.withFiles { (target, draft) =>
      val answers = serve(target, draft, SamplingParams.Greedy, on)
      assert(answers.drafted > 0 && answers.together == 2, answers)
      assertEquals(answers.texts, Seq(prompt(30, 13) -> 12, prompt(27, 29) -> 60, answers.next -> 14).map(alone(target, _, _, on)))
    }
  }

  everywhere("with a seed, a sampled answer has the draws of plain steps") { on =>
    pair.withFiles { (target, draft) =>
      val sampling = SamplingParams(temperature = 1f, topK = 0, topP = 1f, seed = Some(7))
      val answers  = serve(target, draft, sampling, on)
      assert(answers.drafted > 0 && answers.together == 2, answers)
      assertEquals(answers.texts, Seq(prompt(30, 13) -> 12, prompt(27, 29) -> 60, answers.next -> 14).map(alone(target, _, _, on, sampling)))
    }
  }

  everywhere("a conversation with an image is drafted for as the text whose words its rows stand for") { on =>
    pair.withFiles { (target, draft) =>
      val answers = serve(target, draft, SamplingParams.Greedy, on, image = true)
      assert(answers.drafted > 0 && answers.together == 2, answers)
      assertEquals(answers.texts, Seq(prompt(30, 13) -> 12, prompt(27, 29) -> 60, answers.next -> 14).map(alone(target, _, _, on)))
    }
  }

  everywhere("a draft follows from all rows of its sequence, those of accepted proposals too") { on =>
    pair.withFiles { (target, draft) =>
      val answers = serve(target, draft, SamplingParams(temperature = 1f, topK = 0, topP = 1f), on)
      // The draws are not seeded. About one proposal in thirty is kept, and a few of them are enough here.
      assert(answers.accepted > 0 && answers.together == 2, answers)
    }
  }

  test("a request that is not drafted for ends the history of its slot") {
    pair.withFiles { (target, draft) =>
      Using.resource(CpuBackend()) { cpu =>
        val model   = Transformer(cpu, target, maxBatch = batch)
        val options = EngineOptions(contextSize = pair.context, parallel = 2)
        val drafter = DFlashDrafter[model.type](model, draft, DFlashConfig.from(draft, target, model.config), options.parallel, longest)
        val ahead   = Drafting[model.type](drafter, options, Set.empty)
        val tokenizer = Tokenizer.fromGguf(target)
        Using.resource(model.newSession(pair.context)) { session =>
          def read(tokens: Array[Int], logProbs: Option[Int]): Unit =
            val request = CompletionRequest(Prompt.Raw("made up"), SamplingParams.Greedy, maxTokens = 8, logProbs = logProbs)
            val job     = Job(request, Encoded(Input.tokens(tokens), Nil), _ => (), Metrics(), tokenizer)
            session.eval(job.prompt.inputs): Unit
            ahead.follow(job, session, tokens.length, first = 0, alone = true)
          read(prompt(20, step = 13), logProbs = None)
          assert(drafter.follows(session))
          // The next request goes back four rows and reads four others, up to where the history ended.
          assertEquals(session.truncate(16), 16)
          read(prompt(4, step = 7), logProbs = Some(1))
          assert(!drafter.follows(session))
        }
      }
    }
  }

  test("a DFlash2 file named as the draft or the assistant drafts for several requests, on the card") {
    pair.withFiles { (target, draft) =>
      val config = ModelConfig.fromGguf(target)
      val plain  = EngineOptions(contextSize = pair.context, parallel = 4)
      for options <- Seq(plain.copy(draftModel = Some("a file")), plain.copy(assistantModel = Some("auto"))) do
        val decoder = LoadParts.Decoder(Some(draft), target, options, config)
        assert(decoder.standalone.isEmpty && decoder.assistant.isEmpty && !decoder.unasked)
        val request = DenseRequest(target, config, batch, pair.context, 4, predictionMode = decoder.onCard(sharing = false, withPartner = true))
        assert(request.obstacle.exists(_.contains("the DFlash2 draft reads the target's states")), request.obstacle)
    }
  }

  test("a DFlash2 that comes with the model changes no layout, and one that does not fit it is left out with the reason") {
    pair.withFiles { (target, draft) =>
      val config  = ModelConfig.fromGguf(target)
      val options = EngineOptions(contextSize = pair.context, parallel = 4, assistantAsComes = true)
      val decoder = LoadParts.Decoder(Some(draft), target, options, config)
      assert(decoder.unasked && !decoder.usable && decoder.invalid.isEmpty)
      assertEquals(decoder.onCard(sharing = false, withPartner = true), DenseRequest.Prediction.Off)
      // The same file beside a model of another width.
      val other = LoadParts.Decoder(Some(draft), target, options, config.copy(dim = config.dim * 2))
      assert(other.invalid.isDefined && !other.usable)
      intercept[IllegalArgumentException](LoadParts.Decoder(Some(draft), target, options.copy(assistantModel = Some("auto")), config.copy(dim = config.dim * 2)))
    }
  }
