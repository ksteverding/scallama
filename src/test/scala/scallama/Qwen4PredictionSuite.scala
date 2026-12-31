package scallama

import java.nio.file.{Files, StandardCopyOption}
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Backend, CheckingCpu, CpuBackend, CpuStateParking, Heads, StateParking, StreamSize}
import scallama.gguf.{Dequant, GgmlType, GgufFile}
import scallama.model.{Input, Transformer}
import scallama.sampling.SamplingParams
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

class Qwen4PredictionSuite extends munit.FunSuite:
  // Racecheck instruments more than 1,500 decode steps in the sampling test.
  override val munitTimeout = Duration(10, "min")

  /** Make a prediction block from the small model's own attention layer. A
    * deliberately untrained head exercises rejection and recurrent replay.
    */
  private def withBlock[A](run: GgufFile => A): A = variant()(run)

  private def variant[A](overrides: Map[String, Meta] = Map.empty, dense: Boolean = false, experts: Option[GgmlType] = None)(run: GgufFile => A): A =
    val copy = Files.createTempFile("prediction", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy)) { file =>
        val fields = file.metadata.map((k, v) => k -> MadeUpGguf.meta(v)) ++ Map(
          // Let the letter z end a turn so plain strings can exercise the prompt checkpoints.
          "tokenizer.ggml.eos_token_id" -> Meta.Num(25),
          "qwen4exp.attention.compress_ratios" -> Meta.Ints(Seq(0, 0, 0, 4, 4)),
          "qwen4exp.attention.recurrent_layers" -> Meta.Ints(Seq(1, 1, 1, 0, 0)),
          "qwen4exp.block_count" -> Meta.Num(5), "qwen4exp.nextn_predict_layers" -> Meta.Num(1))
        val base = file.tensors.valuesIterator.map(t => Tensor(t.name, t.shape.toIndexedSeq, f32 = Dequant.all(t).toIndexedSeq)).toVector
        val layer = base.filter(_.name.startsWith("blk.3.")).map(t => t.copy(name = t.name.replace("blk.3.", "blk.4."))).flatMap { t =>
          // A down matrix of this small model has no whole blocks to a row.
          experts.filter(_ => t.name.endsWith("ffn_gate_exps.weight") || t.name.endsWith("ffn_up_exps.weight"))
            .fold(Seq(t))(tpe => ExpertFixture.stored(ExpertFixture.quantized(t.name, IArray.from(t.dims), tpe, 23)))
        }
        val head = base.filter(_.name.startsWith("output_hc_")).map(t => t.copy(name = t.name.replace("output_hc_", "blk.4.nextn.hc_head_")))
        def gain(name: String, n: Int) = Tensor(s"blk.4.nextn.$name.weight", Seq(n), f32 = Seq.tabulate(n)(i => 1f + (i % 9) / 32f))
        val projection = Tensor("blk.4.nextn.eh_proj.weight", Seq(32, 64), f32 = Fixtures.randomVector(32 * 64, 19).toIndexedSeq)
        val tensors = base ++ layer ++ head ++ Seq(gain("enorm", 32), gain("hnorm", 128), projection)
        if dense then
          // Use the shared expert on its own as the entire feed-forward network.
          val plain = tensors.filterNot(t => t.name.contains("_exps.") || t.name.contains(".ffn_gate_inp"))
            .map(t => t.copy(name = t.name.replace("_shexp.", ".")))
          val metadata = fields.filterNot((key, _) => key.startsWith("qwen4exp.expert_")).updated("qwen4exp.feed_forward_length", Meta.Num(16))
          MadeUpGguf.withFile(metadata.toSeq, plain)(run)
        else MadeUpGguf.withFile((fields ++ overrides).toSeq, tensors)(run)
      }
    finally Files.deleteIfExists(copy): Unit

  test("the block drafter trial checks both real prediction layers against greedy steps") {
    def check(file: GgufFile): Unit = Using.resource(CpuBackend()) { cpu =>
      val model = Transformer(cpu, file, maxBatch = 64, positions = 96)
      val trial = scallama.model.DFlashReplay(model)
      Using.resource(trial.Prediction(96)) { head =>
        for prompt <- Seq(Array(4, 1, 3), Array(9, 6, 4, 7)) do
          val expected = scallama.model.DFlashReplay.plain(model, Vector(prompt), 48)
          val result = head(prompt, 48)
          assert(result.drafted > 0)
          assertEquals(result.answer, expected.answer)
      }
    }
    withBlock(check)
    PredictionFixture.file(4)(check)
  }

  test("a prediction reads target streams and shifted tokens, with its own block index past the dense prefix") {
    withBlock { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64, positions = 96)
        assertEquals(model.config.layers, 4)
        val sequence = Array.tabulate(61)(i => (i * 11 + i / 7) % 32)
        Using.resource(model.predictor(96)) { predictor =>
          def run(width: Int) = Using.resource(model.newSession(96)) { session =>
            (0 until 60 by width).map { pos =>
              session.eval(Input.tokens(sequence.slice(pos, pos + width)))
              predictor.advance(sequence.slice(pos + 1, pos + width + 1), pos, ask = true).getOrElse(fail("missing proposal"))
            }
          }
          val each = run(1)
          // Independent FP64 winners from tools/reference/logits.py --prediction
          // on sequence.take(n + 1), n = 1 to 60. The smallest logit gap was 0.00429.
          assertEquals(each, IndexedSeq(
            50, 47, 42, 34, 36, 62, 22, 5, 11, 6, 27, 29, 10, 19, 14, 4, 44, 8, 29, 14,
            40, 24, 53, 45, 17, 42, 34, 14, 9, 23, 27, 11, 0, 48, 23, 17, 21, 14, 4, 59,
            42, 20, 7, 1, 32, 23, 50, 50, 53, 14, 14, 9, 22, 27, 11, 54, 5, 47, 17, 10))
          assertEquals(run(5), each.grouped(5).map(_.last).toIndexedSeq)
          assertEquals(run(60), each.takeRight(1))
        }
        // A load can lengthen the passes after the layer is made, and the layer reads those too.
        val lengthened = Transformer(cpu, file, maxBatch = 15, positions = 96)
        Using.resources(lengthened.predictor(96), lengthened.newSession(96)) { (predictor, session) =>
          assertEquals(lengthened.maxPass, 15)
          lengthened.lengthenPasses()
          session.eval(Input.tokens(sequence.take(60))): Unit
          assertEquals(predictor.advance(sequence.slice(1, 61), 0, ask = true), Some(10))
        }
        // A target pass of four batches leaves the streams of all its rows.
        val batches = Transformer(cpu, file, maxBatch = 15, longPasses = Some(true), positions = 96)
        Using.resources(batches.predictor(96), batches.newSession(96)) { (predictor, session) =>
          session.eval(Input.tokens(sequence.take(60))): Unit
          assertEquals(predictor.advance(sequence.slice(1, 61), 0, ask = true), Some(10))
        }
      }
    }
  }

  test("prediction reuses the turned output of a target with turned attention weights") {
    variant(MadeUpGguf.turned(4, 32, "output.weight", "blk.3.attn_q.weight").toMap) { file =>
      val copies = new java.util.concurrent.atomic.AtomicInteger
      val backend = new CpuBackend:
        override def weight(t: scallama.gguf.TensorInfo): Weight =
          val matrix = super.weight(t)
          if t.name == "output.weight" then { val _ = copies.incrementAndGet() }
          // Encode the fixture's original rows in the declared basis. The
          // first FP64 prediction above must survive the change of basis.
          if t.name == "output.weight" || t.name == "blk.3.attn_q.weight" then
            val row = matrix.data
            for at <- row.indices by 4 do
              row(at + 1) = -row(at + 1)
              row(at + 3) = -row(at + 3)
              scallama.backend.Hadamard.turn(row, at, 4)
          matrix
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8, positions = 16)
        Using.resource(model.predictor(16)) { predictor =>
          Using.resource(model.newSession(16)) { session =>
            session.eval(Input.tokens(Array(0)))
            assertEquals(predictor.advance(Array(11), 0, ask = true), Some(50))
            assertEquals(copies.get(), 1)
          }
        }
      }
    }
  }

  test("prediction validates its own block without rejecting the target") {
    for (name, values) <- Seq(
        "compress_ratios" -> Seq(0, 0, 0, 4, 8),
        "recurrent_layers" -> Seq(1, 1, 1, 0, 1),
        "head_count_kv" -> Seq(1, 1, 1, 1, 2),
    ) do
      variant(Map(s"qwen4exp.attention.$name" -> Meta.Ints(values))) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 4, positions = 64)
          val failure = intercept[IllegalArgumentException](model.predictor(64))
          assert(failure.getMessage.contains(name), failure.getMessage)
          Using.resource(model.newSession(64))(session => assert(session.eval(Input.tokens(Array(1, 3, 5))).forall(_.isFinite)))
        }
      }
  }

  test("only an explicit prediction request validates the extra layer") {
    variant(Map("qwen4exp.attention.compress_ratios" -> Meta.Ints(Seq(0, 0, 0, 4, 2)))) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64)
      val opens = new java.util.concurrent.atomic.AtomicInteger
      def open() =
        opens.incrementAndGet()
        new CpuBackend:
          override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
      def load(opts: EngineOptions) = Engine("target", GgufFile.open(file.path), _ => None, None, opts, Some(() => open()))
      Using.resource(load(options.copy(assistantAsComes = true))) { engine =>
        assertEquals(engine.assistantMode, "none")
        assertEquals(opens.get(), 1)
        assertEquals(engine.assistantLeftOut, None)
        val query = CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, maxTokens = 5, pastEnd = true)
        assertEquals(engine.complete(query)().ok.completionTokens, 5)
      }
      val refused = intercept[IllegalArgumentException] {
        Using.resource(load(options.copy(assistantModel = Some("auto"))))(_ => ())
      }
      assert(refused.getMessage.contains("compress_ratios"), refused.getMessage)
      assertEquals(opens.get(), 2)
    }
  }

  test("automatic pairing ignores the prediction block even on an unsupported layout") {
    withBlock { file =>
      val base = EngineOptions(device = Device.Cpu, contextSize = 64)
      def reason(options: EngineOptions): Option[String] =
        Using.resource(Engine.load(file.path.toString, options)) { engine =>
          assertEquals(engine.assistantMode, "none")
          engine.assistantLeftOut
        }
      assertEquals(reason(base), None)
      val automatic = base.copy(assistantAsComes = true)
      assertEquals(reason(automatic), None)
      assertEquals(reason(automatic.copy(parallel = 2)), None)
      val explicit = base.copy(assistantModel = Some("auto"))
      val message = intercept[IllegalArgumentException](reason(explicit))
      assert(message.getMessage.contains("CUDA"), message.getMessage)
      val slots = intercept[IllegalArgumentException](reason(explicit.copy(parallel = 2)))
      assert(slots.getMessage.contains("CUDA"), slots.getMessage)
    }
  }

  test("a dense prediction head needs no expert pool") {
    assume(Fixtures.hasCuda, "no CUDA device")
    variant(dense = true) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 26, pastEnd = true)
      def answer(assist: Boolean) = Using.resource(Engine.load(file.path.toString, options.copy(assistantModel = Option.when(assist)("auto")))) { engine =>
        val result = engine.complete(request)().ok
        assertEquals(result.draftedTokens > 0, assist)
        assertEquals(engine.metrics.verifyPasses.sum(), result.draftedTokens.toLong)
        assertEquals(engine.metrics.draftNanos.sum() > 0, assist)
        result.text
      }
      assertEquals(answer(true), answer(false))
    }
  }

  test("a prediction head has the kernels of a format that it alone stores its experts in") {
    assume(Fixtures.hasCuda, "no CUDA device")
    variant(experts = Some(GgmlType.IQ4_NL)) { file =>
      def answer(assistant: Option[String]) =
        Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cuda, contextSize = 64, assistantModel = assistant))) { engine =>
          engine.complete(CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 26, pastEnd = true))().ok
        }
      val (predicted, plain) = (answer(Some("auto")), answer(None))
      assert(predicted.draftedTokens > 0)
      assertEquals(predicted.text, plain.text)
    }
  }

  test("an untrained prediction head cannot change greedy text or bypass token and context limits") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1, pastContext = true, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 40, pastEnd = true)
      def run(assist: Boolean) = Using.resource(Engine.load(file.path.toString, options.copy(assistantModel = Option.when(assist)("auto")))) { engine =>
        assertEquals(engine.assistantMode, if assist then "qwen4-nextn" else "none")
        def answer(query: CompletionRequest) =
          val stream = new StringBuilder
          val result = engine.complete(query)(piece => { stream.append(piece.text); () }).ok
          assertEquals(stream.result(), result.text)
          result
        val first = answer(request)
        if assist then assert(first.draftedTokens > first.acceptedDraftTokens)
        else assertEquals(first.draftedTokens, 0)
        assertEquals(first.finish, FinishReason.Length)
        val shared = answer(request)
        assertEquals(shared.text, first.text)
        assertEquals(shared.cachedTokens, first.promptTokens)
        assertEquals(shared.draftedTokens, first.draftedTokens)
        assertEquals(shared.acceptedDraftTokens, first.acceptedDraftTokens)
        def turns(text: String, salt: String = "a") =
          answer(request.copy(prompt = Prompt.Raw(text), maxTokens = 16, cacheSalt = salt))
        val initial = turns("aazbbzcdef")
        val matching = turns("aazbbzcxyz")
        val changed = turns("aazbbzdxyz")
        val fresh = turns("aazbbzdxyz", "b")
        assertEquals(matching.cachedTokens, 6)
        assertEquals(changed.cachedTokens, 6)
        assertEquals(fresh.cachedTokens, 0)
        assertEquals(initial.draftedTokens > 0, assist)
        assertEquals(matching.draftedTokens > 0, assist)
        // The token after the shared beginning may differ: the head goes on from the beginning alone.
        assertEquals(changed.draftedTokens > 0, assist)
        assertEquals(fresh.draftedTokens > 0, assist)
        assertEquals(changed.text, fresh.text)
        val boundary = answer(request.copy(prompt = Prompt.Raw("xyz"), maxTokens = 96))
        assertEquals(boundary.finish, FinishReason.Context)
        assertEquals(boundary.promptTokens + boundary.completionTokens, 64)
        val seeded = answer(request.copy(prompt = Prompt.Raw("banana"), sampling = SamplingParams(seed = Some(123L))))
        assertEquals(seeded.draftedTokens > 0, assist)
        val narrow = answer(request.copy(prompt = Prompt.Raw("lime"), sampling = SamplingParams.Greedy.copy(seed = Some(11L))))
        val all = answer(request.copy(prompt = Prompt.Raw("pear"), sampling = SamplingParams(topK = 0, seed = Some(22L))))
        assertEquals(narrow.draftedTokens, 0)
        assertEquals(all.draftedTokens, 0)
        val logged = answer(request.copy(prompt = Prompt.Raw("noon"), logProbs = Some(2), maxTokens = 5))
        assertEquals(logged.draftedTokens, 0)
        assertEquals(logged.logProbs.length, 5)
        Seq(first, initial, matching, changed, fresh, boundary, seeded, narrow, all, logged).map(r => (r.sampled, r.finish, r.completionTokens))
      }
      assertEquals(run(true), run(false))
    }
  }

  test("a predicted pair uses the ordinary target draws on a hit and a miss") {
    withBlock { file =>
      for hit <- Seq(true, false); pause <- Seq(false, true) do
        // The processor cannot save a state inside a pair. Supply the state of its first row
        // from an independent session and script just the token the head offers.
        class Reference extends CpuBackend:
          private var mark = Option.empty[Memory]
          var guess = Option.empty[Int]
          val shifts = scala.collection.mutable.ArrayBuffer.empty[Vector[Float]]
          override private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int,
              size: StreamSize, eps: Float, out: Buf): Unit =
            shifts += x.take(n * size.dim).toVector
            super.pairStreams(x, streams, embedding, hidden, first, n, size, eps, out)
          override def remember(from: Memory, to: Memory): Unit =
            super.remember(from, to)
            mark = Some(to)
          override private[scallama] def keepingAfter(live: Memory, after: Vector[scallama.backend.KeptAfter[Memory]]): Memory =
            assertEquals(after.map(_.rows), Vector(1))
            super.remember(mark.get, after.head.state)
            live
          override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
            if n == 1 && k == 1 && guess.isDefined then Vector(Top(Array(guess.get), Array(1f)))
            else super.top(x, n, width, k)

        Using.resource(new Reference) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 8, positions = 64)
          val options = EngineOptions(contextSize = 64, assistantMinConfidence = 0)
          val params = SamplingParams(topK = 4, seed = Some(17L))
          val request = CompletionRequest(Prompt.Raw("bcd"), params, maxTokens = if pause then 5 else 3, pastEnd = true)
          val prompt = Encoded(Input.tokens(Array(1, 2, 3)), Nil)
          val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
          val metrics = Metrics()
          val stream = new StringBuilder
          val job = Job(request, prompt, part => stream ++= part.text, metrics, tokenizer)
          val steps = Steps(Set.empty, scala.collection.mutable.Map.empty, (_, _) => ())
          Using.resources(model.predictor(64), model.newSession(64), model.newSession(64)) { (head, session, plain) =>
            val sampler = scallama.sampling.Sampler(params)
            val first = sampler.sample(plain.eval(prompt.inputs))
            val second = sampler.sample(plain.eval(Array(Input.token(first))))
            plain.mark()
            val lastScores = plain.eval(Array(Input.token(second))).clone()
            cpu.guess = Some(if hit then second else (second + 1) % model.config.vocabSize)
            val predictions = Predicting(model, head, metrics, () => false, options, asked = () => pause && job.completionTokens >= 2)
            predictions.begin(session, Some(job), 0)
            assert(!steps.advance(job, session, session.eval(prompt.inputs)))
            val finished = predictions.continue(job, session, prompt.inputs.length, steps)
            assertEquals((metrics.passes.sum(), metrics.passRows.sum(), job.drafts.verifyPasses), (1L, 2L, 1L))
            if pause then
              // The head has read the correction or the accepted token and its bonus before the scheduler pauses.
              val shifted = Vector(second) ++ Option.when(hit)(sampler.sample(lastScores))
              val table = Dequant.all(file.tensor("token_embd.weight")).map(_ * model.config.embeddingScale).grouped(model.config.dim).toVector
              assert(!finished && predictions.paused(session))
              assertEquals(cpu.shifts.last, shifted.flatMap(t => table(t).iterator))
              assertEquals(job.pending.toVector, Vector(Input.token(shifted.last)))
              assertEquals(stream.result(), tokenizer.decode(first +: shifted))
              assertEquals(session.position, prompt.inputs.length + shifted.size)
            else
              val last = sampler.sample(lastScores)
              assertEquals(finished, hit)
              if !finished then assert(steps.advance(job, session, session.eval(job.pending)))
              val answer = job.result.join().ok
              assertEquals(answer.text, tokenizer.decode(Vector(first, second, last)))
              assertEquals(stream.result(), answer.text)
              assertEquals((answer.finish, answer.draftedTokens, answer.acceptedDraftTokens), (FinishReason.Length, 1, if hit then 1 else 0))
              assertEquals(metrics.verifyPasses.sum(), 1L)
              assertEquals(session.position, 5)
              assertEquals(session.commonPrefix(prompt.inputs ++ Input.tokens(Array(first, second))), 5)
              def probe(s: model.Session) = s.eval(Array(Input.token(last))).toVector.map(java.lang.Float.floatToRawIntBits)
              assertEquals(probe(session), probe(plain))
            assertEquals(job.sampler.uniform(), sampler.uniform())
          }
        }
    }
  }

  test("a request that needs all scores does not take over what the layer began for another that was cancelled") {
    withBlock { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model     = Transformer(cpu, file, maxBatch = 8, positions = 64)
        val metrics   = Metrics()
        val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
        def made(probabilities: Option[Int]) =
          val request = CompletionRequest(Prompt.Raw("bcd"), SamplingParams.Greedy, maxTokens = 5, pastEnd = true, logProbs = probabilities)
          Job(request, Encoded(Input.tokens(Array(1, 2, 3)), Nil), _ => (), metrics, tokenizer)
        Using.resources(model.predictor(64), model.newSession(64), model.newSession(64)) { (head, session, other) =>
          val predictions   = Predicting(model, head, metrics, () => false, EngineOptions(contextSize = 64))
          val steps         = Steps(Set.empty, scala.collection.mutable.Map.empty, (_, _) => ())
          val (job, begun)  = (made(Some(2)), made(None))
          predictions.begin(session, Some(job), 0)
          predictions.begin(other, Some(begun), 0)
          // The other request ends before its first pass. This one reads its prompt in two.
          session.eval(job.prompt.inputs.take(2)): Unit
          predictions.prepare(job, session, 2)
          assert(!steps.advance(job, session, session.eval(job.prompt.inputs.drop(2))))
          assert(!predictions.continue(job, session, 1, steps))
          assertEquals((job.completionTokens, job.logProbs.size), (1, 1))
        }
      }
    }
  }

  test("verification samples the target once per token, including the bonus after an accepted proposal") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1, promptLookup = false)
      def run(assist: Boolean) = Using.resource(Engine.load(file.path.toString, options.copy(assistantModel = Option.when(assist)("auto")))) { engine =>
        val answers = for (top, seed) <- Seq(1, 2, 8, 20, 80, 20, 20, 8).zipWithIndex yield
          val sampling = SamplingParams(temperature = 0.85f, topK = top, topP = 0.91f, seed = Some(seed.toLong))
          val query = CompletionRequest(Prompt.Raw("abcdef"), sampling, maxTokens = 48, pastEnd = true, cacheSalt = seed.toString)
          val fresh = engine.complete(query)().ok
          val cached = engine.complete(query)().ok
          assertEquals(cached.cachedTokens, fresh.promptTokens)
          assertEquals(cached.sampled, fresh.sampled)
          assertEquals(cached.draftedTokens, fresh.draftedTokens)
          assertEquals(cached.acceptedDraftTokens, fresh.acceptedDraftTokens)
          assertEquals(fresh.draftedTokens > 0, assist)
          fresh
        if assist then
          assert(answers.tail.exists(_.acceptedDraftTokens > 0))
          assert(answers.exists(r => r.acceptedDraftTokens < r.draftedTokens))
        assertNotEquals(answers(5).sampled, answers(6).sampled)
        answers.map(r => (r.sampled, r.finish, r.completionTokens))
      }
      assertEquals(run(true), run(false))
    }
  }

  test("verification keeps one or both inputs and preserves all three prompt checkpoints") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      Using.resource(scallama.cuda.CudaBackend()) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 64, positions = 128)
        val boundary = model.config.indexer.get.exactUntil
        val tokens = Array.tabulate(98)(i => (i * 13 + i / 4) % 32)
        for at <- List(12, boundary - 2, boundary - 1, boundary, boundary + 1, boundary + 7) do
          val marks = List(1, at - 2, at)
          def prompt(session: model.Session): Unit =
            marks.foreach { end =>
              session.eval(Input.tokens(tokens.slice(session.position, end)))
              session.mark()
            }
          val single = Using.resource(model.newSession(128)) { session =>
            prompt(session)
            tokens.slice(at, at + 6).map(t => session.eval(Input.tokens(Array(t))).clone())
          }
          for step <- Seq(1, 2) do Using.resource(model.newSession(128)) { session =>
            prompt(session)
            for row <- 0 until 4 by step do
              val start = at + row
              val second = (tokens(start + 1) + (if step == 1 then 7 else 0)) % 32
              val pair = Array(tokens(start), second)
              if start + 1 == boundary then
                intercept[IllegalArgumentException](session.checkPair(pair)(_ => ()))
                session.eval(Input.tokens(pair.take(1))): Unit
                if step == 2 then session.eval(Input.tokens(pair.drop(1))): Unit
              else
                val width = if step == 1 then 1 else if row == 0 then 20 else 63
                session.checkPair(pair, width) { scores =>
                  for i <- 0 until step do
                    val expected = Top.of(single(row + i), width)
                    assertEquals(scores(i).indices.toSeq, expected.indices.toSeq, clues(start, step, i))
                    assertEquals(scores(i).values.toSeq, expected.values.toSeq, clues(start, step, i))
                  if step == 1 then assertEquals(session.truncate(start + 1), start + 1)
                }
            val after = session.eval(Input.tokens(Array(tokens(at + 4))))
            assertEquals(after.toSeq, single(4).toSeq, clues(at, step))
            marks.reverse.foreach(end => assertEquals(session.truncate(end), end))
          }
      }
    }
  }

  test("a confidence floor can suppress every draft, even with an explicitly requested assistant") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1,
        assistantModel = Some("auto"), assistantMinConfidence = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        assertEquals(engine.assistantMode, "qwen4-nextn")
        val query = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 20, pastEnd = true)
        val result = engine.complete(query)().ok
        assertEquals(result.draftedTokens, 0)
        assertEquals(result.completionTokens, 20)
      }
    }
  }

  private def scheduled(file: GgufFile, device: Backend, length: Int, assisted: Boolean): CompletionResult =
    val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
    val model = Transformer(device, file, maxBatch = 8, longPasses = Some(false), positions = 64)
    Using.resource(model.predictor(64)) { head =>
      val options = EngineOptions(device = if device.deviceMemory.isDefined then Device.Cuda else Device.Cpu, contextSize = 64, parallel = 1)
      val prompt = Encoded(Input.tokens(Array.tabulate(length)(_ % 20)), Nil)
      val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 12, pastEnd = true)
      val metrics = Metrics()
      val delivered = new StringBuilder
      val job = Job(request, prompt, piece => delivered.append(piece.text): Unit, metrics, tokenizer)
      val inbox = new java.util.concurrent.LinkedBlockingQueue[Command]
      inbox.put(Command.Generate(job))
      job.result.orTimeout(20, java.util.concurrent.TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
      Scheduler(model, None, None, None, None, options, sharing = false, metrics,
        Set.empty, inbox, predictor = Option.when(assisted)(head)).run()
      val result = job.result.join().ok
      assertEquals(delivered.result(), result.text)
      result
    }

  test("a waiting command runs between prediction rounds and the head resumes after it") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      def answer(assisted: Boolean, interrupt: Boolean) = cuda.DeviceBudget().withBackend { device =>
        val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
        val model = Transformer(device, file, maxBatch = 8, positions = 64)
        Using.resource(model.predictor(64)) { head =>
          val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1)
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 50, pastEnd = true)
          val metrics = Metrics()
          val inbox = new java.util.concurrent.LinkedBlockingQueue[Command]
          val seen = new java.util.concurrent.atomic.AtomicInteger(-1)
          val pieces = new java.util.concurrent.atomic.AtomicInteger
          lazy val job: Job = Job(request, Encoded(Input.tokens(Array.tabulate(6)(_ % 20)), Nil), _ =>
            if interrupt && pieces.incrementAndGet() == 3 then
              inbox.put(Command.BetweenPasses(() => seen.set(job.completionTokens), new java.util.concurrent.CompletableFuture)),
            metrics, tokenizer)
          inbox.put(Command.Generate(job))
          job.result.orTimeout(20, java.util.concurrent.TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
          Scheduler(model, None, None, None, None, options, sharing = false, metrics,
            Set.empty, inbox, predictor = Option.when(assisted)(head)).run()
          (job.result.join().ok, seen.get())
        }
      }
      val (plain, _) = answer(assisted = false, interrupt = false)
      val (whole, _) = answer(assisted = true, interrupt = false)
      val (paused, at) = answer(assisted = true, interrupt = true)
      assertEquals(plain.completionTokens, 50)
      assertEquals(whole.sampled, plain.sampled)
      assertEquals(paused.sampled, plain.sampled)
      // More rounds than one step may hold, so the bounded run pauses too.
      assert(whole.draftedTokens > Predicting.RoundsPerStep, whole.draftedTokens)
      assert(at >= 3 && at <= 6, at)
      // The head proposes again after the ordinary row that follows a pause.
      assert(paused.draftedTokens > Predicting.RoundsPerStep, paused.draftedTokens)
    }
  }

  test("a file that turns a matrix of the prediction block is refused when the model loads") {
    variant(MadeUpGguf.turned(4, 32, "output.weight", "blk.4.attn_q.weight").toMap) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val failure = intercept[IllegalArgumentException](Transformer(cpu, file, maxBatch = 4, positions = 16))
        assert(failure.getMessage.contains("unsupported turned weight blk.4.attn_q.weight"), failure.getMessage)
      }
    }
  }

  test("stop strings and the end of text end a predicted answer where they end an ordinary one") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1, pastContext = true, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 40, pastEnd = true)
      def run(assist: Boolean) = Using.resource(Engine.load(file.path.toString, options.copy(assistantModel = Option.when(assist)("auto")))) { engine =>
        def answer(query: CompletionRequest) =
          val stream = new StringBuilder
          val result = engine.complete(query)(piece => { stream.append(piece.text); () }).ok
          assertEquals(stream.result(), result.text)
          result
        val whole = answer(request)
        assertEquals(whole.draftedTokens > 0, assist)
        // A stop string from the middle of the answer, and one that two tokens spell.
        val stops = for at <- Seq(7, 15, 22); width <- Seq(1, 2) yield
          val stop = whole.text.substring(at, at + width)
          val cut = answer(request.copy(stop = Seq(stop)))
          assertEquals(cut.finish, FinishReason.Stop)
          assertEquals(cut.text, whole.text.take(whole.text.indexOf(stop)))
          (cut.text, cut.completionTokens)
        // The letter z ends a turn in this file.
        val ended = for seed <- 1L to 6L yield
          val turn = answer(request.copy(pastEnd = false, sampling = SamplingParams(temperature = 1.5f, seed = Some(seed))))
          (turn.sampled, turn.finish, turn.completionTokens)
        (whole.sampled, stops, ended)
      }
      val (plain, predicted) = (run(false), run(true))
      assert(plain(2).exists((_, finish, tokens) => finish == FinishReason.Stop && tokens < 40), plain(2))
      assertEquals(predicted, plain)
    }
  }

  for card <- Seq(false, true) do test(s"a cancelled predicted answer leaves the slot for the same prompt (CUDA $card)") {
    assume(!card || Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      def run[A](work: Backend => A): A =
        if card then cuda.DeviceBudget().withBackend(work) else Using.resource(CheckingCpu())(work)
      def answers(assisted: Boolean, cancelAt: Int) = run { device =>
        val tokenizer = scallama.tokenizer.Tokenizer.fromGguf(file)
        val model = Transformer(device, file, maxBatch = 8, positions = 64)
        Using.resource(model.predictor(64)) { head =>
          val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1)
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 30, pastEnd = true)
          val metrics = Metrics()
          val inbox = new java.util.concurrent.LinkedBlockingQueue[Command]
          val pieces = new java.util.concurrent.atomic.AtomicInteger
          def prompt = Encoded(Input.tokens(Array.tabulate(6)(_ % 20)), Nil)
          lazy val first: Job = Job(request, prompt, _ => if pieces.incrementAndGet() == cancelAt then first.result.cancel(false): Unit, metrics, tokenizer)
          val second = Job(request, prompt, _ => (), metrics, tokenizer)
          inbox.put(Command.Generate(first))
          first.result.whenComplete((_, _) => inbox.put(Command.Generate(second)))
          second.result.orTimeout(20, java.util.concurrent.TimeUnit.SECONDS).whenComplete((_, _) => inbox.put(Command.Shutdown))
          Scheduler(model, None, None, None, None, options, sharing = false, metrics,
            Set.empty, inbox, predictor = Option.when(assisted)(head)).run()
          (first.result.isCancelled, pieces.get(), second.result.join().ok)
        }
      }
      val (_, _, plain) = answers(assisted = false, cancelAt = 0)
      for at <- Seq(1, 2, 5, 9) do
        val (cancelled, sent, next) = answers(assisted = true, cancelAt = at)
        assert(cancelled, at)
        assertEquals(sent, at)
        assertEquals(next.sampled, plain.sampled, at)
        assertEquals(next.completionTokens, 30)
    }
  }

  test("a shortage in the optional head leaves ordinary decoding available") {
    withBlock { file =>
      def answer(failAt: Int, length: Int = 6) =
        val calls = new java.util.concurrent.atomic.AtomicInteger
        val failures = new java.util.concurrent.atomic.AtomicInteger
        def shortage(): Nothing =
          failures.incrementAndGet()
          throw cuda.CudaError("optional prediction buffer", outOfMemory = true)
        val device = new CpuBackend:
          override private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int,
              size: StreamSize, eps: Float, out: Buf): Unit =
            super.pairStreams(x, streams, embedding, hidden, first, n, size, eps, out)
            if calls.incrementAndGet() == failAt then shortage()
        val result = Using.resource(device)(scheduled(file, _, length, assisted = failAt > 0))
        assertEquals(failures.get(), if failAt > 0 then 1 else 0)
        assertEquals(result.draftedTokens, 0)
        (result.sampled, result.completionTokens, result.finish)
      val plain = answer(0)
      assertEquals(answer(1), plain)
      val longer = answer(0, length = 19)
      for chunk <- 1 to 3 do assertEquals(answer(chunk, length = 19), longer)
    }
  }

  test("when a two-row shortlist does not fit the scheduler completes the same answer once") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      def answer(assisted: Boolean, denied: Boolean = false) =
        val budget = cuda.DeviceBudget()
        if denied then budget.refuseTop(file.tensor("token_embd.weight").rows, 2)
        budget.withBackend(scheduled(file, _, 19, assisted))
      val plain = answer(assisted = false)
      assert(answer(assisted = true).draftedTokens > 0)
      val fallback = answer(assisted = true, denied = true)
      assertEquals(fallback.draftedTokens, 0)
      assertEquals(fallback.completionTokens, 12)
      assertEquals(fallback.sampled, plain.sampled)
      assertEquals(fallback.finish, plain.finish)
    }
  }

  test("a failed check can replay ordinary tokens from the prompt checkpoint") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      def scores(extra: Int, denied: Boolean) =
        val budget = cuda.DeviceBudget()
        budget.withBackend { gpu =>
          val model = Transformer(gpu, file, maxBatch = 8, positions = 64)
          Using.resource(model.newSession(64)) { session =>
            val prompt = Input.tokens(Array(1, 3, 5, 4, 2))
            session.savePromptOutput(session.eval(prompt), 1)
            session.mark()
            // Two winners from this tiny vocabulary use the whole row. Leave
            // the device shortlist unallocated until the greedy check.
            for i <- 1 to extra by 2 do session.checkPair(Array(i, i + 1), 2)(_ => ())

            if denied then
              // Reading the two winners is the last step, after every layer has written state.
              budget.refuseTop(model.config.vocabSize, 2)
              val failure = intercept[scallama.model.VerificationShortage] {
                session.checkPair(Array(4, 5))(_ => fail("the pair did not finish"))
              }
              assert(failure.getCause.getMessage.contains("shortlist"))
              assertEquals(session.position, 5 + extra)
            assert(session.promptOutput(prompt, 1).nonEmpty)
            session.evalEach(Array(7, 11, 13)).flatMap(_.toIndexedSeq)
          }
        }
      for extra <- Seq(0, 8, 24) do assertEquals(scores(extra, denied = true), scores(extra, denied = false))
    }
  }

  test("if even one row cannot run, report the failure of the replay and the original check") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val budget = cuda.DeviceBudget()
      budget.withBackend { gpu =>
        val model = Transformer(gpu, file, maxBatch = 8, positions = 64)
        Using.resource(model.newSession(64)) { session =>
          session.eval(Input.tokens(Array(1, 3, 5, 4, 2)))
          session.mark()
          session.checkPair(Array(6, 7), 2)(_ => ())
          for rows <- 1 to 2 do budget.refuseTop(model.config.vocabSize, rows)
          val error = intercept[cuda.CudaError](session.checkPair(Array(8, 9))(_ => fail("no room")))
          assert(error.getMessage.contains("1-row"), error.getMessage)
          assert(error.getSuppressed.exists(_.getMessage.contains("2-row")))
          assertEquals(session.position, 5)
        }
      }
    }
  }

  test("a rejected rewind buffer leaves the target at the same token") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      val budget = cuda.DeviceBudget()
      budget.withBackend { gpu =>
        val model = Transformer(gpu, file, maxBatch = 8, positions = 64)
        def after(short: Boolean) = Using.resource(model.newSession(64)) { session =>
          session.eval(Input.tokens(Array(3, 6, 7, 8)))
          session.mark()
          if short then
            budget.leave(-budget.used)
            try
              val failed = intercept[scallama.model.VerificationShortage] {
                session.checkPair(Array(9, 10))(_ => fail("unavailable checkpoint"))
              }
              assert(scallama.backend.MemoryFault.allocationFailed(failed.getCause))
              assertEquals(session.position, 4)
            finally budget.lift()
          session.eval(Input.tokens(Array(9))).toSeq
        }
        assertEquals(after(true), after(false))
      }
    }
  }

  test("automatic pairing does not change expert placement or retry for a prediction block") {
    withBlock { file =>
      val opens = new java.util.concurrent.atomic.AtomicInteger
      def open() =
        opens.incrementAndGet()
        new CpuBackend:
          override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
          override private[scallama] def prefetchAtLoad(yetToCome: Long) =
            Some(scallama.backend.ExpertLoad.NoRoom("partial placement"))
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1, assistantAsComes = true)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(engine.assistantMode, "none")
        assertEquals(opens.get(), 1)
        assertEquals(engine.assistantLeftOut, None)
      }
    }
  }

  for deviceCache <- Seq(false, true) do test(s"a pending token still fits where a pair would grow the cache (device cache $deviceCache)") {
    withBlock { file =>
      val denied = new java.util.concurrent.atomic.AtomicInteger
      val fixed = new CpuBackend:
        override private[scallama] def cudaOrdinal = Option.when(deviceCache)(0)
        override def grownKv(cache: KvCache, wanted: Seq[scallama.backend.KvLayout], rows: Int) =
          denied.incrementAndGet()
          scallama.backend.GrownKv(cache, None)
      Using.resource(fixed) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8, positions = 64)
        val options = EngineOptions(contextSize = 64, parallel = 1)
        val metrics = Metrics()
        val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 12, pastEnd = true)
        val prompt = Encoded(Input.tokens(Array(1, 2, 3, 4, 5, 6, 7)), Nil)
        val job = Job(request, prompt, _ => (), metrics, scallama.tokenizer.Tokenizer.fromGguf(file))
        val steps = Steps(Set.empty, scala.collection.mutable.Map.empty, (_, _) => ())
        Using.resources(model.predictor(64), model.newSession(64, paged = false, first = 8, cuts = false, pages = false)) { (draft, session) =>
          val predictions = Predicting(model, draft, metrics, () => false, options)
          predictions.begin(session, Some(job), 0)
          val scores = session.eval(prompt.inputs)
          session.mark()
          job.start()
          assert(job.promptDone())
          assert(!steps.advance(job, session, scores))
          val pending = job.pending.toSeq
          assert(!predictions.continue(job, session, prompt.inputs.length, steps))
          if deviceCache then
            assert(predictions.paused(session))
            assertEquals(denied.get(), 0)
          else assertEquals(denied.get(), 1)
          assertEquals(job.pending.toSeq, pending)
          assertEquals(job.drafts.drafted, 0)
          session.eval(job.pending)
          assertEquals(session.position, 8)
        }
      }
    }
  }

  test("attention trial failures reach the caller when prediction was requested") {
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, parallel = 1, contextAsFits = true, assistantModel = Some("auto"))
      def attempt(failure: Throwable) =
        val first = new java.util.concurrent.atomic.AtomicBoolean(true)
        def open() = new CpuBackend:
          override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
          override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
          override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int): Unit =
            if first.getAndSet(false) then throw failure
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open())))(_ => ())
      val scarce = cuda.CudaError("attention trial", outOfMemory = true)
      assert(intercept[cuda.CudaError](attempt(scarce)) eq scarce)
      val failed = cuda.CudaError("attention trial", outOfMemory = true)
      failed.addSuppressed(IllegalStateException("could not release scratch"))
      assert(intercept[cuda.CudaError](attempt(failed)) eq failed)
      val fault = IllegalArgumentException("invalid attention trial")
      assert(intercept[IllegalArgumentException](attempt(fault)) eq fault)
    }
  }

  test("the first target slot can reuse the memory from deferred attention trials") {
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, parallel = 1, contextAsFits = true, assistantModel = Some("auto"))
      val trial = new java.util.concurrent.atomic.AtomicBoolean
      val reused = new java.util.concurrent.atomic.AtomicBoolean
      def open() = new CpuBackend:
        override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
        override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
        override private[scallama] def passScratch[A](run: => A): A =
          try run
          finally if trial.getAndSet(false) then reused.set(true)
        override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int): Unit =
          trial.set(true)
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          if trial.get() then throw cuda.CudaError("busy attention workspace", outOfMemory = true)
          super.kvCache(layout)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(engine.assistantMode, "qwen4-nextn")
        assert(reused.get())
      }
    }
  }

  test("the longer passes take their memory only where a part of the experts stays off the device") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(16384))) { file =>
      val payload = 8L << 20
      val slots = 2
      def cache(positions: Int) = 1024L * positions
      /** What the rows of a pass take when the experts are placed on a card of `total` bytes, and the context. */
      def load(total: Long, context: Option[Int]) =
        val rows, caches, atPlacement = new java.util.concurrent.atomic.AtomicLong
        def open() = new CpuBackend:
          private def left = total - rows.get()
          override def deviceMemory = Some(scallama.backend.MemoryUse(left, total))
          override def alloc(elems: Int): Buf = { rows.addAndGet(elems * 4L); super.alloc(elems) }
          override private[scallama] def discardResidual(previous: Buf): Unit = rows.addAndGet(-previous.length * 4L): Unit
          override private[scallama] def recurrentBytes(planes: Seq[Long], slots: Int) = 0L
          override def kvCacheBytes(layout: scallama.backend.KvLayout): Long = cache(layout.positions)
          override def kvCache(layout: scallama.backend.KvLayout): KvCache = { caches.addAndGet(cache(layout.positions)); super.kvCache(layout) }
          override def reserve(bytes: Long, lending: Long): Unit = caches.addAndGet(bytes): Unit
          override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(left - payload)
          override private[scallama] def lentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(left)
          override private[scallama] def holdsExperts(yetToCome: Long) = left - payload >= caches.get() + yetToCome
          override private[scallama] def prefetchAtLoad(yetToCome: Long) = { atPlacement.set(rows.get()); None }
        val options = EngineOptions(device = Device.Cuda, contextSize = context.getOrElse(4096), contextAsFits = context.isEmpty, parallel = slots)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open())))(engine => (atPlacement.get(), engine.slotContext))
      val (short, _) = load(1L << 30, Some(4096))
      val (long, _)  = load(payload, Some(4096))
      // The state in four streams, the n-grams' rows and the rows of the model's width, and a batch of each beside them.
      assertEquals(long - short, 4L * Transformer.DefaultBatch * (4 * 32 + 32 + 32) * 4 - 3 * 4)
      // Room for all experts beside passes of one batch, and not a byte more: they and the context have it.
      assertEquals(load(short + payload + slots * cache(4096), Some(4096)), (short, 4096))
      assertEquals(load(short + payload + slots * cache(4096) - 1, Some(4096)), (long, 4096))
      // Where the engine chooses, experts that all fit beside 5,000 positions give way like those that do not:
      // the context is what the card holds without them, no shorter than a card with a byte less takes below.
      val ample = short + payload + slots * cache(5000)
      assertEquals(load(ample, None), (long, ((ample - long - 3 * 4) / (slots * 1024)).toInt))
      // A byte less than the least context needs: the experts share, and the context leaves room for the longer passes.
      val scarce = short + payload + slots * cache(scallama.model.SessionCache.First) - 1
      val (rows, positions) = load(scarce, None)
      assertEquals((rows, positions.toLong), (long, (scarce - long - 3 * 4) / (slots * 1024)))
      assert(positions > 5000, clues(positions))
    }
  }

  test("the larger pass includes the prediction layer's own full index") {
    withBlock { file =>
      val config = model.ModelConfig.fromGguf(file)
      val ix = config.indexer.get
      def withoutKv(n: Int) = model.NextToken.bytes(file, config, n, _ => 0L)
      val n = 96
      assertEquals(withoutKv(n) - withoutKv(ix.exactUntil), (n + n / ix.block) * ix.headDim * 4L)
    }
  }

  test("fitting both caches counts the target's index growth once") {
    val n = 8192
    variant(Map("qwen4exp.context_length" -> Meta.Num(n))) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = n, parallel = 1, contextAsFits = false, assistantModel = Some("auto"))
      val asked = new java.util.concurrent.atomic.AtomicBoolean
      def open() = new CpuBackend:
        private val held = new java.util.concurrent.atomic.AtomicLong
        override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
        override def reserve(bytes: Long, lending: Long): Unit = held.addAndGet(bytes): Unit
        override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) =
          // The fit checks the entire target explicitly, including its initial state.
          if first == 0 && state.isEmpty then
            asked.set(true)
            assertEquals(held.get() - reserved, 0L)
          Some(1L << 30)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(engine.slotContext, n)
        assert(asked.get())
      }
    }
  }

  test("only an explicit head request can spend an automatic context extension on prediction") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(16384))) { file =>
      def load(force: Boolean, size: Option[Int] = None, refuse: Boolean = false, page: Long = 1L) =
        val options = EngineOptions(device = Device.Cuda, contextSize = size.getOrElse(4096), contextAsFits = size.isEmpty,
          parallel = 1, assistantAsComes = !force, assistantModel = Option.when(force)("auto"))
        val measured = scala.collection.mutable.ArrayBuffer.empty[Int]
        def open() = new CpuBackend:
          override def calibrateAttention(heads: Seq[Heads], positions: Int, rows: Int): Unit =
            measured += positions
          override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
          // A fixed allocation can cost more than the prediction tensors in the file.
          // Simulate an extra MiB for their slab, then charge both key and value planes.
          private val head = new java.util.concurrent.atomic.AtomicLong
          override def weight(t: scallama.gguf.TensorInfo): Weight =
            if t.name.contains(".nextn.") then head.set(1L << 20)
            super.weight(t)
          override private[scallama] def allocationBytes(bytes: Long): Long = Math.ceilDiv(bytes, page) * page
          override def kvCache(layout: scallama.backend.KvLayout): KvCache =
            if layout.layers.size == 1 then head.addAndGet(2 * allocationBytes(kvCacheBytes(layout) / 2)): Unit
            super.kvCache(layout)
          override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some((12L << 20) - head.get())
          override private[scallama] def recurrentBytes(planes: Seq[Long], slots: Int) = 0L
          override def kvCacheBytes(layout: scallama.backend.KvLayout): Long = 1024L * layout.positions
          override private[scallama] def prefetchAtLoad(yetToCome: Long) =
            Option.when(refuse)(scallama.backend.ExpertLoad.NoRoom("expert scratch space exhausted"))
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
          assertEquals(measured.toList, List(engine.slotContext))
          (engine.assistantMode, engine.slotContext)
        }
      assertEquals(load(force = false), ("none", 12288))
      val (mode, context) = load(force = true)
      assertEquals(mode, "qwen4-nextn")
      assertEquals(context, 5632)
      assertEquals(load(force = true, Some(context)), (mode, context))
      intercept[IllegalArgumentException](load(force = true, Some(context + 1)))
      // Each plane of the target and head takes whole pages. At 4,097 rows
      // the four planes together would occupy 12 MiB before the fixed MiB.
      assertEquals(load(force = true, page = 1L << 20), (mode, 4096))
      assertEquals(load(force = false, Some(context + 1)), ("none", context + 1))
      val shortage = intercept[IllegalArgumentException](load(force = true, refuse = true))
      assert(shortage.getMessage.contains("expert scratch space exhausted"), shortage.getMessage)
    }
  }

  test("the head takes its cache on the first proposal and grows it with the shifted prefix") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(8192))) { file =>
      val sizes = scala.collection.mutable.ArrayBuffer.empty[Int]
      val cpu = new CpuBackend:
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          if layout.layers.length == 1 then sizes += layout.positions
          super.kvCache(layout)
      Using.resource(cpu) { device =>
        val model = Transformer(device, file, maxBatch = 64, positions = 8192)
        Using.resources(model.predictor(8192), model.newSession(8192)) { (head, session) =>
          assertEquals(sizes.toList, Nil)
          val tokens = Array.tabulate(64)(i => i % 32)
          val shifted = tokens.tail :+ tokens.head
          def read(start: Int): Int =
            session.eval(Input.tokens(tokens))
            head.advance(shifted, start, ask = true).get
          val first = read(0)
          assertEquals(sizes.head, scallama.model.SessionRoom.fitting(64, scallama.model.SessionCache.Small, head.context))
          val end = (sizes.head / 64 * 64).min(head.context - 64)
          val results = (64 to end by 64).map(read)
          assert(sizes.last > end && sizes.last <= head.context, sizes)
          // A cache allocated whole from the beginning sees exactly the same sequence.
          val fixed = new CpuBackend:
            override def growsKv = false
          Using.resource(fixed) { other =>
            val reference = Transformer(other, file, maxBatch = 64, positions = 8192)
            Using.resources(reference.predictor(8192), reference.newSession(8192)) { (draft, plain) =>
              val expected = (0 to end by 64).map { start =>
                plain.eval(Input.tokens(tokens))
                draft.advance(shifted, start, ask = true).get
              }
              assertEquals(first +: results, expected)
            }
          }
        }
      }
    }
  }

  private class Resident extends CheckingCpu():
    override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
    override private[scallama] def stateParking(shape: StateParking.Shape, reading: Long, budget: Option[Long]) =
      Right(CpuStateParking(shape, budget.get))

  test("greedy and seeded answers survive losing the prediction cache during verification") {
    withBlock { file =>
      for sampling <- Seq(SamplingParams.Greedy, SamplingParams(topK = 8, seed = Some(17L))) do
        def answer(mode: String) =
          val released = new java.util.concurrent.atomic.AtomicInteger
          def open() = new Resident:
            private val lenders = scala.collection.mutable.ArrayBuffer.empty[() => Boolean]
            override def onKvShortage(reclaim: () => Boolean, last: Boolean): Unit = if last then lenders += reclaim
            override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
              if mode == "pressure" && n == 2 then
                for give <- lenders if give() do released.incrementAndGet()
              super.top(x, n, width, k)
          val options = EngineOptions(device = Device.Cuda, contextSize = 96, promptLookup = false,
            assistantAsComes = mode == "chosen", assistantModel = Option.when(mode == "pressure" || mode == "forced")("auto"))
          val request = CompletionRequest(Prompt.Raw("abcdef"), sampling, maxTokens = 48, pastEnd = true)
          Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
            val first = engine.complete(request)().ok
            val again = engine.complete(request)().ok
            if mode == "pressure" then
              assertEquals(released.get(), 1)
              assertEquals(first.draftedTokens, 1)
              assertEquals(again.draftedTokens, 0)
              assertEquals(engine.assistantMode, "none")
            else assertEquals(first.draftedTokens > 0, mode != "off")
            Seq(first, again).map(r => (r.sampled, r.text, r.finish, r.completionTokens))
          }
        val plain = answer("off")
        for mode <- Seq("forced", "pressure", "chosen") do assertEquals(answer(mode), plain, mode)
    }
  }

  test("a parked conversation cannot borrow another prompt's shifted prediction prefix") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(512))) { file =>
      val n = 255
      val first = "a" * n + "z"
      def run(assisted: Boolean) =
        val options = EngineOptions(device = Device.Cuda, contextSize = 512, promptLookup = false,
          assistantModel = Option.when(assisted)("auto"), parkedBytes = Some(1000L), adapting = false)
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => Resident()))) { engine =>
          def ask(text: String) = engine.complete(CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = 16, pastEnd = true))().ok
          val a = ask(first + "cdef")
          val b = ask("b" * n + "zcdef")
          assertEquals(b.draftedTokens > 0, assisted)
          val restored = ask(first + "cxyz")
          assertEquals(restored.cachedTokens, n + 1)
          assertEquals(restored.draftedTokens, 0)
          Seq(a, b, restored).map(_.sampled)
        }
      assertEquals(run(true), run(false))
    }
  }

  test("the prediction budget counts every tensor behind the recorded Qwen4 target") {
    val digest = "sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5"
    val path = Fixtures.qwen4Model.filter(_.getFileName.toString == digest)
    assume(path.isDefined, "requires the recorded Qwen4 Q4_K_M")
    Using.resource(GgufFile.open(path.get)) { file =>
      val config = model.ModelConfig.fromGguf(file)
      assert(model.NextToken.sameFormats(file, config))
      val weights = file.tensors.values.filter(_.name.startsWith(s"blk.${config.layers}.")).toSeq.sortBy(_.name)
      val (routed, fixed) = weights.partition(_.name.contains("_exps."))
      assertEquals(routed.map(_.data.byteSize()).sum, 522190848L)
      assertEquals(fixed.map(_.data.byteSize()).sum, 34897152L)
      val configBytes = model.NextToken.bytes(file, config, 8192, width => width * 2L)
      assertEquals(configBytes, 522190848L + 34897152L + 22020096L)
    }
  }

  test("a refused first allocation of private KV retires the head and keeps the pending token") {
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 96, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 16, pastEnd = true)
      def answer(assisted: Boolean, heap: Boolean) =
        val refusals = new java.util.concurrent.atomic.AtomicInteger
        def open() = new Resident:
          override def kvCache(layout: scallama.backend.KvLayout): KvCache =
            if layout.layers.size == 1 then
              refusals.incrementAndGet()
              if heap then throw OutOfMemoryError("no host memory for private cache")
              else throw cuda.CudaError("no device memory for private cache", outOfMemory = true)
            super.kvCache(layout)
        val opts = options.copy(assistantModel = Option.when(assisted)("auto"))
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, opts, Some(() => open()))) { engine =>
          val results = Seq(request, request.copy(cacheSalt = "other")).map(engine.complete(_)().ok)
          assertEquals(engine.assistantMode, "none")
          assertEquals(refusals.get(), if assisted then 1 else 0)
          assert(results.forall(_.draftedTokens == 0))
          results.map(_.sampled)
        }
      val plain = answer(false, false)
      for heap <- Seq(false, true) do assertEquals(answer(true, heap), plain)
    }
  }

  test("a refused larger prediction cache releases the old one and the target still finishes") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(2048))) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 2048, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("a" * 510), SamplingParams(topK = 8, seed = Some(23L)), maxTokens = 24, pastEnd = true)
      def answer(force: Boolean) =
        val sizes = scala.collection.mutable.ArrayBuffer.empty[Int]
        val freed = new java.util.concurrent.atomic.AtomicInteger
        def open() = new Resident:
          override def kvCache(layout: scallama.backend.KvLayout): KvCache =
            if layout.layers.size == 1 then
              sizes += layout.positions
              if sizes.length > 1 then throw cuda.CudaError("growing the head", outOfMemory = true)
            super.kvCache(layout)
          override def releaseKv(cache: KvCache): Unit =
            if cache.layout.layers.size == 1 then freed.incrementAndGet(): Unit
            super.releaseKv(cache)
        val opts = options.copy(assistantModel = Option.when(force)("auto"))
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, opts, Some(() => open()))) { engine =>
          val result = engine.complete(request)().ok
          if force && scallama.model.SessionCache.Small == 512 then
            assertEquals(sizes.length, 2)
            assertEquals(freed.get(), 1)
            assertEquals(engine.assistantMode, "none")
            assert(result.draftedTokens > 0)
          (result.sampled, result.finish, result.completionTokens)
        }
      assertEquals(answer(true), answer(false))
    }
  }

  test("automatic prediction leaves the plain context and retries a late expert refusal without the head") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(8192))) { file =>
      def load(resident: Long, fail: Boolean = false, slots: Int = 1) =
        val opens = new java.util.concurrent.atomic.AtomicInteger
        val heads = new java.util.concurrent.atomic.AtomicInteger
        val options = EngineOptions(device = Device.Cuda, parallel = slots, contextAsFits = true, assistantAsComes = true)
        def open() =
          opens.incrementAndGet()
          new CheckingCpu():
            override def deviceMemory = Some(scallama.backend.MemoryUse(1L << 30, 1L << 30))
            override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(resident)
            override private[scallama] def lentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
            override def weight(t: scallama.gguf.TensorInfo): Weight =
              if t.name.endsWith(".nextn.eh_proj.weight") then heads.incrementAndGet(): Unit
              super.weight(t)
            override private[scallama] def prefetchAtLoad(yetToCome: Long) =
              Option.when(fail && opens.get() == 1)(scallama.backend.ExpertLoad.NoRoom("late expert refusal"))
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
          assertEquals(engine.slotContext, 8192)
          (engine.assistantMode, opens.get(), heads.get())
        }
      assertEquals(load(1L << 30), ("qwen4-nextn", 1, 1))
      assertEquals(load(1L << 30, fail = true), ("none", 2, 1))
      assertEquals(load(1L << 30, slots = 2), ("qwen4-nextn", 1, 1))
      assertEquals(load(1L), ("none", 1, 0))
    }
  }


  test("automatic prediction loads beside lent experts, and rests with its cache given back while some are away") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(8192))) { file =>
      val whole = new java.util.concurrent.atomic.AtomicBoolean(true)
      val heads = new java.util.concurrent.atomic.AtomicInteger
      // Room for the first positions of both caches, and not for all of them.
      def open() = new Resident:
        override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(12L << 20)
        override private[scallama] def lentKvRoom(reserved: Long, first: Long, state: Seq[Long]) = Some(1L << 30)
        override private[scallama] def recurrentBytes(planes: Seq[Long], slots: Int) = 0L
        override def kvCacheBytes(layout: scallama.backend.KvLayout): Long = 1024L * layout.positions
        override private[scallama] def expertsBorrow = true
        override private[scallama] def expertsLentWhole = whole.get()
        override def kvCache(layout: scallama.backend.KvLayout): KvCache =
          if layout.layers.size == 1 then heads.incrementAndGet(): Unit
          super.kvCache(layout)
        override def releaseKv(cache: KvCache): Unit =
          if cache.layout.layers.size == 1 then heads.decrementAndGet(): Unit
          super.releaseKv(cache)
      val options = EngineOptions(device = Device.Cuda, contextAsFits = true, assistantAsComes = true, promptLookup = false)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals((engine.assistantMode, engine.slotContext), ("qwen4-nextn", 8192))
        // Each kind of sampling has times of its own, so what one measured keeps no other from drafting.
        def answer(text: String, sampling: SamplingParams = SamplingParams.Greedy) =
          engine.complete(CompletionRequest(Prompt.Raw(text), sampling, maxTokens = 24, pastEnd = true))().ok
        assert(answer("abcdef").draftedTokens > 0)
        assertEquals(heads.get(), 1)
        whole.set(false)
        val seeded = SamplingParams(topK = 8, seed = Some(17L))
        assertEquals((answer("lime", seeded).draftedTokens, heads.get()), (0, 0))
        whole.set(true)
        assert(answer("pear", seeded).draftedTokens > 0)
      }
    }
  }

  test("with several slots a request alone is drafted for, and none while two run") {
    withBlock { file =>
      def answers(chosen: Boolean) =
        val options = EngineOptions(device = Device.Cuda, contextSize = 96, parallel = 2, assistantAsComes = chosen, promptLookup = false)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => new Resident))) { engine =>
          assertEquals(engine.assistantMode, if chosen then "qwen4-nextn" else "none")
          def ask(text: String, most: Int = 40)(told: => Unit) =
            engine.complete(CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = most, pastEnd = true))(_ => told).ok
          val alone = ask("abcdef")(())
          assertEquals(alone.draftedTokens > 0, chosen)
          val started = new java.util.concurrent.CountDownLatch(4)
          val first = Future(ask("lime", 80)(started.countDown()))
          started.await()
          val second = ask("pear", 12)(())
          assertEquals(second.draftedTokens, 0)
          Seq(alone, Await.result(first, Duration(1, "min")), second).map(_.sampled)
        }
      assertEquals(answers(true), answers(false))
    }
  }

  test("a prompt that begins like the last one is drafted for, in its slot and in another") {
    variant(Map("qwen4exp.context_length" -> Meta.Num(1024))) { file =>
      def run(chosen: Boolean) =
        val options = EngineOptions(device = Device.Cuda, contextSize = 1024, parallel = 2, assistantAsComes = chosen, promptLookup = false)
        // Four answers of eight tokens end before the engine has timed enough rounds to judge the head.
        def served(prompts: (String, String)*)(cached: Int*) =
          Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => Resident()))) { engine =>
            val answers = prompts.map((text, salt) =>
              engine.complete(CompletionRequest(Prompt.Raw(text), SamplingParams.Greedy, maxTokens = 8, pastEnd = true, cacheSalt = salt))().ok)
            assertEquals(answers.map(_.cachedTokens), cached)
            assertEquals(answers.map(_.draftedTokens > 0), prompts.map(_ => chosen))
            answers.map(_.sampled)
          }
        // A turn ends within what they share, so the second prompt continues the slot of the first.
        val turn = "a" * 63 + "z"
        val same = served((turn + "b" * 300, ""), (turn + "c" * 300, ""))(0, 64)
        // No turn ends here. The second prompt takes the free slot and leaves a mark where the two
        // part. The third begins in the first slot with a copy up to that mark. The last has another salt.
        val long  = "a" * 300
        val other = served((long + "b" * 500, ""), (long + "c" * 500, ""), (long + "d" * 500, ""), (long + "e" * 500, "other"))(0, 0, 300, 0)
        same ++ other
      assertEquals(run(true), run(false))
    }
  }

  test("automatic prediction keeps the target's readers even if the head uses a different expert format") {
    variant(experts = Some(GgmlType.IQ4_NL)) { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 64, parallel = 1, assistantAsComes = true)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => new Resident))) { engine =>
        assertEquals(engine.assistantMode, "none")
        assertEquals(engine.assistantLeftOut, None)
      }
    }
  }

  test("only automatic prediction stops after measured rounds lose to the target alone") {
    withBlock { file =>
      def rounds(automatic: Boolean, slow: Boolean, copying: Boolean = false): Int = Using.resource(new Resident) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8, positions = 96)
        val params = SamplingParams(topK = 4, seed = Some(17L))
        val request = CompletionRequest(Prompt.Raw("bcd"), params, maxTokens = 90, pastEnd = true)
        val prompt = Encoded(Input.tokens(Array(1, 2, 3)), Nil)
        val metrics = Metrics()
        val steps = Steps(Set.empty, scala.collection.mutable.Map.empty, (_, _) => ())
        val options = EngineOptions(contextSize = 96, assistantAsComes = automatic, assistantModel = Option.unless(automatic)("auto"))
        Using.resource(model.predictor(96)) { head =>
          // Each trial reads the clock twice. The plain trials come first.
          val reads = new java.util.concurrent.atomic.AtomicInteger
          def time(): Long =
            val read = reads.getAndIncrement()
            if read % 2 == 0 then 0L
            else if read < 2 * DraftLength.Trials then 10L
            else if slow then 30L else 5L
          val predictions = Predicting(model, head, metrics, () => false, options, copies = (_, _) => copying, clock = () => time())
          // The trial goes on in a second answer, as the context has no room for all of it in one.
          val drafted = Seq.fill(2) {
            val job = Job(request, prompt, _ => (), metrics, scallama.tokenizer.Tokenizer.fromGguf(file))
            Using.resource(model.newSession(96)) { session =>
              predictions.begin(session, Some(job), 0)
              assert(!steps.advance(job, session, session.eval(prompt.inputs)))
              predictions.continue(job, session, prompt.inputs.length, steps): Unit
            }
            // The last round of an answer starts the clock and ends without a second reading.
            if reads.get() % 2 == 1 then reads.incrementAndGet(): Unit
            job.drafts.drafted
          }
          assertEquals(reads.get() > 0, automatic && !copying)
          drafted.sum
        }
      }
      // The first proposal of an answer is checked with its prompt and is no part of the trial.
      val probes = 2 + DraftLength.PairTrial
      assertEquals(rounds(automatic = true, slow = true), probes)
      assert(rounds(automatic = true, slow = false) > probes)
      assert(rounds(automatic = false, slow = true) > probes)
      // An answer that copies its text is left to prompt lookup after the first proposal.
      assertEquals(rounds(automatic = true, slow = false, copying = true), 2)
    }
  }

  test("a Qwen4 pair uses the target's unseeded profile only for an unseeded answer") {
    withBlock { file =>
      for sampling <- Seq(SamplingParams.Greedy, SamplingParams(topK = 4, seed = Some(33L))) do
        val profiles = scala.collection.mutable.ArrayBuffer.empty[Boolean]
        val inside = new java.util.concurrent.atomic.AtomicBoolean
        def open() = new Resident:
          override private[scallama] def unseededStep[A](body: => A): A =
            inside.set(true)
            try body finally inside.set(false)
          override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
            if n == 2 then profiles += inside.get()
            super.top(x, n, width, k)
        val options = EngineOptions(device = Device.Cuda, contextSize = 96, assistantModel = Some("auto"), promptLookup = false)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
          val result = engine.complete(CompletionRequest(Prompt.Raw("abcdef"), sampling, maxTokens = 16, pastEnd = true))().ok
          assert(result.draftedTokens > 0)
          assertEquals(profiles.toList, List.fill(result.draftedTokens)(sampling.seed.isEmpty))
        }
    }
  }

  test("a failed room estimate for the optional layer leaves the plain target loadable") {
    withBlock { file =>
      def open() = new Resident:
        override private[scallama] def residentKvRoom(reserved: Long, first: Long, state: Seq[Long]) =
          throw cuda.CudaError("head estimate", outOfMemory = true)
      val options = EngineOptions(device = Device.Cuda, contextSize = 96, assistantAsComes = true)
      Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(engine.assistantMode, "none")
        assertEquals(engine.slotContext, 96)
      }
    }
  }

  test("a Qwen4 head borrows the target's linear attention buffer when its joined rows fit") {
    withBlock { file =>
      val sizes = scala.collection.mutable.ArrayBuffer.empty[Int]
      val counting = new CpuBackend:
        override def alloc(elems: Int): Buf = { sizes += elems; super.alloc(elems) }
      Using.resource(counting) { cpu =>
        val target = Transformer(cpu, file, maxBatch = Transformer.DefaultBatch, positions = 96)
        val rows = model.NextToken.batch(target.maxPass, 96)
        val joined = 2 * rows * target.config.streams.get.count * target.config.dim
        assert(target.config.delta.get.mixedDim * target.maxBatch >= joined)
        sizes.clear()
        Using.resource(target.predictor(96)) { _ =>
          assert(!sizes.contains(joined), sizes.toList)
        }
      }
    }
  }

  test("on CUDA an automatically admitted head preserves greedy and seeded answers at the same context") {
    assume(Fixtures.hasCuda, "no CUDA device")
    withBlock { file =>
      def run(chosen: Boolean) =
        val options = EngineOptions(device = Device.Cuda, contextSize = 96, parallel = 1, kvCacheType = scallama.backend.KvCacheType.Native,
          assistantAsComes = chosen, promptLookup = false)
        Using.resource(Engine.load(file.path.toString, options)) { engine =>
          assertEquals(engine.slotContext, 96)
          assertEquals(engine.assistantMode, if chosen then "qwen4-nextn" else "none")
          Seq(SamplingParams.Greedy, SamplingParams(topK = 8, seed = Some(17L))).map { sampling =>
            val result = engine.complete(CompletionRequest(Prompt.Raw("abcdef"), sampling, maxTokens = 48, pastEnd = true))().ok
            if sampling == SamplingParams.Greedy then assertEquals(result.draftedTokens > 0, chosen)
            (result.sampled, result.finish, result.completionTokens)
          }
        }
      assertEquals(run(true), run(false))
    }
  }

  test("a missing prompt mark keeps the answer on ordinary steps") {
    withBlock { file =>
      val marks = new java.util.concurrent.atomic.AtomicInteger
      def open() = new Resident:
        override def remember(from: Memory, to: Memory): Unit =
          marks.incrementAndGet()
          throw cuda.CudaError("prompt checkpoint", outOfMemory = true)
      val options = EngineOptions(device = Device.Cuda, contextSize = 96, assistantAsComes = true, promptLookup = false)
      val request = CompletionRequest(Prompt.Raw("abcdef"), SamplingParams.Greedy, maxTokens = 24, pastEnd = true)
      def run(chosen: Boolean) =
        val settings = options.copy(assistantAsComes = chosen)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, settings, Some(() => open()))) { engine =>
          assertEquals(engine.assistantMode, if chosen then "qwen4-nextn" else "none")
          val result = engine.complete(request)().ok
          assertEquals(result.draftedTokens, 0)
          result.sampled
        }
      assertEquals(run(true), run(false))
      assert(marks.get() >= 2)
    }
  }

  test("automatic prediction leaves lookup available when it hands the answer back") {
    withBlock { file =>
      val options = EngineOptions(device = Device.Cuda, contextSize = 96, assistantAsComes = true, promptLookup = true)
      val request = CompletionRequest(Prompt.Raw("abcabcabcabc"), SamplingParams.Greedy, maxTokens = 48, pastEnd = true)
      def run(chosen: Boolean) =
        val settings = options.copy(assistantAsComes = chosen)
        Using.resource(Engine("target", GgufFile.open(file.path), _ => None, None, settings, Some(() => new Resident))) { engine =>
          assertEquals(engine.assistantMode, if chosen then "qwen4-nextn" else "none")
          val result = engine.complete(request)().ok
          if chosen then assert(!server.MetricsReport.json(engine)("tokens").obj.contains("lookup_drafted"))
          (engine.promptLookup, result.sampled)
        }
      assertEquals(run(true), run(false))
    }
  }
