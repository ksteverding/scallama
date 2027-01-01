package scallama.model

import scallama.{CompletionRequest, Device, Engine, EngineOptions, PredictionFixture, Prompt, Top}
import scallama.Fixtures.ok
import scallama.backend.{CheckingCpu, CpuBackend}
import scallama.cpu.{DenseProducts, ExpertArithmetic}
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scala.util.{Failure, Try, Using}

class SplitPredictionSuite extends munit.FunSuite:
  // Both sides of the boundary have layers of linear attention and layers with a KV cache.
  private def model[A](run: GgufFile => A): A = PredictionFixture.file(6, full = 2)(run)

  private def card(split: DensePlacement): CheckingCpu = new CheckingCpu:
    override private[scallama] def splitting: Boolean = true
    override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] = Some(split)

  test("a dense Qwen with linear attention can split with or without its prediction layer") {
    model { file =>
      val config = ModelConfig.fromGguf(file)
      val request = DenseRequest(file, config, batch = 8, positions = 64, slots = 1)
      assertEquals(request.obstacle, None)
      assertEquals(request.copy(predictionMode = DenseRequest.Prediction.Layer).obstacle, None)
      val convolution = config.copy(architecture = Architecture.Lfm3, delta = None, conv = Some(3))
      assert(request.copy(config = convolution).obstacle.nonEmpty)
      assert(request.copy(config = config.copy(architecture = Architecture.Qwen4)).obstacle.nonEmpty)
    }
  }

  test("a split check keeps exactly the accepted prefix on both devices and can still return to a prompt mark") {
    model { file =>
      Using.Manager { use =>
        val whole = Transformer(use(CpuBackend()), file, maxBatch = 8)
        val split = DensePlacement(3, use(CpuBackend()), None, "split Qwen")
        val target = Transformer(use(card(split)), file, maxBatch = 8)
        val tokens = Array.tabulate(16)(i => (i * 13 + 5) % 64)
        val reference = use(whole.newSession(64))
        val expected = tokens.map(id => reference.eval(Array(Input.token(id))).toVector)
        val prompt = 6
        for proposed <- 1 to PredictionLayer.Most; accepted <- 0 to proposed do
          Using.resource(target.newSession(64)) { session =>
            assertEquals(session.eval(Input.tokens(tokens.take(prompt))).toVector, expected(prompt - 1))
            session.mark()
            val inputs = Array.tabulate(proposed + 1) { i =>
              val token = tokens(prompt + i)
              Input.token(if i <= accepted then token else (token + 1) % 64)
            }
            val rows = target.evalTogetherEach(Seq(session -> inputs), Sources.none, Seq(inputs.length), None, () => (), decode = true).head
            for i <- 0 to accepted do rows(i) match
              case all: Array[Float] => assertEquals(all.toVector, expected(prompt + i), clues(proposed, accepted, i))
              case _: Top => fail("the check needs every logit")
            val end = prompt + 1 + accepted
            assertEquals(session.truncate(end), end)
            for i <- end until tokens.length do
              assertEquals(session.eval(Array(Input.token(tokens(i)))).toVector, expected(i), clues(proposed, accepted, i))
            assertEquals(session.truncate(prompt + 1), prompt)
            assertEquals(session.eval(Array(Input.token(tokens(prompt)))).toVector, expected(prompt))
          }
      }.get
    }
  }

  test("a split check that finds no memory leaves the sequence on both devices where it was, wherever it stops") {
    model { file =>
      Using.Manager { use =>
        // The rows that go from one device to the other and the logits that come back: each of these is refused once.
        var until = Option.empty[Int]
        def crossing(): Unit =
          until = until.map(_ - 1)
          if until.contains(0) then throw CudaError("refused", outOfMemory = true)
        val whole = Transformer(use(CpuBackend()), file, maxBatch = 8)
        val split = DensePlacement(3, use(CpuBackend()), None, "split Qwen")
        val card  = new CheckingCpu:
          override private[scallama] def splitting: Boolean = true
          override private[scallama] def densePlacement(file: GgufFile): Option[DensePlacement] = Some(split)
          override def write(dst: Buf, src: Array[Float], elems: Int): Unit = { crossing(); super.write(dst, src, elems) }
          override def read(b: Buf, offset: Int, out: Array[Float]): Unit   = { crossing(); super.read(b, offset, out) }
        val target = Transformer(use(card), file, maxBatch = 8)
        val tokens = Array.tabulate(12)(i => (i * 13 + 5) % 64)
        val reference = use(whole.newSession(64))
        val expected = tokens.map(id => reference.eval(Array(Input.token(id))).toVector)
        def refusedAt(place: Int): Boolean = Using.resource(target.newSession(64)) { session =>
          session.eval(Input.tokens(tokens.take(6))): Unit
          session.mark()
          until = Some(place)
          val seen = Try(target.evalTogetherEach(Seq(session -> Input.tokens(Array(7, 9))), Sources.none, Seq(2), None, () => (), retryable = true))
          until = None
          seen match
            case Failure(_: VerificationShortage) =>
              for i <- 6 until tokens.length do assertEquals(session.eval(Array(Input.token(tokens(i)))).toVector, expected(i), clues(place, i))
              true
            case other =>
              other.get: Unit
              false
        }
        assert(Iterator.from(1).takeWhile(refusedAt).size >= 2)
      }.get
    }
  }

  test("the split prediction layer drafts and preserves greedy and seeded answers") {
    model { file =>
      val width = file.tensors.valuesIterator.filter(_.shape.length == 2).map(_.cols).max
      def host = CpuBackend(products = Some(DenseProducts(width, 2, ExpertArithmetic.Float32, repeatable = true)))
      def answers(enabled: Boolean) = Using.resource(host) { cpu =>
        val options = EngineOptions(device = Device.Cuda, contextSize = 128, assistantAsComes = enabled, promptLookup = false)
        val price = Option.when(enabled)(DenseDraftCost(_ => 1e6, 1e6, 0))
        val split = DensePlacement(3, cpu, None, "split Qwen", partner = DensePlacement.Draft(cost = price))
        Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => card(split)))) { engine =>
          assertEquals(engine.denseSaid, Some("split Qwen"))
          assertEquals(engine.assistantMode, if enabled then "qwen35-nextn" else "none")
          val sampled = SamplingParams(temperature = 0.9f, topK = 20, topP = 0.9f, seed = Some(7L))
          for sampling <- Seq(SamplingParams.Greedy, sampled) yield
            engine.complete(CompletionRequest(Prompt.Raw("lime"), sampling, 48, pastEnd = true))().ok
        }
      }
      val plain = answers(false)
      val drafted = answers(true)
      assertEquals(drafted.map(_.sampled), plain.map(_.sampled))
      assertEquals(drafted.map(_.text), plain.map(_.text))
      assert(plain.forall(_.draftedTokens == 0))
      assert(drafted.map(_.draftedTokens).sum > 0)
    }
  }

  test("rehearsing split prediction times complete rounds and returns the borrowed states") {
    model { file =>
      val cost = DenseDraftCost(_ => 100, 100, 1)
      val split = DensePlacement(3, CpuBackend(), None, "split Qwen", partner =
        DensePlacement.Draft(cost = Some(cost), checkWidths = Some(PredictionLayer.Most)))
      Using.resource(card(split)) { gpu =>
        val target = Transformer(gpu, file, maxBatch = 8)
        val layer = PredictionLayer[target.type](target, 64)
        layer.rehearse(64)
        assert(cost.checked(cost.bestWidth(PredictionLayer.Most) + 1))
        assert(cost.draftNanos > 1)
        assert(CheckStates.giveBack(target))
      }
    }
  }

  test("a prediction layer must recover any slower plain steps within the split allowance") {
    val cost = DenseDraftCost(n => if n == 1 then 101 else 110, 100, 1)
    assert(cost.pays(2, 100))
    assert(!cost.pays(2, 1024))
    cost.verified(1, 100)
    cost.unpaired(100)
    cost.verified(2, 170)
    cost.verified(3, 200)
    cost.proposed(1, 10)
    cost.proposed(2, 35)
    assert(!cost.pays(2, 1024))
    cost.proposed(2, 25)
    assert(cost.pays(2, 1024))
  }

  test("a measured loss drops the layer and loads the plain split") {
    model { file =>
      val price = DenseDraftCost(_ => 100, 100, 200)
      // Supply all times in the same units. A wall-clock step would dwarf this fake draft.
      price.singleRowTime(100)
      val attempts = new java.util.concurrent.atomic.AtomicInteger
      def open() =
        val partner = DensePlacement.Draft(cost = Option.when(attempts.incrementAndGet() == 1)(price))
        card(DensePlacement(3, CpuBackend(), None, "split", partner = partner))
      val options = EngineOptions(device = Device.Cuda, contextSize = 128, assistantAsComes = true, promptLookup = false)
      Using.resource(Engine("letters", GgufFile.open(file.path), _ => None, None, options, Some(() => open()))) { engine =>
        assertEquals(attempts.get(), 2)
        assertEquals(engine.assistantMode, "none")
        assert(engine.assistantLeftOut.exists(_.contains("prediction")))
        assertEquals(engine.complete(CompletionRequest(Prompt.Raw("hi"), SamplingParams.Greedy, 6))().ok.draftedTokens, 0)
      }
    }
  }
