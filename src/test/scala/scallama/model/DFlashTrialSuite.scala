package scallama.model

import scallama.{argMax, CardSuite, Fixtures}
import scallama.backend.CpuBackend
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scala.concurrent.duration.DurationInt
import scala.util.Using

class DFlashTrialSuite extends CardSuite:
  // Inkling's activation has kernels of its own, and the first run on a machine compiles them.
  override val cardLimit = 2.minutes

  private val targets: Seq[(String, (GgufFile => Unit) => Unit)] = Seq(
    "full attention" -> (run => SlidingWindowFixture.modelFile(37, everywhere = true, family = "qwen3")(run)),
    "Qwen3.5 recurrent layers" -> (run => RecurrentModelFile.file(delta = true)(run)),
    "Qwen4 experts" -> (run => Qwen4File(run)),
    "Muse Glimmer windows" -> (run => MuseGlimmerFixture.ModelFixture().withModel(run)),
    "Inkling 2 Mini loops" -> (run => Using.resource(GgufFile.open(scallama.Inkling2Fixtures.tiny))(run)))

  private val prompts = Vector.tabulate(4)(i => SlidingWindowFixture.tokens(3 + 3 * i, 1 + 2 * i))

  private def greedy(model: Transformer, prompt: Array[Int], tokens: Int): Vector[Int] =
    Using.resource(model.newSession(prompt.length + tokens)) { session =>
      val first = argMax(session.eval(Input.tokens(prompt)))
      Iterator.iterate(first)(token => argMax(session.eval(Array(Input.token(token))))).take(tokens).toVector
    }

  private def check(model: Transformer, requests: Int, proposals: Int): Unit =
    // Two complete drafts and a last step with room for just the target's own token.
    val tokens = 2 * (proposals + 1) + 2
    val inputs = prompts.take(requests).map(_.map(_ % model.config.vocabSize))
    val plain = DFlashReplay.plain(model, inputs, tokens)
    assertEquals(plain.answer, inputs.map(greedy(model, _, tokens)), clues(requests, proposals))
    assertEquals(plain.passes, tokens - 1)
    val all = DFlashReplay.synthetic(model, inputs, plain.answer, proposals, proposals.toDouble)
    assertEquals(all.answer, plain.answer, clues(requests, proposals))
    assertEquals(all.accepted, 2 * proposals * requests)
    assertEquals(all.drafted, all.accepted)
    assertEquals(all.rounds, 2)
    if model.config.memory.isEmpty then
      // Four requests with eight proposals need 36 output rows, so each round takes two passes.
      val passes = Math.ceilDiv(requests * (proposals + 1), Transformer.MaxLogitRows)
      assertEquals(all.passes, 2 * passes + 1)

    // Spoil one proposal in the first round. Each request then resumes at its own
    // position. The fourth keeps the whole draft.
    val kept = Vector(0, proposals / 2, proposals - 1, proposals).take(requests)
    val wrong = plain.answer.zip(kept).map { (answer, n) =>
      if n == proposals then answer
      else answer.updated(n + 1, (answer(n + 1) + 1) % model.config.vocabSize)
    }
    val corrected = DFlashReplay.synthetic(model, inputs, wrong, proposals, proposals.toDouble)
    assertEquals(corrected.answer, plain.answer, clues(requests, proposals))
    assertEquals(corrected.accepted, all.accepted)
    assertEquals(corrected.drafted - corrected.accepted, kept.map(proposals - _).sum)
    assertEquals(corrected.rounds, 3)
    if model.config.memory.nonEmpty && model.backend.cudaOrdinal.isEmpty then
      if proposals < CheckStates.Rows then
        // Each rejection inside a pass needs another pass to restore the accepted prefix.
        assertEquals(corrected.passes - all.passes, kept.count(_ < proposals))
      else
        // Two full drafts each need a bonus pass. A miss on the eighth guess
        // needs neither that pass nor a rewind. Earlier misses require replay.
        assertEquals(all.passes, requests * 5)
        assertEquals(corrected.passes, Vector(6, 5, 4, 5).take(requests).sum)

  for (name, open) <- targets do
    test(s"$name gives the same greedy tokens after accepting and rejecting drafts on the processor") {
      open { file =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 64)
          for requests <- Seq(1, 2, 4); proposals <- Seq(2, 4, 8) do check(model, requests, proposals)
        }
      }
    }

    test(s"$name resumes four requests after different rejections on CUDA") {
      assume(Fixtures.hasCuda, "no CUDA device")
      open { file =>
        Using.resource(CudaBackend(exact = true, situ = ModelConfig.fromGguf(file).looping.map(_.activation))) { gpu =>
          check(Transformer(gpu, file, maxBatch = 64), requests = 4, proposals = 8)
        }
      }
    }

  test("the acceptance mean counts proposals and leaves one target token per round") {
    SlidingWindowFixture.modelFile(37, everywhere = true, family = "qwen3") { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        val answer = prompts.map(greedy(model, _, 52))
        val some = DFlashReplay.synthetic(model, prompts, answer, proposals = 8, mean = 4.1)
        assertEquals(some.answer, answer)
        assertEquals(some.rounds, 10)
        assertEquals(some.accepted, 41 * prompts.length)
        assert(some.drafted > some.accepted)

        val short = answer.map(_.take(5))
        val none = DFlashReplay.synthetic(model, prompts, short, proposals = 8, mean = 0.0)
        assertEquals(none.answer, short)
        assertEquals(none.accepted, 0)
        assertEquals(none.drafted, (3 + 2 + 1) * prompts.length)
        assertEquals(none.rounds, 3)
      }
    }
  }

  test("eight proposals fit a recurrent verifier with room for eight input rows") {
    RecurrentModelFile.file(delta = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = CheckStates.Rows, longPasses = Some(false))
        val inputs = prompts.take(1)
        val plain = DFlashReplay.plain(model, inputs, 10)
        for hits <- 0 to 8 do
          val result = DFlashReplay.synthetic(model, inputs, plain.answer, 8, hits.toDouble)
          assertEquals(result.answer, plain.answer)
          if hits == 8 then
            assertEquals(result.accepted, 8)
            assertEquals(result.passes, 2)
            assertEquals(result.rounds, 1)
      }
    }
  }

  test("prediction reads the known prompt prefix separately from the first decode step") {
    val sizes = scala.collection.mutable.ArrayBuffer.empty[Int]
    class Traced extends CpuBackend:
      override private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int,
          size: scallama.backend.StreamSize, eps: Float, out: Buf): Unit =
        sizes += n
        super.pairStreams(x, streams, embedding, hidden, first, n, size, eps, out)
    scallama.PredictionFixture.file(4) { file =>
      Using.resource(Traced()) { cpu =>
        val trial = DFlashReplay(Transformer(cpu, file, maxBatch = 64))
        Using.resource(trial.Prediction(64)) { head =>
          val prompt = prompts.last
          head(prompt, 16)
          assertEquals(sizes.take(2).toList, List(prompt.length - 1, 1))
        }
      }
    }
  }

  test("the measuring program validates every result and can resume without a timed plain step") {
    import scallama.DFlashTrial
    val tags = Seq("1:prediction:2:0", "2:synthetic:4:1.2", "4:synthetic:8:2.3", "1:plain:0:0", "2:synthetic:4:1.2")
    scallama.PredictionFixture.file(4) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val seen = Vector.newBuilder[String]
        DFlashTrial.measure(Transformer(cpu, file, maxBatch = 64), prompts, 16, tags) { (tag, values) =>
          seen += tag
          val counts = values.split("\t").map(_.toLong)
          assertEquals(counts.length, 7)
          assertEquals(counts.head, 15L * tag.take(1).toInt)
          assert(counts(1) > 0)
          assertEquals(counts(2) > 0, !tag.contains("plain"))
          assert(counts(4) >= counts(2) && counts(5) >= counts(3) && counts(6) > 0)
        }
        assertEquals(seen.result(), tags.toVector)
      }
    }
    val ids = Vector(Vector(3, 5, 2))
    assertEquals(DFlashTrial.mismatch(ids, ids), None)
    assertEquals(DFlashTrial.mismatch(ids, Vector(Vector(3, 4, 2))), Some("request 1 token 2 expected 5 got 4"))
  }

  test("the fast CUDA trial checks a prediction, a miss with replay, and a full eight-token draft") {
    assume(Fixtures.hasCuda, "no CUDA device")
    scallama.PredictionFixture.file(4) { file =>
      Using.resource(CudaBackend()) { gpu =>
        val tags = Seq("1:prediction:2:0", "4:synthetic:8:3", "1:synthetic:8:8")
        val seen = Vector.newBuilder[String]
        scallama.DFlashTrial.measure(Transformer(gpu, file, maxBatch = 64), prompts, 28, tags) { (tag, values) =>
          seen += tag
          assert(values.head.isDigit, clues(tag, values))
          if tag == tags.last then assertEquals(values.split("\t").drop(2).toList, List("3", "24", "3", "24", "6"))
        }
        assertEquals(seen.result(), tags.toVector)
      }
    }
  }
