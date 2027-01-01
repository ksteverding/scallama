package scallama.model

import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, ExpertGating, ExpertRouting, KvCacheType, RouterBiasSpace, Routing}
import scallama.cuda.CudaBackend
import scallama.gguf.{Dequant, GgufFile}

/** End-to-end checks on a tiny NemoChonk model with Mistral 5 Flash's log-decay floor (-20)
  * and logit-space router bias, built as a fixture from `/nemochonk/tiny.gguf`.
  */
class NemoFlashSuite extends CardSuite:
  private lazy val basePath: Path =
    val copy = Files.createTempFile(Path.of("target"), "nemochonk-flash-base", ".gguf")
    Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
    copy
  override def afterAll(): Unit = Files.deleteIfExists(basePath): Unit

  private val tokens: Array[Int] = Using.resource(scala.io.Source.fromResource("nemochonk/reference.txt")) { input =>
    input.getLines().next().split(" ").tail.map(_.toInt)
  }
  private val prompt = Input.tokens(tokens)

  /** Build a tiny NemoChonk GGUF with Flash's settings (or one setting flipped for contrast).
    * Layer 0 head 0 is arranged so token 0 writes a large value into the state, token 1 sees
    * negative pre-SiLU value (outputting zero update) with log decay below -20 (floor bites),
    * while head 1 stays well above -20. Layers 2 and 3 scale router logits and apply bias so
    * logit-space and score-space selection choose different experts.
    */
  private def withFixture[A](decayMin: Float = -20f, biasSpace: String = "logit")(run: GgufFile => A): A =
    Using.resource(GgufFile.open(basePath)) { file =>
      val dim = file[Int]("nemochonk.embedding_length")
      val emb = Dequant.all(file.tensor("token_embd.weight"))
      val norm0 = Dequant.all(file.tensor("blk.0.attn_norm.weight"))
      def rmsRow(token: Int): Array[Double] =
        val row = Array.tabulate(dim)(i => emb(token * dim + i).toDouble)
        val rms = Math.sqrt(row.iterator.map(v => v * v).sum / dim + 1e-5)
        Array.tabulate(dim)(i => row(i) * norm0(i) / rms)
      val s0 = rmsRow(tokens(0))
      val s1 = rmsRow(tokens(1))
      val diff = Array.tabulate(dim)(i => s0(i) - s1(i))
      val diffNorm = Math.sqrt(diff.iterator.map(v => v * v).sum)
      val dir = diff.map(v => (v / diffNorm).toFloat)

      val metadata = file.metadata.map((k, v) => k -> MadeUpGguf.meta(v))
        .updated("nemochonk.ssm.decay_min", Meta.Real(decayMin))
        .updated("nemochonk.router_bias_space", Meta.Str(biasSpace))
      val biasValues = Seq(0.8f, -0.5f, 0.6f, -0.3f, 0.1f, 0.4f)

      val tensors = file.tensors.valuesIterator.map { t =>
        val dims = t.shape.toIndexedSeq
        t.name match
          case "blk.0.ssm_conv1d.weight" =>
            val data = Dequant.all(t)
            // Value channels start after q (2*128) and k (3*2*128) = 1024; head 0 of each update has 64 rows.
            for step <- 0 until 3; ch <- 0 until 64 do
              val row = 1024 + step * 2 * 64 + ch
              data(row * 4 + 0) = 0f
              data(row * 4 + 1) = 0f
              data(row * 4 + 2) = 0f
              data(row * 4 + 3) = 1f
            Tensor(t.name, dims, f32 = data.toSeq)
          case "blk.0.attn_v.weight" =>
            val data = Dequant.all(t)
            for step <- 0 until 3; ch <- 0 until 64; c <- 0 until dim do
              val row = step * 2 * 64 + ch
              data(row * dim + c) = 1e7f * dir(c)
            Tensor(t.name, dims, f32 = data.toSeq)
          case "blk.0.ssm_a.weight" =>
            Tensor(t.name, dims, f32 = Seq(-2.0f, -0.5f))
          case "blk.0.ssm_dt.bias" =>
            Tensor(t.name, dims, f32 = Seq(12.0f, 0.0f))
          case "blk.0.ssm_alpha.weight" =>
            val data = Dequant.all(t)
            for c <- 0 until dim do data(c) *= 4f
            Tensor(t.name, dims, f32 = data.toSeq)
          case "blk.2.ffn_gate_inp.weight" | "blk.3.ffn_gate_inp.weight" =>
            val data = Dequant.all(t).map(_ * 4f)
            Tensor(t.name, dims, f32 = data.toSeq)
          case "blk.2.exp_probs_b.bias" | "blk.3.exp_probs_b.bias" =>
            Tensor(t.name, dims, f32 = biasValues)
          case _ =>
            ExpertFixture.stored(t).head
      }.toVector

      MadeUpGguf.withFile(metadata.toSeq, tensors)(run)
    }

  private def maxDiff(a: Array[Float], b: Array[Float]): Float =
    assertEquals(a.length, b.length)
    a.indices.iterator.map(i => Math.abs(a(i) - b(i))).max

  private def checkRows(actual: IndexedSeq[Array[Float]], expected: IndexedSeq[Array[Float]], label: String): Unit =
    assertEquals(actual.length, expected.length, label)
    for i <- actual.indices do
      val err = maxDiff(actual(i), expected(i))
      assert(err <= 1e-5f, s"$label row $i maximum absolute difference $err")

  test("Flash tiny fixture exercises both operations and agrees across one pass, several passes and single steps") {
    withFixture() { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.delta.get.decayMin, -20f)
      assertEquals(config.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 3.16f, biasSpace = RouterBiasSpace.Logit))

      // Verify layer 0 has rows both below -20 (floor bites) and above -20 (floor does not bite).
      val dim = config.dim
      val emb = Dequant.all(file.tensor("token_embd.weight"))
      val read0 = Dequant.all(file.tensor("blk.0.hc_attn_read.weight"))
      val norm0 = Dequant.all(file.tensor("blk.0.attn_norm.weight"))
      val alpha0 = Dequant.all(file.tensor("blk.0.ssm_alpha.weight"))
      val a0 = Dequant.all(file.tensor("blk.0.ssm_a.weight"))
      val dt0 = Dequant.all(file.tensor("blk.0.ssm_dt.bias"))
      val readScale = read0.iterator.map(_.toDouble).sum
      val rawLogDecays = for t <- tokens.indices; h <- 0 until 2 yield
        val x = Array.tabulate(dim)(i => emb(tokens(t) * dim + i).toDouble * readScale)
        val rms = Math.sqrt(x.iterator.map(v => v * v).sum / dim + 1e-5)
        val normed = Array.tabulate(dim)(i => x(i) / rms * norm0(i))
        val lift = normed.indices.iterator.map(i => alpha0(h * dim + i).toDouble * normed(i)).sum + dt0(h)
        val sp = if lift > 20.0 then lift else Math.log1p(Math.exp(lift))
        a0(h).toDouble * sp
      assert(rawLogDecays.exists(_ < -20.0), clues(rawLogDecays))
      assert(rawLogDecays.exists(_ > -20.0), clues(rawLogDecays))

      // Verify logit-space and score-space router bias choose different experts on layer 2 inputs.
      val residuals = Array.ofDim[Array[Float]](tokens.length, 3)
      Using.resource(CpuBackend()) { cpu =>
        LayerCapture.run(cpu, file, tokens, residualsOnly = true) { rec =>
          if rec.at.layer == 1 && rec.at.block == "recurrent" && rec.at.state == "residual" then
            residuals(rec.at.position)(rec.at.stream) = rec.values.clone()
        }
      }
      val moeRead2 = Dequant.all(file.tensor("blk.2.hc_moe_read.weight"))
      val preNorm2 = Dequant.all(file.tensor("blk.2.ffn_pre_exp_norm.weight"))
      val router2 = Dequant.all(file.tensor("blk.2.ffn_gate_inp.weight"))
      val bias2 = IArray.from(Dequant.all(file.tensor("blk.2.exp_probs_b.bias")))
      val routerScores = Array.tabulate(tokens.length * 6) { idx =>
        val t = idx / 6
        val e = idx % 6
        val z = Array.tabulate(dim)(i => (0 until 3).iterator.map(s => moeRead2(s).toDouble * residuals(t)(s)(i)).sum)
        val rms = Math.sqrt(z.iterator.map(v => v * v).sum / dim + 1e-5)
        (0 until dim).iterator.map(i => router2(e * dim + i).toDouble * (z(i) / rms * preNorm2(i))).sum.toFloat
      }
      val logitPicks = Routing.select(routerScores, tokens.length, 6, 2, config.expertRouting, Some(bias2))
      val scorePicks = Routing.select(routerScores, tokens.length, 6, 2, config.expertRouting.copy(biasSpace = RouterBiasSpace.Score), Some(bias2))
      assert(!logitPicks.experts.sameElements(scorePicks.experts), "logit and score ranking must pick different experts")

      val onePass = Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = tokens.length)
        val rows = model.newSession(64).evalEach(tokens).map(_.clone())
        assert(rows.forall(_.forall(_.isFinite)))
        // Split at every boundary (two passes).
        for split <- 1 until tokens.length do
          val s = model.newSession(64)
          val prefix = s.eval(prompt.take(split))
          assert(maxDiff(prefix, rows(split - 1)) <= 1e-5f, s"split $split prefix")
          checkRows(s.evalEach(tokens.drop(split)), rows.drop(split), s"split $split tail")
        // Token by token.
        val single = model.newSession(64)
        for i <- prompt.indices do
          val got = single.eval(Array(prompt(i)))
          assert(maxDiff(got, rows(i)) <= 1e-5f, s"token $i")
        rows
      }
      // Several passes via small maxBatch.
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 4)
        checkRows(model.newSession(64).evalEach(tokens), onePass, "maxBatch = 4")
      }

      // Flipping either Flash setting changes the logits measurably.
      val unclipped = withFixture(decayMin = 0f, biasSpace = "logit") { alt =>
        Using.resource(CpuBackend())(cpu => Transformer(cpu, alt, maxBatch = tokens.length).newSession(64).evalEach(tokens).map(_.clone()))
      }
      val scoreBiased = withFixture(decayMin = -20f, biasSpace = "score") { alt =>
        Using.resource(CpuBackend())(cpu => Transformer(cpu, alt, maxBatch = tokens.length).newSession(64).evalEach(tokens).map(_.clone()))
      }
      val decayDelta = onePass.indices.iterator.map(i => maxDiff(onePass(i), unclipped(i))).max
      val routeDelta = onePass.indices.iterator.map(i => maxDiff(onePass(i), scoreBiased(i))).max
      assert(decayDelta > 1e-2f, s"decay floor did not change logits enough: $decayDelta")
      assert(routeDelta > 1e-1f, s"logit bias did not change logits enough: $routeDelta")
    }
  }

  test("exact CUDA agrees with the processor on the tiny Flash fixture across batch sizes") {
    assume(Fixtures.hasCuda, "needs CUDA")
    withFixture() { file =>
      val expected = Using.resource(CpuBackend()) { cpu =>
        Transformer(cpu, file, maxBatch = tokens.length).newSession(64).evalEach(tokens).map(_.clone())
      }
      val request = DenseRequest(file, ModelConfig.fromGguf(file), 4, positions = 64, slots = 1)
      Using.resource(CudaBackend(exact = true, dense = Some(request), kvCacheType = KvCacheType.Native)) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 4)
        Using.resource(model.newSession(64)) { s =>
          checkRows(s.evalEach(tokens), expected, "CUDA multi-batch")
        }
        Using.resource(model.newSession(64)) { s =>
          for i <- prompt.indices do
            assert(maxDiff(s.eval(Array(prompt(i))), expected(i)) <= 1e-5f, s"CUDA step $i")
        }
      }
    }
  }
