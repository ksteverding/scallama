package scallama.model

import scallama.{Fixtures, Inkling2Fixtures}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, RopePairing}
import scallama.cuda.CudaError
import scallama.gguf.{GgmlType, GgufFile, MetaValue, TensorInfo}
import scallama.model.inkling2.{Inkling2Config, Inkling2Loop, Inkling2Ops, Inkling2Weights, LoopState}
import java.lang.foreign.Arena
import java.nio.channels.FileChannel
import java.nio.file.{Files, Path, StandardOpenOption}
import scala.collection.immutable.VectorMap
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class DSparkReaderSuite extends munit.FunSuite:
  private val fixture = TinyDSpark()

  private def read(target: GgufFile, draft: GgufFile): DSparkConfig =
    DSparkConfig.from(draft, target, ModelConfig.fromGguf(target))

  test("an Inkling 2 DSpark pair validates metadata, visits, vocabulary and tensor inventory") {
    fixture.withFiles { (target, draft) =>
      val c = read(target, draft)
      assertEquals(Architecture.Dflash.ropePairing, RopePairing.SplitHalf)
      assertEquals(c.taps, Vector(1, 7, 13, 16))
      assertEquals((c.dim, c.hidden, c.layers, c.context, c.window, c.preceding), (64, 96, 3, 64, 13, 12))
      assertEquals(c.windowed, Vector(true, false, true))
      assertEquals((c.blockSize, c.rank, c.vocab, c.softCap), (8, 16, 300, 4.0f))
      assertEquals((c.qDim, c.kvDim, c.jointIn, c.jointOut), (64, 32, 160, 48))
      assertEquals((c.eps, c.theta), (1e-6f, 1000000f))
      val bytes = DSparkWeights.validate(draft, c)
      assertEquals(bytes.stored, draft.tensors.valuesIterator.map(_.data.byteSize()).sum)
      val hostOnly = 4L * c.rank * c.vocab + 4L * (c.blockSize - 1) * c.dim + 4L * (c.layers + 1) * c.taps.size
      assertEquals(bytes.uploaded, bytes.stored - hostOnly)
      Using.resource(CpuBackend()) { cpu =>
        val w = DSparkWeights.load(cpu, draft, c)
        assertEquals(w.layers.size, c.layers)
        assertEquals(w.markov.w1, draft.tensor("markov_w1.weight"))
        assertEquals(w.maskEmbd, draft.tensor("mask_embd.weight"))
      }
    }
  }

  test("the processor loads BF16 matrices with F32 norms, biases and mixing coefficients") {
    TinyDSpark(published = true).withFiles { (target, draft) =>
      val c = read(target, draft)
      val bytes = DSparkWeights.validate(draft, c)
      val hostOnly = 2L * c.rank * c.vocab + 2L * (c.blockSize - 1) * c.dim + 4L * (c.layers + 1) * c.taps.size
      assertEquals(bytes.uploaded, bytes.stored - hostOnly)
      Using.resource(CpuBackend()) { cpu =>
        val w = DSparkWeights.load(cpu, draft, c)
        assertEquals(w.markov.w1.tpe, GgmlType.BF16)
        assertEquals(w.maskEmbd.tpe, GgmlType.BF16)
        assertEquals(w.layers.size, 3)
      }
    }
  }

  test("a standalone DSpark file remains refused by ModelConfig") {
    fixture.draft.withFile { draft =>
      val e = intercept[IllegalArgumentException](ModelConfig.fromGguf(draft))
      assert(e.getMessage.contains("dflash"), e.getMessage)
    }
  }

  test("another target family, vocabulary or missing target table is refused with a clear reason") {
    fixture.withFiles { (target, draft) =>
      val c = ModelConfig.fromGguf(target)
      val wrongArch = intercept[IllegalArgumentException](DSparkConfig.from(draft, target, c.copy(architecture = Architecture.MuseGlimmer)))
      assert(wrongArch.getMessage.contains("Inkling 2"), wrongArch.getMessage)
      val tokens = draft[IArray[String]]("tokenizer.ggml.tokens")
      val reordered = draft.presented(draft.metadata.updated("tokenizer.ggml.tokens", MetaValue.Strs(tokens.reverse)), draft.tensors)
      val badVocab = intercept[IllegalArgumentException](read(target, reordered))
      assert(badVocab.getMessage.contains("token IDs"), badVocab.getMessage)
      val missingOutput = target.presented(target.metadata, target.tensors - "output.weight")
      val noOut = intercept[IllegalArgumentException](DSparkConfig.from(draft, missingOutput, c))
      assert(noOut.getMessage.contains("output.weight"), noOut.getMessage)
    }
  }

  test("invalid DSpark metadata settings fail naming the offending key") {
    val invalid = Seq(
      "target_layers" -> Meta.Ints(Seq(1, 7, 7, 16)),
      "target_layers" -> Meta.Ints(Seq(1, 7, 13, 15)),
      "target_layers" -> Meta.Ints(Seq(16)),
      "context_length" -> Meta.Num(32),
      "embedding_length" -> Meta.Num(32),
      "block_size" -> Meta.Num(1),
      "block_size" -> Meta.Num(9),
      "attention.sliding_window" -> Meta.Num(7),
      "attention.sliding_window_pattern" -> Meta.Bools(Seq(true, false)),
      "attention.causal" -> Meta.Bool(true),
      "attention.head_count_kv" -> Meta.Num(3),
      "attention.value_length" -> Meta.Num(8),
      "attention.layer_norm_rms_epsilon" -> Meta.Real(Float.NaN),
      "rope.freq_base" -> Meta.Real(0f),
      "sample_from_anchor" -> Meta.Bool(true),
      "has_markov_context" -> Meta.Bool(false),
      "has_confidence_head" -> Meta.Bool(true),
      "final_logit_softcapping" -> Meta.Real(30f),
      "rope.dimension_count" -> Meta.Num(8),
      "vocab_size" -> Meta.Num(100),
      "conv_kernel_size" -> Meta.Num(2),
    ).map((k, v) => s"dflash.$k" -> v)
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { target =>
      for (key, value) <- invalid do
        fixture.draft.copy(metadata = fixture.draft.metadata.updated(key, value)).withFile { draft =>
          val e = intercept[IllegalArgumentException](read(target, draft))
          assert(e.getMessage.contains(key), clues(key, value, e.getMessage))
        }
    }
  }

  test("missing, mistyped or extra tensors are refused before any weight is placed") {
    class Counting extends CpuBackend:
      val placed = ArrayBuffer.empty[String]
      override def weight(t: TensorInfo): Weight =
        placed += t.name
        super.weight(t)
    fixture.withFiles { (target, draft) =>
      val c = read(target, draft)
      val tensors = fixture.draft.tensors
      def change(name: String)(f: Tensor => Tensor) = name -> tensors.map(t => if t.name == name then f(t) else t)
      for (name, changed) <- Seq(
        change("blk.0.ctx_mix.weight")(t => t.copy(dims = Seq(3), f32 = Seq(0.3f, 0.3f, 0.4f))),
        change("mask_embd.weight")(t => t.copy(dims = Seq(4, c.dim), f32 = Seq.fill(4 * c.dim)(0f))),
        change("joint_proj.weight")(t => t.copy(dims = t.dims.reverse)),
        change("blk.2.ffn_down.weight")(t => t.copy(tpe = GgmlType.F16, f32 = Nil)),
        "markov_w2.bias" -> tensors.filterNot(_.name == "markov_w2.bias"),
        "fc.weight" -> (tensors :+ Tensor("fc.weight", Seq(c.dim, c.dim))),
      ) do
        fixture.draft.copy(tensors = changed).withFile { bad =>
          Using.resource(new Counting) { cpu =>
            val e = intercept[IllegalArgumentException](DSparkWeights.load(cpu, bad, c))
            assert(e.getMessage.contains(name), clues(name, e.getMessage))
            assert(cpu.placed.isEmpty)
          }
        }
    }
  }

  test("a pass goes on without a reader that finds no memory in it, whatever the reader is, and ends with one that cannot go") {
    Using.resources(GgufFile.open(Inkling2Fixtures.tiny), CpuBackend()) { (file, cpu) =>
      val model  = Transformer(cpu, file, maxBatch = 16)
      val prompt = Input.tokens(Inkling2Fixtures.prompt("p1"))
      def scores = Using.resource(model.newSession(64))(_.eval(prompt).clone)
      val alone  = scores
      for goes <- Seq(true, false); early <- Seq(true, false) do
        var asked = 0
        def short(layer: Int): Unit = if layer == 1 && asked == 0 then throw CudaError("the reader's rows", outOfMemory = true)
        model.layerPass.showLayers(Some(new LayerReader:
          override def before(layer: Int, rows: Int): Unit = if early then short(layer)
          def after(layer: Int, rows: Int): Unit = if !early then short(layer)
          def giveBack(): Boolean = { asked += 1; goes }
        ))
        if goes then assertEquals(scores.toSeq, alone.toSeq)
        else assert(intercept[CudaError](scores).outOfMemory)
        assertEquals(asked, 1)
        model.layerPass.showLayers(None)
    }
  }

  test("LayerReader taps entering visits and post-output-norm state, and skips multi-sequence passes when alone") {
    Using.resources(GgufFile.open(Inkling2Fixtures.tiny), CpuBackend()) { (file, cpu) =>
      val model  = Transformer(cpu, file, maxBatch = 16)
      val shape  = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val w      = Inkling2Weights.load(file, shape).fold(msg => fail(msg), identity)
      val prompt = Inkling2Fixtures.prompt("p1")
      val tapped = scala.collection.mutable.Map.empty[Int, Array[Float]]
      var calls  = 0
      val reader = new LayerReader:
        override def singleSequenceOnly: Boolean = true
        override def before(layer: Int, rows: Int): Unit =
          calls += 1
          if layer == 1 || layer == 2 || layer == 7 || layer == 13 then
            tapped(layer) = model.backend.readArray(model.layerPass.x, 0, rows * shape.nEmbd)
        override def after(layer: Int, rows: Int): Unit =
          if layer == shape.slotCount - 1 then
            val outNorm = model.stack.weights.outNorm.get
            val normBuf = model.backend.alloc(rows * shape.nEmbd)
            model.backend.rmsNorm(model.layerPass.x, outNorm, rows, shape.nEmbd, shape.rmsEps, normBuf)
            tapped(shape.slotCount) = model.backend.readArray(normBuf, 0, rows * shape.nEmbd)
        override def giveBack(): Boolean = false
      model.layerPass.showLayers(Some(reader))
      Using.resource(model.newSession(64))(s => s.eval(Input.tokens(prompt)): Unit)
      assert(calls == shape.slotCount, s"expected ${shape.slotCount} before calls, got $calls")

      // Independently check entering visits against Inkling2Loop:
      // visit 1 enters layer 1 (output of layer 0); visit 7 enters phys 3 of pass 1 (output of visit 6 = cache slot 9);
      // visit 13 enters phys 5 of pass 2 (output of visit 12 = cache slot 14).
      val ref = Inkling2Loop.forward(w, prompt.toIndexedSeq, prompt.indices.toIndexedSeq, LoopState.empty(shape))
      def flat(rows: IndexedSeq[Array[Float]]): Array[Float] = rows.flatten.toArray
      assert(Fixtures.relativeError(tapped(1), flat(ref.layerOut(0))) < 1e-4)
      // Visit 6 is pass 1, ip=2 -> slot 8 (coreStart=2, nLayer=8, slotOfPass(1)(2)=8). Visit 7 enters after visit 6.
      assert(Fixtures.relativeError(tapped(7), flat(ref.layerOut(8))) < 1e-4)
      // Visit 12 is pass 2, ip=4 -> slot 8 + 4 + 2 = 14. Visit 13 enters after visit 12.
      assert(Fixtures.relativeError(tapped(13), flat(ref.layerOut(14))) < 1e-4)
      // Final output norm state (visit 16): check by projecting through target output weight and softcap.
      val normed = tapped(shape.slotCount).grouped(shape.nEmbd).toIndexedSeq
      for t <- prompt.indices do
        val raw = Inkling2Ops.matvec(w.output, shape.nEmbd, shape.vocabUnpadded, normed(t)).map(Inkling2Ops.softcap(_, shape.finalSoftcap))
        assert(Fixtures.relativeError(raw, ref.logits(t)) < 1e-4, s"token $t output-norm tap mismatch")

      // Multi-sequence pass: alone reader must not be called at all.
      calls = 0
      Using.resources(model.newSession(64), model.newSession(64)) { (a, b) =>
        model.evalTogether(Seq(a -> Input.tokens(Array(10, 20)), b -> Input.tokens(Array(30, 40)))): Unit
      }
      assertEquals(calls, 0)
    }
  }

  test("the published Inkling 2 Mini draft GGUF validates all 58 tensors when present locally") {
    val path = Path.of("target/fetched/dspark-Inkling-2-Mini-BF16-mainline.gguf")
    assume(Files.isRegularFile(path), "published Inkling 2 Mini draft file not fetched")
    Using.resource(GgufFile.open(path)) { draft =>
      val tokens = draft[IArray[String]]("tokenizer.ggml.tokens")
      val fakeTargetMeta = Map[String, Meta](
        "general.architecture" -> Meta.Str(Architecture.Inkling2Loop.id),
        "inkling2_loop.context_length" -> Meta.Num(1048576),
        "inkling2_loop.embedding_length" -> Meta.Num(2304),
        "inkling2_loop.block_count" -> Meta.Num(24),
        "inkling2_loop.attention.head_count" -> Meta.Num(24),
        "inkling2_loop.attention.head_count_kv" -> Meta.Num(8),
        "inkling2_loop.attention.key_length" -> Meta.Num(128),
        "inkling2_loop.attention.sliding_window" -> Meta.Num(1024),
        "inkling2_loop.attention.sliding_window_pattern" -> Meta.Bools(Seq.tabulate(24)(i => i % 6 != 5)),
        "inkling2_loop.shortconv.l_cache" -> Meta.Num(4),
        "inkling2_loop.attention.relative_length" -> Meta.Num(16),
        "inkling2_loop.attention.relative_extent" -> Meta.Num(1024),
        "inkling2_loop.attention.qk_clip" -> Meta.Real(22.627417f),
        "inkling2_loop.attention.relative_clip" -> Meta.Real(8f),
        "inkling2_loop.attention.log_scale_floor" -> Meta.Num(8192),
        "inkling2_loop.attention.log_scale_alpha" -> Meta.Real(0.1f),
        "inkling2_loop.attention.layer_norm_rms_epsilon" -> Meta.Real(1e-6f),
        "inkling2_loop.activation.situ_beta" -> Meta.Real(4f),
        "inkling2_loop.activation.situ_linear_beta" -> Meta.Real(25f),
        "inkling2_loop.expert_count" -> Meta.Num(128),
        "inkling2_loop.expert_used_count" -> Meta.Num(8),
        "inkling2_loop.expert_feed_forward_length" -> Meta.Num(1152),
        "inkling2_loop.expert_weights_scale" -> Meta.Real(8f),
        "inkling2_loop.final_logit_softcapping" -> Meta.Real(30f),
        "inkling2_loop.attn_res.block_size" -> Meta.Num(6),
        "inkling2_loop.vocab_size" -> Meta.Num(201024),
        "inkling2_loop.vocab_size_unpadded" -> Meta.Num(200058),
        "inkling2_loop.loop.start" -> Meta.Num(6),
        "inkling2_loop.loop.end" -> Meta.Num(18),
        "inkling2_loop.loop.count" -> Meta.Num(3),
        "inkling2_loop.loop.gate_rank" -> Meta.Num(64),
        "tokenizer.ggml.model" -> Meta.Str("gpt2"),
        "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
        "tokenizer.ggml.tokens" -> Meta.Strings(tokens.toSeq),
        "tokenizer.ggml.eos_token_id" -> Meta.Num(200006),
        "tokenizer.ggml.eot_token_id" -> Meta.Num(200006),
        "tokenizer.ggml.padding_token_id" -> Meta.Num(199999),
      )
      // Reuse the mapped draft file as a read-only backing slice so the descriptor test allocates no heap.
      Using.resources(FileChannel.open(path, StandardOpenOption.READ), Arena.ofConfined()) { (ch, arena) =>
        val stubData = ch.map(FileChannel.MapMode.READ_ONLY, 0L, 201024L * 72L * 34L, arena)
        val zeroBuf  = arena.allocate(2304L * 4L, 64)
        val stubTarget = draft.presented(
          VectorMap.from(fakeTargetMeta.map((k, v) => k -> (v match
            case Meta.Str(s) => MetaValue.Str(s)
            case Meta.Num(n) => MetaValue.Num(n)
            case Meta.Real(f) => MetaValue.Real(f)
            case Meta.Bool(b) => MetaValue.Bool(b)
            case Meta.Bools(bs) => MetaValue.Nums(IArray.from(bs.map(if _ then 1 else 0)))
            case Meta.Strings(ss) => MetaValue.Strs(IArray.from(ss))
            case other => throw IllegalArgumentException(other.toString)
          ))),
          VectorMap(
            "token_embd.weight" -> TensorInfo("token_embd.weight", IArray(201024, 2304), GgmlType.Q8_0, stubData),
            "output.weight" -> TensorInfo("output.weight", IArray(201024, 2304), GgmlType.Q8_0, stubData),
            "output_norm.weight" -> TensorInfo("output_norm.weight", IArray(2304), GgmlType.F32, zeroBuf),
          ) ++ (0 until 24).map(i => s"blk.$i.ffn_norm.weight" -> TensorInfo(s"blk.$i.ffn_norm.weight", IArray(2304), GgmlType.F32, zeroBuf)),
        )
        val targetCfg = ModelConfig.fromGguf(stubTarget)
        val c = DSparkConfig.from(draft, stubTarget, targetCfg)
        assertEquals(c.taps, Vector(5, 23, 41, 48))
        assertEquals((c.layers, c.blockSize, c.window, c.preceding, c.rank, c.softCap), (3, 8, 1025, 1024, 256, 30f))
        assertEquals(c.windowed, Vector(true, false, true))
        val bytes = DSparkWeights.validate(draft, c)
        assertEquals(bytes.stored, 737438248L)
        assertEquals(bytes.uploaded, 737438248L - 200058L * 256 * 2 - 7L * 2304 * 2 - 4L * 4 * 4)
      }
    }
  }
