package scallama.model

import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scala.util.Using

class DFlashReaderSuite extends munit.FunSuite:
  private val fixture = TinyDFlash()

  private def read(target: GgufFile, draft: GgufFile): DFlashConfig =
    DFlashConfig.from(draft, target, ModelConfig.fromGguf(target))

  test("a DFlash2 pair uses layer outputs in file order and borrows the vocabulary tables") {
    fixture.withFiles { (target, draft) =>
      val c = read(target, draft)
      assertEquals(Architecture.Dflash.ropePairing, scallama.backend.RopePairing.SplitHalf)
      assertEquals(c.taps, Vector(0, 2))
      assertEquals((c.dim, c.hidden, c.layers, c.context, c.window), (32, 48, 2, 128, 20))
      assertEquals((c.blockSize, c.groupSize, c.rank, c.topK, c.vocab, c.mask), (16, 16, 8, 16, 64, 63))
      assertEquals((c.qDim, c.kvDim, c.convDim, c.featureDim), (16, 8, 8, 64))
      assertEquals((c.eps, c.theta), (1e-5f, 500000f))
      val bytes = DFlashWeights.validate(draft, c)
      assertEquals(bytes.stored, draft.tensors.valuesIterator.map(_.data.byteSize()).sum)
      assertEquals(bytes.uploaded, bytes.stored - 2L * c.rank * c.vocab * 4)
      Using.resource(CpuBackend()) { cpu =>
        val w = DFlashWeights.load(cpu, draft, c)
        assertEquals(w.layers.size, c.layers)
        assertEquals(w.selector.predecessor, draft.tensor("selector_predecessor.weight"))
        assertEquals(w.selector.successor, draft.tensor("selector_successor.weight"))
      }
    }
  }

  test("the processor loads Q4_K projections with BF16 convolutions and selector tables") {
    TinyDFlash(dim = 256, headDim = 128, ffn = 256, layers = 1, published = true).withFiles { (target, draft) =>
      val c = read(target, draft)
      val bytes = DFlashWeights.validate(draft, c)
      assertEquals(bytes.stored - bytes.uploaded, 4L * c.rank * c.vocab)
      Using.resource(CpuBackend()) { cpu =>
        val w = DFlashWeights.load(cpu, draft, c)
        assertEquals(w.selector.successor.tpe, GgmlType.BF16)
        assertEquals(w.layers.size, 1)
      }
    }
  }

  test("a different target family, vocabulary or output table cannot supply DFlash2 rows") {
    fixture.withFiles { (target, draft) =>
      val c = ModelConfig.fromGguf(target)
      val wrong = intercept[IllegalArgumentException] {
        DFlashConfig.from(draft, target, c.copy(architecture = Architecture.Qwen3))
      }
      assert(wrong.getMessage.contains("Muse Glimmer"), wrong.getMessage)
      val tokens = draft[IArray[String]]("tokenizer.ggml.tokens")
      val reordered = draft.presented(draft.metadata.updated("tokenizer.ggml.tokens", scallama.gguf.MetaValue.Strs(tokens.reverse)), draft.tensors)
      val ids = intercept[IllegalArgumentException](read(target, reordered))
      assert(ids.getMessage.contains("token IDs"), ids.getMessage)
      val name = "output.weight"
      val transposed = target.tensor(name).copy(shape = IArray(c.dim, c.vocabSize))
      val malformed = target.presented(target.metadata, target.tensors.updated(name, transposed))
      val table = intercept[IllegalArgumentException](DFlashConfig.from(draft, malformed, c))
      assert(table.getMessage.contains(name), table.getMessage)
    }
  }

  test("an unsupported head, masks, attention or geometry fail at the metadata key") {
    val invalid = Seq(
      "target_layers" -> Meta.Ints(Seq(1, 1)),
      "target_layers" -> Meta.Ints(Seq(0, 2)),
      "target_layers" -> Meta.Ints(Seq(1, 5)),
      "context_length" -> Meta.Num(64),
      "embedding_length" -> Meta.Num(16),
      "block_size" -> Meta.Num(1),
      "block_size" -> Meta.Num(21),
      "attention.sliding_window_pattern" -> Meta.Bools(Seq(true, false)),
      "attention.causal" -> Meta.Bool(true),
      "attention.head_count_kv" -> Meta.Num(3),
      "attention.value_length" -> Meta.Num(4),
      "attention.layer_norm_rms_epsilon" -> Meta.Real(Float.NaN),
      "rope.freq_base" -> Meta.Real(0f),
      "conv_kernel_size" -> Meta.Num(3),
      "conv_group_size" -> Meta.Num(12),
      "attention.head_count" -> Meta.Num(Int.MaxValue),
      "selector_rank" -> Meta.Num(0),
      "selector_rank" -> Meta.Num(Int.MaxValue),
      "selector_top_k" -> Meta.Num(65),
      "has_markov_context" -> Meta.Bool(true),
      "sample_from_anchor" -> Meta.Bool(true),
      "has_confidence_head" -> Meta.Bool(true),
      "rope.dimension_count" -> Meta.Num(fixture.headDim / 2),
      "vocab_size" -> Meta.Num(fixture.vocab / 2),
    ).map((k, v) => s"dflash.$k" -> v) :+ ("tokenizer.ggml.mask_token_id" -> Meta.Num(64))
    fixture.target.withFile { target =>
      for (key, value) <- invalid do
        fixture.draft.copy(metadata = fixture.draft.metadata.updated(key, value)).withFile { draft =>
          val e = intercept[IllegalArgumentException](read(target, draft))
          assert(e.getMessage.contains(key), clues(key, value, e.getMessage))
        }
    }
  }

  test("the last tensor is checked before the first weight is placed") {
    class Counting extends CpuBackend:
      val placed = scala.collection.mutable.ArrayBuffer.empty[String]
      override def weight(t: TensorInfo): Weight =
        placed += t.name
        super.weight(t)
    fixture.withFiles { (target, draft) =>
      val c = read(target, draft)
      val tensors = fixture.draft.tensors
      def change(name: String)(f: Tensor => Tensor) = name -> tensors.map(t => if t.name == name then f(t) else t)
      for (name, changed) <- Seq(
        change("fc.weight")(t => t.copy(dims = t.dims.reverse)),
        change("blk.1.ffn_conv_base")(t => t.copy(dims = Seq(4, c.dim))),
        change("blk.1.ffn_down.weight")(t => t.copy(tpe = GgmlType.F16, f32 = Nil)),
        "selector_successor.weight" -> tensors.filterNot(_.name == "selector_successor.weight"),
        "mask_embd.weight" -> (tensors :+ Tensor("mask_embd.weight", Seq(1, c.dim))),
      ) do
        fixture.draft.copy(tensors = changed).withFile { bad =>
          Using.resource(new Counting) { cpu =>
            val e = intercept[IllegalArgumentException](DFlashWeights.load(cpu, bad, c))
            assert(e.getMessage.contains(name), clues(name, e.getMessage))
            assert(cpu.placed.isEmpty)
          }
        }
    }
  }
