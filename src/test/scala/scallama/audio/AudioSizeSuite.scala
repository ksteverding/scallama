package scallama.audio

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{Activation, CpuBackend}
import scala.util.Using

class AudioSizeSuite extends munit.FunSuite:
  private val stem =
    Seq(0, 2, 5).map(i => Tensor(s"a.conv1d.$i.weight", Seq(1, 1, 3, 3))) ++
      Seq("a.conv1d.3", "a.conv1d.6", "a.pre_encode.out").flatMap(name =>
        Seq(Tensor(s"$name.weight", Seq(1, 1)), Tensor(s"$name.bias", Seq(1))))

  test("an audio grid cannot wrap to zero before the first halving"):
    MadeUpGguf.withFile(Nil, stem) { file =>
      Using.resource(CpuBackend()) { cpu =>
        intercept[ArithmeticException](Stem[cpu.type](cpu, file, false, Activation.Silu, 8, (1 << 30) - 1))
      }
    }

  test("the stem checks the projected matrix before passing it to the backend"):
    val tensors = stem.map(t => if t.name == "a.pre_encode.out.weight" then t.copy(dims = Seq(65536, 1)) else t)
    val backend = new CpuBackend():
      override def weight(t: scallama.gguf.TensorInfo): Weight =
        if t.name == "a.pre_encode.out" then fail(s"projection received ${t.data.byteSize()} bytes")
        super.weight(t)
    Using.resource(backend) { cpu =>
      MadeUpGguf.withFile(Nil, tensors) { file =>
        intercept[ArithmeticException](Stem[cpu.type](cpu, file, false, Activation.Silu, 8 * 65536, 1))
      }
    }

  private def attention(name: String) =
    Seq("attn_q", "attn_k", "attn_v", "attn_out", "attn_q_norm", "attn_k_norm", "ln1", "ln2", "ffn_up", "ffn_gate", "ffn_down")
      .map(key => Tensor(s"$name.$key.weight", Seq(4, 4)))

  // Stop at the first cache request. No inference or codec weights are needed.
  private class BeforeCache extends CpuBackend():
    override def kvCache(positions: Int, widths: Seq[Int]): KvCache =
      fail(s"requested $positions positions of widths $widths")

  private def encoder(window: Int, kv: Int): Unit =
    val meta = Seq("projector_type" -> Meta.Str("lfm3a"), "num_mel_bins" -> Meta.Num(8), "embedding_length" -> Meta.Num(4),
      "attention.head_count" -> Meta.Num(1), "attention.head_count_kv" -> Meta.Num(kv), "block_count" -> Meta.Num(2), "window_size" -> Meta.Num(window))
    val projection = Seq("a.post_ln.weight", "mm.a.mlp.0.weight", "mm.a.mlp.0.bias", "mm.a.mlp.1.weight", "mm.a.mlp.1.bias",
      "mm.a.mlp.3.weight", "mm.a.mlp.3.bias").map(name => Tensor(name, Seq(4, 4)))
    MadeUpGguf.withFile(meta.map((k, v) => s"clip.audio.$k" -> v), stem ++ attention("a.blk.0") ++ attention("a.blk.1") ++ projection) { file =>
      Using.resource(BeforeCache())(cpu => intercept[ArithmeticException](Lfm3Audio(file).encoder(cpu))): Unit
    }

  test("overlapping audio windows cannot wrap the number of preceding rows"):
    encoder(Int.MaxValue, 1)

  test("the audio encoder checks the key width before asking for a cache"):
    encoder(4, (1 << 30) + 1)

  test("the voice checks the key width before asking for a cache"):
    val meta = Seq("projector_type" -> Meta.Str("lfm3a_gen"), "embedding_length" -> Meta.Num(4), "attention.head_count" -> Meta.Num(1),
      "attention.head_count_kv" -> Meta.Num((1 << 30) + 1), "block_count" -> Meta.Num(1))
    val code = Seq("blk.0.attn_gate.weight", "proj_in.weight", "proj_in.bias", "output_norm.weight", "head_norm.weight", "mask_embd", "out_embd.weight")
      .map(name => Tensor(s"a.gen.code.$name", Seq(4, 4)))
    val tensors = attention("a.gen.code.blk.0") ++ code :+ Tensor("a.gen.code.embd.weight", Seq(1, 2, 4))
    MadeUpGguf.withFile(meta.map((k, v) => s"clip.gen.audio.$k" -> v), tensors) { file =>
      Using.resource(BeforeCache())(cpu => intercept[ArithmeticException](Lfm3Voice(file).speaker(cpu)))
    }
