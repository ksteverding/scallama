package scallama.model

import scala.util.Using
import scallama.backend.CpuBackend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}

/** Check the GGUF and its weight bindings without faulting in expert data. */
class GptOssHeaderSuite extends munit.FunSuite:
  test("every GPT-OSS block agrees with the header, including expert offsets and windows") {
    val selected = sys.env.get("SCALLAMA_TEST_GPT_OSS")
    val name = selected.getOrElse("gpt-oss:20b")
    val path = ModelStore.resolve(name).toOption
    if selected.isDefined then assert(path.isDefined, s"missing requested GGUF: $name")
    else assume(path.isDefined, s"$name is unavailable")
    Using.resource(GgufFile.open(path.get)) { f =>
      import GgmlType.{BF16, F32, MXFP4}
      val c = ModelConfig.fromGguf(f)
      assertEquals(c.architecture, Architecture.GptOss)
      val e = c.experts.get
      val key = c.architecture.id + ".attention.sliding_window_pattern"
      val mask = f.get[IArray[Int]](key)
      val period = f.get[Int](key)
      val window = f[Int](c.architecture.id + ".attention.sliding_window")
      def check(name: String, format: GgmlType, shape: Int*): Unit =
        val t = f.tensor(name)
        assertEquals(t.tpe, format, clues(name))
        assertEquals(t.shape.toList, shape.toList, clues(name))
      check("token_embd.weight", BF16, c.vocabSize, c.dim)
      check("output.weight", BF16, c.vocabSize, c.dim)
      check("output_norm.weight", F32, c.dim)
      for l <- 0 until c.layers do
        val a = c.attention(l)
        val local = mask.fold(period.fold(l % 2 == 0)(p => p == 0 || (l + 1) % p != 0))(_(l) != 0)
        assertEquals(a.window, if local then window else ModelConfig.Unlimited)
        def tensor(s: String, format: GgmlType, dims: Int*) = check(s"blk.$l.$s", format, dims*)
        val (q, kv) = (c.heads * a.headDim, a.kvHeads * a.headDim)
        for (tag, rows, cols) <- Seq(("q", q, c.dim), ("k", kv, c.dim), ("v", kv, c.dim), ("output", c.dim, q)) do
          tensor(s"attn_$tag.weight", BF16, rows, cols)
          tensor(s"attn_$tag.bias", F32, rows)
        tensor("attn_sinks.weight", F32, c.heads)
        tensor("attn_norm.weight", F32, c.dim)
        tensor("post_attention_norm.weight", F32, c.dim)
        tensor("ffn_gate_inp.weight", F32, e.count, c.dim)
        tensor("ffn_gate_inp.bias", F32, e.count)
        for (tag, rows, cols) <- Seq(("gate", e.hidden, c.dim), ("up", e.hidden, c.dim), ("down", c.dim, e.hidden)) do
          tensor(s"ffn_${tag}_exps.weight", MXFP4, e.count, rows, cols)
          tensor(s"ffn_${tag}_exps.bias", F32, e.count, rows)
      val mapped = new CpuBackend():
        override def weight(t: TensorInfo): Weight = CpuBackend.Matrix.mapped(t)
      Using.resource(mapped) { b =>
        val weights = Weights(b, f, c)
        assertEquals(weights.blocks.length, c.layers)
        assertEquals(weights.output.rows, c.vocabSize)
      }
      val pattern = f.metadata.get(key).fold("alternating GPT-OSS default")(_.render)
      val windows = c.attention.count(_.window != ModelConfig.Unlimited)
      println(s"$name ${f.path.getFileName} GGUF v${f.version}, ${f.tensors.size} tensors, ${c.layers} layers, " +
        s"${e.used}/${e.count} experts, ${c.dim}x${e.hidden}, $windows local/$window, ${c.layers-windows} full ($pattern)")
    }
  }
