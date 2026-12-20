package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, RopePairing, Rotation, Span}
import scallama.gguf.{GgmlType, GgufError, GgufFile}
import scala.util.{Failure, Success, Try, Using}

class Phi3ConfigSuite extends munit.FunSuite:
  // Phi 4 Mini in small: three heads of 32 of which the first 24 components turn, one key head.
  private val (dim, heads, kvHeads, ffn, vocab) = (96, 3, 1, 64, 8)
  private def meta(long: Boolean, gain: Option[Float]) =
    Seq("general.architecture" -> Meta.Str("phi3"), "phi3.embedding_length" -> Meta.Num(dim), "phi3.block_count" -> Meta.Num(1),
      "phi3.attention.head_count" -> Meta.Num(heads), "phi3.attention.head_count_kv" -> Meta.Num(kvHeads), "phi3.feed_forward_length" -> Meta.Num(ffn),
      "phi3.context_length" -> Meta.Num(if long then 131072 else 4096), "phi3.rope.dimension_count" -> Meta.Num(24),
      "phi3.attention.sliding_window" -> Meta.Num(262144)) ++
      Option.when(long)("phi3.rope.scaling.original_context_length" -> Meta.Num(4096)) ++ gain.map(g => "phi3.rope.scaling.attn_factor" -> Meta.Real(g))
  private def tensors(long: Boolean) =
    Seq(Tensor("token_embd.weight", Seq(vocab, dim)), Tensor("output_norm.weight", Seq(dim)), Tensor("blk.0.attn_norm.weight", Seq(dim)),
      Tensor("blk.0.attn_qkv.weight", Seq(dim + 2 * kvHeads * 32, dim)), Tensor("blk.0.attn_output.weight", Seq(dim, dim)),
      Tensor("blk.0.ffn_norm.weight", Seq(dim)), Tensor("blk.0.ffn_up.weight", Seq(2 * ffn, dim)), Tensor("blk.0.ffn_down.weight", Seq(dim, ffn))) ++
      (if long then Seq(Tensor(LongRope.Short, Seq(12), f32 = Seq.fill(12)(1f)),
        Tensor(LongRope.Long, Seq(12), f32 = Seq.fill(12)(2f))) else Nil)
  private def config(long: Boolean, gain: Option[Float] = None)(run: (GgufFile, ModelConfig) => Unit): Unit =
    MadeUpGguf.withFile(meta(long, gain), tensors(long))(file => run(file, ModelConfig.fromGguf(file)))

  test("a Phi file is a decoder of the common layout whose heads turn in their front part only") {
    config(long = false) { (_, c) =>
      assertEquals((c.architecture, c.architecture.ropePairing), (Architecture.Phi3, RopePairing.SplitHalf))
      assertEquals((c.dim, c.heads, c.ffnDim, c.vocabSize, c.layers), (dim, heads, ffn, vocab, 1))
      assertEquals((c.attention(0).headDim, c.attention(0).kvHeads, c.attention(0).rotated, c.attention(0).window), (32, kvHeads, Some(24), ModelConfig.Unlimited))
      assertEquals((c.longRope, c.automaticContext, c.queryKeyScale), (None, 4096, c.attentionScale))
      assertEquals(c.restingQueryScale, None)
    }
  }

  test("a long-context file gives the engine's own context as the first set's stretch and scales queries and keys by the stated gain") {
    config(long = true, gain = Some(1.19024f)) { (_, c) =>
      assertEquals(c.longRope.map(r => (r.originalContext, r.trainedContext)), Some((4096, 131072)))
      assertEquals((c.trainedContext, c.automaticContext), (131072, 4096))
      // One set of factors holds for a conversation: it does not go on past its context by cutting rows.
      assert(!c.cutsRows)
      assertEqualsFloat(c.queryKeyScale, c.attentionScale * 1.19024f * 1.19024f, 1e-6f)
      // The eight components of a head that do not turn keep their size: the gain's square is taken out of them.
      assertEqualsFloat(c.restingQueryScale.get, 1f / (1.19024f * 1.19024f), 1e-6f)
    }
  }

  test("the split activation budget includes Phi's resting query scales before serving") {
    config(long = true) { (file, c) =>
      val sizes = scala.collection.mutable.ArrayBuffer.empty[Long]
      val cpu = new CpuBackend():
        override def alloc(elems: Int): Buf =
          sizes += 4L * elems
          super.alloc(elems)
      try
        val batch = 4
        val model = Transformer(cpu, file, batch, positions = c.automaticContext)
        val before = sizes.toVector
        val verified = 4L * Transformer.MaxLogitRows * c.dim
        val page = 2L << 20
        val budget = scallama.cuda.DenseBudget
        assertEquals(budget.activations(file, c, batch, page), budget.buffers(before :+ verified, page))
        val session = model.newSession(batch)
        try session.eval(Array(Input.token(1)))
        finally session.release()
        assertEquals(sizes.count(_ == 4L * batch * c.qDim), before.count(_ == 4L * batch * c.qDim))
      finally cpu.close()
    }
  }

  test("a file that states no gain gets the one that follows from its two contexts") {
    // sqrt(1 + ln(32) / ln(4096)), which the Phi 4 Mini file states as 1.190238.
    assertEqualsDouble(LongRope(4096, 131072, None).gain, 1.190238, 1e-6)
    assertEqualsDouble(LongRope(4096, 4096, None).gain, 1.0, 0.0)
  }

  test("the second set of factors applies from the position after the first set's stretch") {
    val rope = LongRope(4096, 131072, None)
    assertEquals((rope.divisors(0), rope.divisors(4096), rope.divisors(4097)), (LongRope.Short, LongRope.Short, LongRope.Long))
  }

  test("an evenly split Phi QKV tensor still has to match the configured key and value widths") {
    val wrong = tensors(long = false).map { t =>
      if t.name == "blk.0.attn_qkv.weight" then t.copy(dims = Seq(dim + 2 * 16, dim)) else t
    }
    intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(meta(long = false, None), wrong) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val _ = Transformer(cpu, file, maxBatch = 2)
        }
      }
    }
  }

  test("a public Phi session uses the rotary regime of its capacity or refuses the session") {
    config(long = true) { (file, _) =>
      var phase = Double.NaN
      val cpu = new CpuBackend():
        override def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation): Unit =
          phase = (span.pos0 + span.n - 1) * rotation.frequencies(0)
          super.prepareQueries(q, span, heads, headDim, norm, eps, rotation)
      try
        val model = Transformer(cpu, file, maxBatch = 2)
        def queryPhase(session: Transformer#Session): Double =
          phase = Double.NaN
          try
            val _ = session.eval(Array(Input.token(1), Input.token(2)))
            phase
          finally session.release()

        assertEqualsDouble(queryPhase(model.newSession(4096)), 1.0, 1e-8)
        val explicit = Transformer(cpu, file, maxBatch = 2, positions = 4097)
        assertEqualsDouble(queryPhase(explicit.newSession(4097)), 0.5, 1e-8)
        Try(model.newSession(4097)) match
          case Success(session) => assertEqualsDouble(queryPhase(session), 0.5, 1e-8)
          case Failure(_: IllegalArgumentException) => ()
          case Failure(error) => throw error
      finally cpu.close()
    }
  }

  test("Phi refuses incomplete or invalid LongRoPE data before it reaches rotation") {
    val valid = tensors(long = true)
    def withShort(factors: Seq[Float]): Seq[Tensor] = valid.map { t =>
      if t.name == LongRope.Short then t.copy(dims = Seq(factors.length), f32 = factors) else t
    }
    val cases = Seq(
      ("only the short factor tensor", valid.filterNot(_.name == LongRope.Long), None),
      ("only the long factor tensor", valid.filterNot(_.name == LongRope.Short), None),
      ("a short factor table", withShort(Seq(1f)), None),
      ("a zero divisor", withShort(0f +: Seq.fill(11)(1f)), None),
      ("a nonfinite gain", valid, Some(Float.NaN)),
    )
    val unchecked = cases.flatMap { (label, fixture, gain) =>
      val loaded = Try(MadeUpGguf.withFile(meta(long = true, gain), fixture) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val _ = Transformer(cpu, file, maxBatch = 2, positions = 4096)
        }
      })
      loaded match
        case Failure(_: IllegalArgumentException) | Failure(_: GgufError) => None
        case Failure(error: IndexOutOfBoundsException) => Some(s"$label (${error.getClass.getSimpleName})")
        case Failure(error) => throw error
        case Success(_)     => Some(label)
    }
    assertEquals(unchecked, Seq.empty[String])
  }

  test("a file of Phi 4 Mini's geometry passes the checks of a crafted file: its layers, heads and tied output") {
    // 24 heads of 128 over 8 key/value heads, 96 components that turn, rotary factors of 48,
    // no output of its own; the fused tensors are stored as the real file stores them.
    val (width, layers, ffn) = (3072, 2, 64)
    val metadata = Seq("general.architecture" -> Meta.Str("phi3"), "phi3.embedding_length" -> Meta.Num(width), "phi3.block_count" -> Meta.Num(layers),
      "phi3.attention.head_count" -> Meta.Num(24), "phi3.attention.head_count_kv" -> Meta.Num(8), "phi3.feed_forward_length" -> Meta.Num(ffn),
      "phi3.context_length" -> Meta.Num(131072), "phi3.rope.dimension_count" -> Meta.Num(96), "phi3.attention.sliding_window" -> Meta.Num(262144),
      "phi3.rope.scaling.original_context_length" -> Meta.Num(4096), "phi3.rope.scaling.attn_factor" -> Meta.Real(1.190238f))
    val blocks = (0 until layers).flatMap { l =>
      Seq(Tensor(s"blk.$l.attn_norm.weight", Seq(width)), Tensor(s"blk.$l.attn_qkv.weight", Seq(width + 2 * 8 * 128, width), GgmlType.Q4_0),
        Tensor(s"blk.$l.attn_output.weight", Seq(width, width), GgmlType.Q4_0), Tensor(s"blk.$l.ffn_norm.weight", Seq(width)),
        Tensor(s"blk.$l.ffn_up.weight", Seq(2 * ffn, width), GgmlType.Q4_0), Tensor(s"blk.$l.ffn_down.weight", Seq(width, ffn), GgmlType.Q4_0))
    }
    val tensors = Seq(Tensor("token_embd.weight", Seq(vocab, width)), Tensor("output_norm.weight", Seq(width)),
      Tensor(LongRope.Short, Seq(48), f32 = Seq.fill(48)(1f)), Tensor(LongRope.Long, Seq(48), f32 = Seq.fill(48)(2f))) ++ blocks
    MadeUpGguf.withFile(metadata, tensors) { file =>
      assertEquals(file.tensor("blk.1.attn_k.weight").rows, 1024)
      val c = ModelConfig.fromGguf(file)
      assertEquals((c.layers, c.heads, c.qDim, c.kvDim), (layers, 24, 3072, 1024))
      assertEquals((c.attention(1).headDim, c.attention(1).kvHeads, c.attention(1).rotated), (128, 8, Some(96)))
      val cpu = CpuBackend()
      try
        val weights = Weights[cpu.type](cpu, file, c, end = Some(0))
        assertEquals((weights.output.rows, weights.output.cols), (vocab, width))
      finally cpu.close()
    }
  }
