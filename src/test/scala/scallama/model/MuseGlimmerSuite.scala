package scallama.model

import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.Meta
import scallama.backend.{CpuBackend, RopePairing}
import scallama.cuda.DenseBudget
import scallama.tokenizer.Tokenizer
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

class MuseGlimmerSuite extends munit.FunSuite:
  import MuseGlimmerFixture.*

  test("a muse-glimmer header reads the family's window, rotation, norms, gate and logit scale") {
    val fixture = ModelFixture()
    fixture.withModel { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(Architecture.parse("muse-glimmer"), Right(Architecture.MuseGlimmer))
      assert(Architecture.MuseGlimmer.runnable)
      assertEquals(config.architecture.ropePairing, RopePairing.Adjacent)
      assertEquals((config.dim, config.layers, config.heads, config.vocabSize), (dim, layers, heads, vocab))
      assertEquals((config.normEps, config.postNormEps), (eps, Some(postEps)))
      assert(config.embeddingNorm)
      assertEqualsDouble(config.logitScale, logitScale, 1e-7)
      assertEquals(config.logitSoftCap, Some(logitSoftCap))
      assertEquals(config.attentionScale, 1f / 2f)
      for (shape, l) <- config.attention.zipWithIndex do
        assertEquals((shape.headDim, shape.kvHeads), (headDim, kvHeads))
        assertEquals(shape.window, if windowPattern(l) != 0 then window else ModelConfig.Unlimited, clues(l))
        assertEquals(shape.rotated, if windowPattern(l) != 0 then None else Some(0), clues(l))
        assertEquals(shape.ropeBase, base, clues(l))
    }
  }

  test("a dflash drafter is refused by name and is not offered as a family the engine runs") {
    assertEquals(Architecture.parse("dflash"), Right(Architecture.Dflash))
    assert(!Architecture.Dflash.runnable)
    assert(!Architecture.unsupported("modern-bert").contains("dflash"))
    MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("dflash")), Nil) { file =>
      val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      assert(error.getMessage.contains("dflash"), error.getMessage)
    }
  }

  // A pass of more rows than a step has looks the embeddings of its tokens up in one go (`Weights.embedded`).
  test("the processor reads a prompt in one long pass like the slow reference") {
    val fixture = ModelFixture(context = LongPrompt.context)
    fixture.withModel { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = LongPrompt.context)
        Using.resource(model.newSession(LongPrompt.context)) { session =>
          val error = Fixtures.relativeError(session.eval(Input.tokens(LongPrompt.tokens.toArray)), fixture.referenceLogits(LongPrompt.tokens).last.map(_.toFloat))
          assert(error < 1e-4, f"relative error $error")
        }
      }
    }
  }

  test("the processor matches the slow reference past the sliding window") {
    val fixture = ModelFixture()
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    fixture.withModel { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        Using.resource(model.newSession(context)) { session =>
          val actual = session.evalEach(tokens.toArray)
          val expected = fixture.referenceLogits(tokens)
          assertEquals(actual.length, expected.length)
          for (got, want) <- actual.zip(expected) do
            val error = Fixtures.relativeError(got, want.map(_.toFloat))
            assert(error < 1e-4, f"relative error $error")
          assertEquals(session.position, tokens.length)
        }
      }
    }
  }

  test("a prompt read token by token or in two passes ends in the logits of one pass") {
    val fixture = ModelFixture()
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    fixture.withModel { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        val whole = Using.resource(model.newSession(context))(_.eval(Input.tokens(tokens.toArray)).clone())
        val each = Using.resource(model.newSession(context)) { session =>
          tokens.map(t => session.eval(Input.tokens(Array(t))).clone()).last
        }
        val halves = Using.resource(model.newSession(context)) { session =>
          session.eval(Input.tokens(tokens.take(4).toArray)): Unit
          session.eval(Input.tokens(tokens.drop(4).toArray)).clone()
        }
        for (found, label) <- Seq(each -> "token by token", halves -> "two passes") do
          for i <- whole.indices do assertEqualsDouble(found(i).toDouble, whole(i).toDouble, 1e-5, clues(label, i))
      }
    }
  }

  test("two requests in one pass agree with each request alone") {
    val fixture = ModelFixture()
    val first = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1)
    val second = Seq(4, 2, 6, 0, 5)
    fixture.withModel { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 16)
        Using.resources(model.newSession(context), model.newSession(context)) { (a, b) =>
          a.eval(Input.tokens(first.take(5).toArray))
          b.eval(Input.tokens(second.take(2).toArray))
          val got = model.evalTogether(Seq(
            a -> Input.tokens(first.drop(5).toArray),
            b -> Input.tokens(second.drop(2).toArray),
          ))
          val expectedFirst = fixture.referenceLogits(first).last.map(_.toFloat)
          val expectedSecond = fixture.referenceLogits(second).last.map(_.toFloat)
          assert(Fixtures.relativeError(got(0), expectedFirst) < 1e-4)
          assert(Fixtures.relativeError(got(1), expectedSecond) < 1e-4)
        }
      }
    }
  }

  for name <- Seq("inkling2", "llama4") do test(s"the $name splitter is GPT-4o's, takes whole words before merges and adds the BOS its file asks for") {
    val words = IndexedSeq("<e>", "1", "2", "12", "Ċ", "ĊĊ", "a", "b", "ab", "Ġ", ".", "Ġ.")
    val metadata = Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(words),
      "tokenizer.ggml.token_type" -> Meta.Ints(3 +: Seq.fill(words.length - 1)(1)),
      "tokenizer.ggml.merges" -> Meta.Strings(Seq("1 2", "Ċ Ċ", "Ġ .")),
      "tokenizer.ggml.pre" -> Meta.Str(name),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.add_bos_token" -> Meta.Bool(true),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      assertEquals(tokenizer.encode("12\n\nab\n\n1").map(words).mkString(" "), "12 ĊĊ ab ĊĊ 1")
      assertEquals(tokenizer.bos, Some(0))
    }
  }

  test("a model with an attention gate of another width is refused by the tensor's name") {
    val fixture = ModelFixture()
    val tensors = fixture.tensors.map(t => if t.name == "blk.0.attn_gate.weight" then t.copy(dims = Seq(3, dim), f32 = Nil) else t)
    MadeUpGguf.withFile(fixture.metadata, tensors) { file =>
      val config = ModelConfig.fromGguf(file)
      Using.resource(CpuBackend()) { cpu =>
        val error = intercept[IllegalArgumentException](Weights[cpu.type](cpu, file, config))
        assert(error.getMessage.contains("blk.0.attn_gate.weight"), error.getMessage)
      }
    }
  }

  test("the split activation ledger counts the wide attention gate scratch") {
    val fixture = ModelFixture()
    fixture.withModel { file =>
      val config = ModelConfig.fromGguf(file)
      for n <- Seq(4, 16) do
        val sizes = ArrayBuffer.empty[Long]
        val cpu = new CpuBackend:
          override def alloc(elems: Int): Buf =
            sizes += 4L * elems
            super.alloc(elems)
        try
          val model = Transformer(cpu, file, maxBatch = n)
          val verifiedStates = 4L * Transformer.MaxLogitRows * config.dim
          for unit <- Seq(1L, 2L << 20) do
            val resident = (sizes.toVector :+ verifiedStates).map(b => Math.ceilDiv(b, unit) * unit).sum
            assertEquals(DenseBudget.activations(file, model.config, n, unit), resident)
        finally cpu.close()
    }
  }
