package scallama.model

import scala.util.{Try, Using}
import scallama.{Fixtures, MadeUpGguf, Top}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.gguf.{GgufError, GgufFile}
import scallama.sampling.{Sampler, SamplingParams}

class AssistantHeadSuite extends munit.FunSuite:
  test("the tied dense head preserves vocabulary order, ties and sampling probabilities") {
    val cpu = CpuBackend()
    val tied = Fixtures.f32Tensor("token_embd.weight", 5, 2, Array(2f, 0f, 1f, 2f, -3f, 1f, 1f, 2f, 0f, -1f))
    val head = AssistantHead[cpu.type](cpu, tied, None)
    val hidden = Array(2f, 3f)
    val scores = head.logits(hidden, 1).head
    val expected = Array(4f, 8f, -3f, 8f, -3f)
    for k <- Seq(1, 2, 3, 7) do
      val got = head.top(hidden, 1, k).head
      val ref = Top.of(expected, k)
      assertEquals(got.indices.toList, ref.indices.toList)
      assertEquals(got.values.toList, ref.values.toList)
      val sampler = Sampler(SamplingParams(topK = k, topP = 1f))
      assertEquals(sampler.distribution(got).probs.toList, sampler.distribution(expected).probs.toList)
    assertEquals(head.logits(Array(0f, 1f), 1).head.toList, List(0f, 2f, 1f, 2f, -1f))
    assertEquals(scores.toList, expected.toList)
  }

  // v, -v and u, with u perpendicular to v. By default the Clef head uses only the lexical prior.
  private val dim = 16
  private val v = Vector.tabulate(dim)(i => if i % 2 == 0 then 1f else -1f)
  private val u = Vector.tabulate(dim)(i => if i % 4 < 2 then 1f else -1f)
  private val embeddings = Vector(v, v.map(-_), u)

  private def withClef(width: Int = 4, heads: Int = 1, omit: Option[String] = None,
      weights: Map[String, Seq[Float]] = Map.empty)(run: GgufFile => Unit): Unit =
    val meta = MadeUpGguf.decoderMetadata("clef", dim, 1, "clef.decision.type" -> Meta.Str("clef"),
      "clef.decision.head_count" -> Meta.Num(heads), "clef.decision.routing_block_count" -> Meta.Num(1),
      "clef.decision.block_count" -> Meta.Num(0))
    val identity = Vector.tabulate(dim * dim)(i => if i / dim == i % dim then 1f else 0f)
    val backbone = MadeUpGguf.denseDecoder(dim).map { t =>
      t.name match
        case "token_embd.weight" => t.copy(dims = Seq(embeddings.size, dim), f32 = embeddings.flatten)
        case "blk.0.ffn_norm.weight" => t.copy(name = "blk.0.post_attention_norm.weight")
        case "output_norm.weight" | "blk.0.attn_norm.weight" => t.copy(f32 = Seq.fill(dim)(1f))
        case "blk.0.attn_v.weight" | "blk.0.attn_output.weight" => t.copy(f32 = identity)
        case _ => t
    }
    def norm(name: String, size: Int) =
      Seq(Tensor(s"$name.weight", Seq(size), f32 = Seq.fill(size)(1f)), Tensor(s"$name.bias", Seq(size)))
    def linear(name: String, in: Int, out: Int) =
      Seq(Tensor(s"$name.weight", Seq(out, in)), Tensor(s"$name.bias", Seq(out)))
    val block = "dec.blk.0"
    val routing = Seq("cross_attn_norm", "cross_attn_norm_kv", "ffn_norm").flatMap(n => norm(s"$block.$n", width)) ++
      Seq("cross_attn_q", "cross_attn_k", "cross_attn_v", "cross_attn_o", "ffn_up", "ffn_down").flatMap(n => linear(s"$block.$n", width, width))
    val projections = Seq("memory", "question", "option_question", "global", "option_context", "option_lexical")
      .map(n => Tensor(s"decision.proj_$n.weight", Seq(width, dim)))
    val norms = norm("decision.hidden_norm", dim) ++
      Seq("option_summary_norm", "field_norm", "option_norm").flatMap(n => norm(s"decision.$n", width))
    val head = projections ++ norms ++ routing ++ linear("decision.scorer", 4 * width, width) ++ Seq(
      Tensor("token_types.weight", Seq(3, width)), Tensor("decision.scales", Seq(3), f32 = Seq.fill(3)(1f)),
      Tensor("decision.scorer_out.weight", Seq(width), f32 = Seq.fill(width)(1f)), Tensor("decision.scorer_out.bias", Seq(1)),
    )
    val kept = head.filterNot(t => omit.contains(t.name)).map(t => t.copy(f32 = weights.getOrElse(t.name, t.f32)))
    MadeUpGguf.withFile(meta, backbone ++ kept)(run)

  test("Clef scores full and partial batches with a wide scorer") {
    val tokens = Array(0, 2, 1, 2, 1, 0, 2, 0)
    val states = tokens.flatMap(id => embeddings(id))
    val questions = Seq(Asked(1, WordRange(0, 1)), Asked(1, WordRange(1, 2)))
    val options = Seq(Offered(1, WordRange(2, 4)), Offered(0, WordRange(4, 5)), Offered(1, WordRange(5, 6)), Offered(0, WordRange(6, 8)))
    for width <- Seq(4, 5) do withClef(width) { file =>
      Using.resource(CpuBackend()) { cpu =>
        // Both widths load: with one head any width is whole heads.
        val scores = JointHead[cpu.type](cpu, file, ModelConfig.fromGguf(file), maxBatch = 3).scores(states, tokens, questions, options)
        val diagonal = 1 / Math.sqrt(2)
        val expected = Seq(0.0, -1.0, diagonal, diagonal)
        assertEquals(scores.size, expected.size)
        scores.lazyZip(expected).foreach((got, want) => assertEqualsDouble(got, want, 1e-6))
      }
    }
  }

  test("Clef projects and scores each option across two full batches and a final partial batch") {
    // Project the first two coordinates of v, -v and u. Their normalized first coordinates are a, -a and 0.
    val projection = Vector.fill(2 * dim)(0f).updated(0, 1f).updated(dim + 1, 1f)
    // The scorer reads that coordinate x from the option and gives GELU(x) - GELU(-x) = x.
    val first = Seq.fill(8)(0f).updated(2, 1f)
    val weights = Map(
      "decision.proj_option_lexical.weight" -> projection,
      "decision.scorer.weight" -> (first ++ first.map(-_)),
      "decision.scorer_out.weight" -> Seq(1f, -1f),
      "decision.scales" -> Seq(0f, 0f, 1f),
    )
    val tokens = Array(0, 0, 2, 1, 2, 1, 0, 1)
    val states = tokens.flatMap(id => embeddings(id))
    val questions = Seq(Asked(1, WordRange(0, 1)))
    val options = (1 until tokens.length).map(i => Offered(0, WordRange(i, i + 1)))
    val a = 1 / Math.sqrt(1 + 1e-5)
    val expected = Seq(a, 0.0, -a, 0.0, -a, a, -a)
    withClef(width = 2, weights = weights) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val scores = JointHead[cpu.type](cpu, file, ModelConfig.fromGguf(file), maxBatch = 3).scores(states, tokens, questions, options)
        assertEquals(scores.size, expected.size)
        for i <- expected.indices do assertEqualsDouble(scores(i), expected(i), 1e-6, clues(i))
      }
    }
  }

  test("Clef rejects attention heads that leave a channel unused") {
    withClef(width = 4, heads = 3) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val _ = intercept[IllegalArgumentException](JointHead[cpu.type](cpu, file, ModelConfig.fromGguf(file), maxBatch = 1))
      }
    }
  }

  test("Clef requires the whole decision head at load") {
    for missing <- Seq(None, Some("decision.scorer_out.bias")) do withClef(omit = missing) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val load = Try(Transformer(cpu, file, maxBatch = 2))
        if missing.isEmpty then assert(load.isSuccess, load.toString)
        else assert(load.failed.toOption.exists {
          case _: GgufError | _: IllegalArgumentException => true
          case _ => false
        }, load.toString)
      }
    }
  }

  test("joint scoring starts a fresh prompt on a reused session") {
    withClef() { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 2)
        val questions = Seq(Asked(1, WordRange(0, 1)))
        val options = Seq(Offered(0, WordRange(1, 2)), Offered(0, WordRange(2, 3)))
        val prompt = Array(0, 1, 0)
        Using.resources(model.newSession(8), model.newSession(8)) { (used, fresh) =>
          val _ = used.jointScores(Array(2, 2, 2), questions, options)
          val expected = fresh.jointScores(prompt, questions, options)
          val scores = used.jointScores(prompt, questions, options)
          assertEquals(used.position, prompt.length)
          assertEquals(scores, expected)
          // A malformed second request must also leave the previous prompt intact.
          intercept[IllegalArgumentException](used.jointScores(Array(1, 2, 1), questions, options.updated(0, Offered(0, WordRange(2, 1)))))
          assertEquals(used.position, prompt.length)
          assertEquals(used.commonPrefix(Input.tokens(prompt)), prompt.length)
        }
      }
    }
  }

  test("joint scoring rejects malformed requests before reading the prompt") {
    withClef() { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 2)
        val tokens = Array(0, 1)
        val questions = Seq(Asked(1, WordRange(0, 1)))
        val options = Seq(Offered(0, WordRange(1, 2)))
        val invalid = Seq(
          ("empty option span", tokens, questions, Seq(Offered(0, WordRange(1, 1)))),
          ("reversed option span", tokens, questions, Seq(Offered(0, WordRange(2, 1)))),
          ("option past the prompt", tokens, questions, Seq(Offered(0, WordRange(1, 3)))),
          ("negative question start", tokens, Seq(Asked(1, WordRange(-1, 1))), options),
          ("unknown option owner", tokens, questions, options :+ Offered(1, WordRange(1, 2))),
          ("unknown question kind", tokens, Seq(Asked(3, WordRange(0, 1))), options),
          ("question without options", tokens, questions, Nil),
          ("empty prompt", Array.empty[Int], questions, options),
        )

        Using.resource(model.newSession(8)) { session =>
          val scores = session.jointScores(tokens, questions, options)
          assertEquals(scores.size, options.size)
          assert(scores.forall(_.isFinite))
        }
        for (label, prompt, asked, offered) <- invalid do
          Using.resource(model.newSession(8)) { session =>
            val result = Try(session.jointScores(prompt, asked, offered))
            assertEquals(session.position, 0, clues(label, result))
            assert(result.failed.toOption.exists(_.isInstanceOf[IllegalArgumentException]), clues(label, result))
          }
      }
    }
  }

  test("a lens tap must belong to the current prompt") {
    val meta = MadeUpGguf.decoderMetadata("llama", 8, 1)
    MadeUpGguf.withFile(meta, MadeUpGguf.denseDecoder(8)) { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 2)
        val taps = Lens.taps(model.config, LensAsk(positions = LensPositions.Selected(Seq(1))), 2).toOption.get
        Using.resource(model.newSession(8)) { session =>
          intercept[IllegalArgumentException](Lens.read(model)(session, LensPlan(Input.tokens(Array(0)), taps, 1)))
          assertEquals(session.position, 0)
        }
      }
    }
  }

  test("lens admission accounts for the retained top tokens") {
    // Qwen3 0.6B geometry. Admission only needs the configuration.
    val layer = AttentionShape(128, 8, ModelConfig.Unlimited, 1000000f, ropeFactors = true)
    val config = ModelConfig(Architecture.Qwen3, 1024, 3072, 16, IArray.fill(28)(layer),
      151936, 40960, 1e-6f, 1f, 1f, 1f, None)
    val all = LensAsk(positions = LensPositions.All, top = 1)
    assert(Lens.taps(config, all, 128).isRight)
    assert(Lens.taps(config, all.copy(top = config.vocabSize), 128).isLeft)
  }
