package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, ExpertGating, ExpertRouting, Routing}
import scallama.gguf.{GgufError, TensorInfo}
import scala.util.{Failure, Success, Try, Using}

/** What the engine reads of a Flint 1.1 header and tensors: the family's settings, their
  * validation, and the names of the tensors whose shapes disagree with them. All files are
  * synthetic and small; no model file or card is needed.
  */
class FlintConfigSuite extends munit.FunSuite:
  import FlintConfigSuite.*

  test("the flint family is recognized and its header values are read"):
    assertEquals(Architecture.parse("flint"), Right(Architecture.Flint))
    assert(Architecture.Flint.runnable)
    MadeUpGguf.withFile(metadata(), minimalTensors) { file =>
      val c = ModelConfig.fromGguf(file)
      assertEquals(c.architecture, Architecture.Flint)
      assertEquals((c.layers, c.dim, c.ffnDim, c.heads), (Layers, Dim, Ffn, Heads))
      assertEquals((c.vocabSize, c.trainedContext), (Vocabulary, Context))
      assertEquals(c.normEps, Eps)
      assertEquals(c.experts, Some(ExpertShape(Experts, Used, ExpertWidth)))
      assertEquals(c.leadingDense, LeadingDense)
      assertEquals(c.sharedExpertWidth, Some(SharedWidth))
      assertEquals(c.expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 1f))
      assertEquals(c.attentionScale, 1f / Math.sqrt(HeadDim).toFloat)
      for (shape, l) <- c.attention.zipWithIndex do
        assertEquals((shape.headDim, shape.kvHeads, shape.ropeBase), (HeadDim, KvHeads, 10000f), clues(l))
        assertEquals(shape.window, if WindowPattern(l) then Window else ModelConfig.Unlimited, clues(l))
        assertEquals(shape.rotated, if RopePattern(l) then None else Some(0), clues(l))
    }

  test("a missing flint setting is refused by its key"):
    for key <- requiredKeys do
      val without = metadata().filterNot(_._1 == key)
      MadeUpGguf.withFile(without, minimalTensors) { file =>
        Try(ModelConfig.fromGguf(file)) match
          case Failure(error: GgufError)        => assert(error.getMessage.contains(key), clues(key, error.getMessage))
          case Failure(error: IllegalArgumentException) => assert(error.getMessage.contains(key), clues(key, error.getMessage))
          case Failure(error)                   => throw error
          case Success(_)                       => fail(s"$key missing was accepted")
      }

  test("a file without expert_weights_scale scales the expert shares by one"):
    MadeUpGguf.withFile(metadata().filterNot(_._1 == "flint.expert_weights_scale"), minimalTensors) { file =>
      assertEquals(ModelConfig.fromGguf(file).expertRouting, ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale = 1f))
    }

  test("flint scales the selected expert shares after normalization"):
    MadeUpGguf.withFile(metadata(expertScale = 1.75f), minimalTensors) { file =>
      val routing = ModelConfig.fromGguf(file).expertRouting
      // The two largest sigmoids are 3/4 and 1/2, so the selected experts split 1.75 in the ratio 3 to 2.
      val scores = Array(0f, -1f, Math.log(3.0).toFloat, -2f)
      val routes = Routing.select(scores, 1, Experts, Used, routing)
      assertEquals(routes.experts.toSeq, Seq(2, 0))
      assertEqualsDouble(routes.weights(0).toDouble, 1.05, 1e-6)
      assertEqualsDouble(routes.weights(1).toDouble, 0.70, 1e-6)
    }

  test("an invalid flint setting is refused with the key and its value"):
    val cases: Seq[(String, Meta)] = Seq(
      "flint.leading_dense_block_count" -> Meta.Num(-1),
      "flint.leading_dense_block_count" -> Meta.Num(Layers + 1),
      "flint.expert_shared_feed_forward_length" -> Meta.Num(0),
      "flint.expert_shared_count" -> Meta.Num(0),
      "flint.expert_gating_func" -> Meta.Num(0),
      "flint.expert_gating_func" -> Meta.Num(3),
      "flint.expert_weights_scale" -> Meta.Real(0f),
      "flint.expert_weights_scale" -> Meta.Real(-1f),
      "flint.expert_weights_scale" -> Meta.Real(Float.NaN),
      "flint.attention.sliding_window" -> Meta.Num(0),
      "flint.attention.sliding_window_pattern" -> Meta.Bools(WindowPattern.take(Layers - 1)),
      "flint.attention.sliding_window_pattern" -> Meta.Bools(WindowPattern :+ true),
      "flint.attention.sliding_window_pattern" -> Meta.Ints(WindowPattern.map(v => if v then 1 else 0).updated(0, 2)),
      "flint.attention.rope_pattern" -> Meta.Bools(RopePattern.take(Layers - 1)),
      "flint.attention.rope_pattern" -> Meta.Bools(RopePattern :+ false),
      "flint.attention.rope_pattern" -> Meta.Ints(RopePattern.map(v => if v then 1 else 0).updated(0, -1)),
      "flint.attention.value_length" -> Meta.Num(HeadDim + 1),
      "flint.attention.key_length" -> Meta.Num(0),
      "flint.attention.head_count_kv" -> Meta.Num(0),
      "flint.expert_count" -> Meta.Num(0),
      "flint.expert_used_count" -> Meta.Num(0),
      "flint.expert_used_count" -> Meta.Num(Experts + 1),
      "flint.expert_feed_forward_length" -> Meta.Num(0),
      "flint.embedding_length" -> Meta.Num(0),
      "flint.feed_forward_length" -> Meta.Num(0),
      "flint.context_length" -> Meta.Num(0),
      "flint.rope.freq_base" -> Meta.Real(0f),
      "flint.attention.layer_norm_rms_epsilon" -> Meta.Real(-1e-6f),
    )
    for (key, value) <- cases do
      val changed = metadata().map((k, v) => if k == key then key -> value else k -> v)
      MadeUpGguf.withFile(changed, minimalTensors) { file =>
        Try(ModelConfig.fromGguf(file)) match
          case Failure(error: IllegalArgumentException) =>
            assert(error.getMessage.contains(key), clues(key, value, error.getMessage))
          case Failure(error: GgufError) =>
            assert(error.getMessage.contains(key), clues(key, value, error.getMessage))
          case Failure(error) => throw error
          case Success(_)     => fail(s"$key = $value was accepted")
      }

  test("a key count that does not divide the heads is refused"):
    val changed = metadata().map((k, v) => if k == "flint.attention.head_count_kv" then k -> Meta.Num(3) else k -> v)
    MadeUpGguf.withFile(changed, minimalTensors) { file =>
      val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      assert(error.getMessage.contains("head_count_kv") && error.getMessage.contains("does not divide"), error.getMessage)
    }

  test("flint's tensor shapes are refused by the name of the tensor"):
    def accepted(tensors: Seq[Tensor]): Either[String, Unit] =
      Try(MadeUpGguf.withFile(metadata(), tensors) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val _ = Transformer(cpu, file, maxBatch = 4)
        }
      }) match
        case Success(_) => Right(())
        case Failure(error: IllegalArgumentException) => Left(error.getMessage)
        case Failure(error: GgufError) => Left(error.getMessage)
        case Failure(error) => throw error
    assertEquals(accepted(fullTensors), Right(()))

    val mutations: Seq[(String, Tensor => Tensor)] = Seq(
      "blk.0.attn_sinks.weight" -> (_.copy(dims = Seq(Heads + 1))),
      "blk.0.attn_q_norm.weight" -> (_.copy(dims = Seq(HeadDim - 1))),
      "blk.0.attn_k_norm.weight" -> (_.copy(dims = Seq(HeadDim - 1))),
      "blk.0.attn_norm.weight" -> (_.copy(dims = Seq(Dim - 1))),
      "blk.0.ffn_norm.weight" -> (_.copy(dims = Seq(Dim - 1))),
      "blk.0.ffn_gate.weight" -> (_.copy(dims = Seq(Ffn - 4, Dim))),
      "blk.0.ffn_up.weight" -> (_.copy(dims = Seq(Ffn - 4, Dim))),
      "blk.0.ffn_down.weight" -> (_.copy(dims = Seq(Dim, Ffn - 4))),
      "blk.2.ffn_gate_inp.weight" -> (_.copy(dims = Seq(Experts, Dim - 1))),
      "blk.2.ffn_gate_exps.weight" -> (_.copy(dims = Seq(Experts, ExpertWidth - 1, Dim))),
      "blk.2.ffn_up_exps.weight" -> (_.copy(dims = Seq(Experts, ExpertWidth - 1, Dim))),
      "blk.2.ffn_down_exps.weight" -> (_.copy(dims = Seq(Experts, Dim, ExpertWidth - 1))),
      "blk.2.ffn_gate_shexp.weight" -> (_.copy(dims = Seq(SharedWidth + 1, Dim))),
      "blk.2.ffn_up_shexp.weight" -> (_.copy(dims = Seq(SharedWidth + 1, Dim))),
      "blk.2.ffn_down_shexp.weight" -> (_.copy(dims = Seq(Dim, SharedWidth + 1))),
    )
    for (name, change) <- mutations do
      val changed = fullTensors.map(t => if t.name == name then change(t) else t)
      accepted(changed) match
        case Left(message) => assert(message.contains(name), clues(name, message))
        case Right(_)      => fail(s"the wrong shape of $name was accepted")

  test("flint uses the softmax gating function when its header names it"):
    val changed = metadata().map((k, v) => if k == "flint.expert_gating_func" then k -> Meta.Num(1) else k -> v)
    MadeUpGguf.withFile(changed, minimalTensors) { file =>
      val c = ModelConfig.fromGguf(file)
      assertEquals(c.expertRouting.gating, ExpertGating.Softmax)
    }

  test("flint refuses unnormalized softmax routing"):
    val changed = metadata().map {
      case (k, _) if k == "flint.expert_gating_func" => k -> Meta.Num(1)
      case (k, _) if k == "flint.expert_weights_norm" => k -> Meta.Bool(false)
      case other => other
    }
    MadeUpGguf.withFile(changed, minimalTensors) { file =>
      val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
      assert(error.getMessage.contains("flint.expert_gating_func") && error.getMessage.contains("flint.expert_weights_norm"), error.getMessage)
    }

  test("flint names unused biases on head gains and on expert selection"):
    val extra = Seq(Tensor("blk.0.attn_q_norm.bias", Seq(HeadDim)), Tensor("blk.0.attn_k_norm.bias", Seq(HeadDim)),
      Tensor(s"blk.$LeadingDense.exp_probs_b.bias", Seq(Experts)))
    val log = new java.io.ByteArrayOutputStream
    Console.withErr(log)(DecoderLoad.loadDecoder(metadata(), fullTensors ++ extra))
    for t <- extra do assert(log.toString.contains(t.name), log.toString)

  test("flint refuses a router selection bias tensor"):
    val bias = Tensor(s"blk.$LeadingDense.ffn_exp_probs_b.bias", Seq(Experts))
    MadeUpGguf.withFile(metadata(), fullTensors :+ bias) { file =>
      val error = intercept[IllegalArgumentException] {
        Using.resource(CpuBackend())(cpu => Transformer(cpu, file, maxBatch = 4))
      }
      assert(error.getMessage.contains(bias.name), error.getMessage)
    }

  test("a backend without flint's expert routing refuses before placing any weight"):
    MadeUpGguf.withFile(metadata(), fullTensors) { file =>
      val placed = new java.util.concurrent.atomic.AtomicInteger
      val cpu = new CpuBackend:
        override def supportsExpertRouting(routing: ExpertRouting): Boolean = false
        override def weight(t: TensorInfo): Weight =
          placed.incrementAndGet()
          super.weight(t)
      try
        val config = ModelConfig.fromGguf(file)
        val error = intercept[IllegalArgumentException](Weights[cpu.type](cpu, file, config))
        assert(error.getMessage.contains("flint's expert routing"), error.getMessage)
        assertEquals(placed.get(), 0)
      finally cpu.close()
    }

  test("a leading dense block with a router or a dense block missing its width is refused"):
    val router = Tensor("blk.0.ffn_gate_inp.weight", Seq(Experts, Dim))
    MadeUpGguf.withFile(metadata(), fullTensors :+ router) { file =>
      val error = intercept[IllegalArgumentException] {
        Using.resource(CpuBackend())(cpu => Transformer(cpu, file, maxBatch = 4))
      }
      assert(error.getMessage.contains("blk.0.ffn_gate_inp.weight"), error.getMessage)
    }
    val noDense = fullTensors.map(t => if t.name == "blk.0.ffn_gate.weight" then t.copy(dims = Seq(Ffn - 4, Dim)) else t)
    MadeUpGguf.withFile(metadata(), noDense) { file =>
      val error = intercept[IllegalArgumentException] {
        Using.resource(CpuBackend())(cpu => Transformer(cpu, file, maxBatch = 4))
      }
      assert(error.getMessage.contains("blk.0.ffn_gate.weight"), error.getMessage)
    }

object FlintConfigSuite:
  val Layers       = 5
  val Dim          = 8
  val Ffn          = 24
  val Heads        = 2
  val KvHeads      = 1
  val HeadDim      = 4
  val Experts      = 4
  val Used         = 2
  val ExpertWidth  = 6
  val SharedWidth  = 8
  val SharedCount  = 2
  val LeadingDense = 2
  val Window       = 3
  val Context      = 64
  val Vocabulary   = 8
  val Eps          = 1e-6f
  val WindowPattern = Seq(false, false, true, true, false)
  val RopePattern   = Seq(false, true, true, false, true)

  val requiredKeys: Seq[String] = Seq(
    "flint.block_count", "flint.context_length", "flint.embedding_length", "flint.feed_forward_length",
    "flint.attention.head_count", "flint.attention.head_count_kv", "flint.rope.freq_base",
    "flint.attention.layer_norm_rms_epsilon", "flint.expert_count", "flint.expert_used_count",
    "flint.expert_gating_func", "flint.attention.key_length", "flint.attention.value_length",
    "flint.expert_feed_forward_length", "flint.expert_shared_feed_forward_length",
    "flint.leading_dense_block_count", "flint.expert_shared_count", "flint.expert_weights_norm",
    "flint.attention.sliding_window",
    "flint.attention.sliding_window_pattern", "flint.attention.rope_pattern",
  )

  def metadata(expertScale: Float = 1f): Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str("flint"),
    "flint.block_count" -> Meta.Num(Layers),
    "flint.context_length" -> Meta.Num(Context),
    "flint.embedding_length" -> Meta.Num(Dim),
    "flint.feed_forward_length" -> Meta.Num(Ffn),
    "flint.attention.head_count" -> Meta.Num(Heads),
    "flint.attention.head_count_kv" -> Meta.Num(KvHeads),
    "flint.rope.freq_base" -> Meta.Real(10000f),
    "flint.attention.layer_norm_rms_epsilon" -> Meta.Real(Eps),
    "flint.expert_count" -> Meta.Num(Experts),
    "flint.expert_used_count" -> Meta.Num(Used),
    "flint.expert_gating_func" -> Meta.Num(2),
    "flint.attention.key_length" -> Meta.Num(HeadDim),
    "flint.attention.value_length" -> Meta.Num(HeadDim),
    "flint.expert_feed_forward_length" -> Meta.Num(ExpertWidth),
    "flint.expert_shared_feed_forward_length" -> Meta.Num(SharedWidth),
    "flint.leading_dense_block_count" -> Meta.Num(LeadingDense),
    "flint.expert_shared_count" -> Meta.Num(SharedCount),
    "flint.expert_weights_norm" -> Meta.Bool(true),
    "flint.expert_weights_scale" -> Meta.Real(expertScale),
    "flint.attention.sliding_window" -> Meta.Num(Window),
    "flint.attention.sliding_window_pattern" -> Meta.Bools(WindowPattern),
    "flint.attention.rope_pattern" -> Meta.Bools(RopePattern),
  )

  private def minimalTensors: Seq[Tensor] =
    Tensor("token_embd.weight", Seq(Vocabulary, Dim)) +:
      (0 until Layers).map(l => Tensor(s"blk.$l.attn_norm.weight", Seq(Dim)))

  private def fullTensors: Seq[Tensor] =
    val shared = Seq(
      Tensor("token_embd.weight", Seq(Vocabulary, Dim)),
      Tensor("output_norm.weight", Seq(Dim)),
      Tensor("output.weight", Seq(Vocabulary, Dim)),
    )
    val layers = (0 until Layers).flatMap { l =>
      val attention = Seq(
        Tensor(s"blk.$l.attn_norm.weight", Seq(Dim)),
        Tensor(s"blk.$l.attn_q.weight", Seq(Heads * HeadDim, Dim)),
        Tensor(s"blk.$l.attn_k.weight", Seq(KvHeads * HeadDim, Dim)),
        Tensor(s"blk.$l.attn_v.weight", Seq(KvHeads * HeadDim, Dim)),
        Tensor(s"blk.$l.attn_q_norm.weight", Seq(HeadDim)),
        Tensor(s"blk.$l.attn_k_norm.weight", Seq(HeadDim)),
        Tensor(s"blk.$l.attn_sinks.weight", Seq(Heads)),
        Tensor(s"blk.$l.attn_output.weight", Seq(Dim, Heads * HeadDim)),
        Tensor(s"blk.$l.ffn_norm.weight", Seq(Dim)),
      )
      val feed = if l < LeadingDense then Seq(
        Tensor(s"blk.$l.ffn_gate.weight", Seq(Ffn, Dim)),
        Tensor(s"blk.$l.ffn_up.weight", Seq(Ffn, Dim)),
        Tensor(s"blk.$l.ffn_down.weight", Seq(Dim, Ffn)),
      ) else Seq(
        Tensor(s"blk.$l.ffn_gate_inp.weight", Seq(Experts, Dim)),
        Tensor(s"blk.$l.ffn_gate_exps.weight", Seq(Experts, ExpertWidth, Dim)),
        Tensor(s"blk.$l.ffn_up_exps.weight", Seq(Experts, ExpertWidth, Dim)),
        Tensor(s"blk.$l.ffn_down_exps.weight", Seq(Experts, Dim, ExpertWidth)),
        Tensor(s"blk.$l.ffn_gate_shexp.weight", Seq(SharedWidth, Dim)),
        Tensor(s"blk.$l.ffn_up_shexp.weight", Seq(SharedWidth, Dim)),
        Tensor(s"blk.$l.ffn_down_shexp.weight", Seq(Dim, SharedWidth)),
      )
      attention ++ feed
    }
    shared ++ layers
