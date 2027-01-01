package scallama.cuda

import scala.util.Using
import scallama.{CardSuite, ExpertFixture, Fixtures, MadeUpGguf, Qwen35MoeFixture}
import scallama.backend.CpuBackend
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.model.{DenseRequest, DeviceNeeds, Input, ModelConfig, Transformer}

/** Qwen3.5's layers with a mixture of experts, on a made-up small model (`Qwen35MoeFixture`). */
class Qwen35MoeSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private val prompt = Array.tabulate(150)(i => (i * 7 + i / 5) % Qwen35MoeFixture.Vocabulary)

  private def onProcessor[A](file: GgufFile)(run: Transformer => A): A =
    Using.resource(CpuBackend())(cpu => run(Transformer(cpu, file, maxBatch = 64)))
  private def after(model: Transformer, tokens: Array[Int]*): Seq[Array[Float]] =
    Using.resource(model.newSession(256))(session => tokens.map(part => session.eval(Input.tokens(part)).clone()))
  private def bits(logits: Array[Float]) = logits.map(java.lang.Float.floatToRawIntBits).toSeq

  test("the processor's logits are those of an independent FP64 pass"):
    // tools/reference/logits.py on this file, with the first twenty tokens of the prompt.
    val expected = Seq(-0.24225, 0.01025, 0.04835, 1.77101, 0.95235, 0.94868, -2.70622, 0.21895, 0.13761, 0.03231, -0.0038,
      0.81897, -1.05386, -0.14984, 0.27235, 0.36956, 1.6003, 1.65711, 2.01622, 0.03199, 0.57888, 1.19824, -0.40042, 0.7301,
      1.0519, 0.69275, 0.09165, 0.15623, 1.49311, 0.61942, -1.5142, -1.39157)
    Qwen35MoeFixture().withFile { file =>
      val found = onProcessor(file)(after(_, prompt.take(20))).head
      for (value, i) <- expected.zipWithIndex do assertEqualsDouble(found(i).toDouble, value, 3e-5, clues(i, found.toSeq))
    }

  test("a prediction layer behind the model's own is no layer of it"):
    val logits = for prediction <- Seq(true, false) yield Qwen35MoeFixture(prediction = prediction).withFile { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals((config.layers, config.recurrent.toSeq), (4, Seq(true, true, true, false)))
      bits(onProcessor(file)(after(_, prompt.take(20))).head)
    }
    assertEquals(logits.head, logits.last)

  test("products of one input stored as one tensor give the logits of a file that has them apart"):
    val logits = for merged <- Seq(true, false) yield Qwen35MoeFixture(merged = merged).withFile { file =>
      assertEquals(file.storedTensors.contains("blk.0.attn_qkv_gate.weight"), merged)
      bits(onProcessor(file)(after(_, prompt.take(20))).head)
    }
    assertEquals(logits.head, logits.last)

  test("the shared expert sizes the feed-forward scratch where no layer has a dense block"):
    Qwen35MoeFixture().withFile { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals((config.ffnDim, config.sharedExpertWidth), (Qwen35MoeFixture.SharedWidth, Some(Qwen35MoeFixture.SharedWidth)))
      def scratch(c: ModelConfig) = DeviceNeeds(file, None, c, 64, 256, _.toLong).scratch
      // Its gate and up products, and beside its output that of the routed experts.
      assertEquals(scratch(config) - scratch(config.copy(sharedExpertWidth = None)), 4L * 64 * (2 * config.ffnDim + config.dim))
    }

  test("a file with a shared expert and no width for it is refused, not run without it"):
    val fixture = Qwen35MoeFixture()
    val nameless = fixture.metadata.filterNot((key, _) => key.endsWith("expert_shared_feed_forward_length")).map:
      case ("qwen35moe.feed_forward_length", _) => "qwen35moe.feed_forward_length" -> MadeUpGguf.Meta.Num(Qwen35MoeFixture.Dim)
      case entry => entry
    MadeUpGguf.withFile(nameless, fixture.tensors) { file =>
      val refusal = intercept[IllegalArgumentException](onProcessor(file)(_ => ()))
      assert(refusal.getMessage.contains("qwen35moe.expert_shared_feed_forward_length"), refusal.getMessage)
    }

  /** The fixture's file with the matrices called `name` of all layers made anew as NVFP4, as `write` puts one into it. */
  private def packed[A](name: String)(write: TensorInfo => Seq[MadeUpGguf.Tensor])(run: GgufFile => A): A =
    val fixture = Qwen35MoeFixture()
    MadeUpGguf.withFile(fixture.metadata, fixture.tensors.flatMap { t =>
      if t.name.endsWith(s".$name.weight") then write(ExpertFixture.quantized(t.name, IArray.from(t.dims), GgmlType.NVFP4, t.name.hashCode)) else Seq(t)
    })(run)

  test("the shared expert's gate in NVFP4 is multiplied by the factor beside it"):
    // A published Qwen4 file (FedericoFB/Qwen4-35B-A3B-NVFP4-GGUF) stores its gates so.
    def logits(write: TensorInfo => Seq[MadeUpGguf.Tensor]) = packed("ffn_gate_inp_shexp")(write)(file => onProcessor(file)(after(_, prompt.take(20))).head)
    val error = Fixtures.relativeError(logits(ExpertFixture.stored), logits(t => Seq(MadeUpGguf.Tensor(t.name, t.shape.toSeq, f32 = Dequant.all(t).toSeq))))
    assert(error < 1e-5, clues(error))

  test("a factor beside a matrix that is not NVFP4 is refused, not left out"):
    // Another (Hugme06/Qwen4-35B-A3B-NVFP4-GGUF, its "Fast" files) has a factor for each of its Q2_K experts.
    val name = "blk.0.ffn_up_exps"
    val factors = MadeUpGguf.Tensor(s"$name.scale", Seq(Qwen35MoeFixture.Experts), f32 = Seq.fill(Qwen35MoeFixture.Experts)(3e-4f))
    val fixture = Qwen35MoeFixture()
    MadeUpGguf.withFile(fixture.metadata, fixture.tensors :+ factors) { file =>
      val refusal = intercept[IllegalArgumentException](onProcessor(file)(_ => ())).getMessage
      assert(refusal.contains(s"$name.scale") && refusal.contains("Q4_K"), refusal)
    }

  test("the experts' formats choose 16-bit inputs, and those of a prediction layer that is not run do not"):
    def wide(fixture: Qwen35MoeFixture) = fixture.withFile { file =>
      val request = DenseRequest(file, ModelConfig.fromGguf(file), 64, 256, 1)
      DenseEntries(request, packed = false, None, gather = false, None).wideExperts
    }
    // The prediction layer's experts are Q4_0, which has no 16-bit expert reader.
    val choices = for down <- Seq(GgmlType.Q6_K, GgmlType.Q4_0); prediction <- Seq(true, false) yield wide(Qwen35MoeFixture(down, prediction))
    assertEquals(choices, Seq(true, true, false, false))

  /** The bytes of a slot of the expert pool. */
  private def slot(down: GgmlType) = 2 * GgmlType.Q4_K.byteSize(256 * 256) + down.byteSize(256 * 256)

  private def onCard[A](file: GgufFile, exact: Boolean, down: GgmlType = GgmlType.Q6_K, slots: Option[Int] = None, by: Option[String] = None)(run: (Transformer, CudaBackend) => A): A =
    val request = DenseRequest(file, ModelConfig.fromGguf(file), 64, 256, 1)
    Using.resource(CudaBackend(exact = exact, dense = Some(request), expertCacheBytes = slots.map(_ * slot(down)), expertsBy = by)) { gpu =>
      val model = Transformer(gpu, file, maxBatch = 64)
      gpu.prefetch(0L)
      run(model, gpu)
    }

  // Of 32 experts, twelve slots hold three a layer: with two for a row, a prompt misses some.
  for
    down               <- Seq(GgmlType.Q6_K, GgmlType.Q5_K)
    (exact, slots, by) <- Seq((true, None, None), (true, Some(12), None), (false, None, None), (false, Some(12), None), (false, Some(12), Some("float")), (false, Some(12), Some("upload")))
  do
    test(s"the card's logits are the processor's with $down down matrices, exact=$exact slots=$slots experts=$by"):
      assume(Fixtures.hasCuda, "requires CUDA")
      Qwen35MoeFixture(down).withFile { file =>
        val parts    = Seq(prompt.take(130), prompt.slice(130, 135), Array(prompt(135)))
        val expected = onProcessor(file)(after(_, parts*))
        onCard(file, exact, down, slots, by) { (model, gpu) =>
          val errors = after(model, parts*).zip(expected).map(Fixtures.relativeError)
          println(s"qwen35moe $down exact=$exact slots=$slots experts=$by relative errors $errors cache ${gpu.expertCache}")
          assert(gpu.setup.kernels.wideExperts != exact, "fast products of the family take 16-bit inputs")
          // A pass of 64 rows may take the fixture's F32 matrices through float16 products: 1.9e-3 on an
          // RTX A4000, where row products gave 1.5e-4. With 8-bit inputs to the experts it was up to 4.0e-2.
          // Exact is 1.5e-5 on the software card, which rounds each product before it is added.
          assert(errors.forall(_ < (if exact then 3e-5 else 5e-3)), clues(errors, gpu.expertCache))
        }
      }

  for slots <- Seq(None, Some(12)) do
    test(s"requests of one pass, and one taken back to its snapshot, read on as alone, slots=$slots"):
      assume(Fixtures.hasCuda, "requires CUDA")
      Qwen35MoeFixture().withFile { file =>
        onCard(file, exact = true, slots = slots) { (model, _) =>
          val texts  = Seq(prompt.take(30), prompt.slice(30, 41), prompt.slice(41, 60))
          val alone  = texts.map(after(model, _).head)
          val shared = model.evalTogether(texts.map(text => model.newSession(256) -> Input.tokens(text)))
          for (found, expected) <- shared.zip(alone) do assert(Fixtures.relativeError(found, expected) < 1e-6)
          val session = model.newSession(256)
          session.eval(Input.tokens(texts.head.take(20))): Unit
          session.mark()
          session.eval(Input.tokens(texts(1))): Unit
          assertEquals(session.truncate(20), 20)
          assert(Fixtures.relativeError(session.eval(Input.tokens(texts.head.drop(20))), alone.head) < 1e-6)
        }
      }
