package scallama.cuda

import scallama.{CardSuite, Fixtures, LoadParts, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, decoderMetadata, denseDecoder}
import scallama.backend.{CpuBackend, KvCacheType}
import scallama.gguf.GgufFile
import scallama.model.{DenseRequest, ModelConfig, ModelStore}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Two models on one card share its kernels, which are compiled with one soft cap: a
  * proposer is priced on a backend of its own cap, and is not admitted beside a target that
  * caps otherwise.
  */
class SoftCapPartnerSuite extends CardSuite:
  override val cardLimit: Duration = Duration(10, "min")

  test("encoder setup rejects a decoder cap before opening the driver"):
    interceptMessage[IllegalArgumentException]("requirement failed: an encoder cannot cap decoder attention scores")(CudaBackend(encoderOnly = true, scoreCap = Some(50f)))
    assertEquals(KernelCache.decoderKey("profile", None), "profile")
    assertNotEquals(KernelCache.decoderKey("profile", Some(50f)), KernelCache.decoderKey("profile", Some(30f)))

  private def withGemma2(check: GgufFile => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    val location = ModelStore.resolve("gemma2:2b")
    assume(location.isRight, "needs gemma2:2b in a local store")
    location.foreach(path => Using.resource(GgufFile.open(path))(check))

  test("a backend says which cap it attends with: any on the processor, its kernels' on a card"):
    assert(CpuBackend().capsScoresAt(Some(50f)) && CpuBackend().capsScoresAt(None))
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend()) { plain => assert(plain.capsScoresAt(None) && !plain.capsScoresAt(Some(50f))) }
    Using.resource(CudaBackend(scoreCap = Some(50f))) { capped =>
      assert(capped.capsScoresAt(Some(50f)) && !capped.capsScoresAt(None) && !capped.capsScoresAt(Some(30f)))
    }

  test("the step of a Gemma 2 proposer is priced on a backend with its cap"):
    withGemma2 { file =>
      assertEquals(ModelConfig.fromGguf(file).attentionSoftCap, Some(50f))
      val nanos = DraftPlacement.draftStep(0, exact = false, stable = false, KvCacheType.Native, gemmMinBatch = 9)(file, 8).value
      assert(nanos > 0 && nanos.isFinite, clues(nanos))
    }

  test("split draft admission excludes CUDA when the attention caps differ"):
    assume(Fixtures.hasCuda, "needs CUDA")
    val metadata = decoderMetadata("gemma2", 64, 2)
    val baseTensors = denseDecoder(64)
    val tensors = baseTensors ++ baseTensors.filter(_.name.startsWith("blk.0.")).map { t =>
      t.copy(name = t.name.replace("blk.0.", "blk.1."))
    }
    MadeUpGguf.withFile(metadata, tensors) { target =>
      MadeUpGguf.withFile(metadata :+ ("gemma2.attn_logit_softcapping" -> Meta.Real(50f)), tensors) { capped =>
        val request = DenseRequest(target, ModelConfig.fromGguf(target), batch = 4, positions = 8, slots = 1,
          overrides = DenseRequest.Overrides(forced = Some(1), batches = Some(DenseRequest.Route.CPU)),
          drafting = DenseRequest.Drafting(DenseRequest.Proposer.Compare(reusePlain = false)))
        Using.resource(Driver()) { driver =>
          val arena = DeviceMemory(driver)
          try
            val kernels = Kernels(driver, exact = true, kept = FileStore.byDefault, arena = arena,
              workspace = Some(DenseWorkspace(arena, blas = false)))
            try
              val free = arena.admissionMemory.free
              val room = DenseBudget.hostSnapshot
              def choose(draft: GgufFile): DraftPlacement.Choice =
                val plan = DensePlan(arena, kernels, stable = false, format = KvCacheType.Native,
                  autoKv = false, deviceKey = "soft-cap admission test")
                DraftPlacement(request.copy(draft = Some(draft)), plan, DenseBudget.Snapshot(free, room)).get

              assert(choose(target).comparingRival)
              val choice = choose(capped)
              assertEquals(choice.side, DraftPlacement.Side.CPU)
              assert(!choice.comparingRival)
            finally kernels.unload()
          finally arena.release()
        }
      }
    }

  test("a draft model that caps its scores is refused beside a target that does not, before it loads"):
    withGemma2 { file =>
      Using.resource(CudaBackend()) { plain =>
        val refusal = intercept[IllegalArgumentException](LoadParts.draft(plain, file, 64, 8))
        assert(refusal.getMessage.contains("soft-caps its attention scores at 50.0"), refusal.getMessage)
      }
    }
