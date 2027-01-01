package scallama.cuda

import scallama.{CardSuite, Fixtures, Lfm2MoeFixture}
import scallama.backend.{CpuBackend, ExpertCacheUse, HostMemory}
import scallama.gguf.GgufFile
import scallama.model.{DenseRequest, Input, ModelConfig, Transformer}
import scala.concurrent.duration.*
import scala.util.Using

/** LFM2.5 with all experts on the card, and with misses served by the processor or uploads. */
class Lfm2MoeSuite extends CardSuite:
  import Lfm2MoeFixture.*

  override val cardLimit = 5.minutes
  private val prompt = Array.tabulate(136)(i => (i * 7 + i / 5) % Vocabulary)
  private val parts = Seq(prompt.take(130), prompt.slice(130, 135), Array(prompt(135)))
  private val total = Experts * (Layers - DenseLayers)

  private def request(file: GgufFile) = DenseRequest(file, ModelConfig.fromGguf(file), 64, Context, 1)

  test("the fast products of LFM2.5 take 16-bit inputs with float or quantized dense blocks"):
    for packed <- Seq(false, true) do
      Lfm2MoeFixture(packedDense = packed).withFile { file =>
        val entries = DenseEntries(request(file), packed = false, None, gather = false, None)
        assert(entries.wideExperts && entries.extendedWide, clues(packed))
      }

  private def after(model: Transformer): Seq[Array[Float]] =
    Using.resource(model.newSession(Context))(session => parts.map(tokens => session.eval(Input.tokens(tokens)).clone()))

  private def placement(use: ExpertCacheUse, slots: Option[Int], by: Option[String], exact: Boolean): Unit =
    assertEquals(use.totalBytes, total * ExpertBytes)
    assertEquals(use.cachedBytes, slots.getOrElse(total) * ExpertBytes)
    if slots.isEmpty then
      assertEquals(use.loaded, total.toLong)
      assertEquals(use.chosen > 0, !by.contains("host"), clues(use))
      assertEquals(use.cpuUses + use.streamedUses + use.staged, 0L)
    else if by.contains("upload") then
      // This pool fills by use. The first batch overflows it onto the stage.
      assert(use.loaded > 0 && use.staged > 0 && use.uploadedBytes > use.cachedBytes, clues(use))
      assertEquals(use.cpuUses, 0L)
    else
      assertEquals(use.splitUses, prompt.length.toLong * Used * (Layers - DenseLayers))
      assert(use.cpuUses + use.streamedUses > 0, clues(use))
      if by.contains("float") then assert(use.cpuUses > 0 && use.residentUses > 0, clues(use))
      if exact then
        assertEquals(use.cpuUses, 0L)
        assert(use.streamedUses > 0 && use.loaded > 0 && use.uploadedBytes > 0, clues(use))

  test("an exact partial pool reuses both winners in both layers on the next request"):
    assume(Fixtures.hasCuda, "requires CUDA")
    Lfm2MoeFixture().withFile { file =>
      Using.resource(CudaBackend(exact = true, dense = Some(request(file)), expertCacheBytes = Some(6 * ExpertBytes))) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 64)
        gpu.prefetch(0L)
        gpu.servingReady()
        def one() = Using.resource(model.newSession(Context))(_.eval(Input.tokens(Array(7))).toList)
        val expected = one()
        val before = gpu.expertCache.get
        val winners = Used.toLong * (Layers - DenseLayers)
        assertEquals(before.streamedUses, winners)
        assertEquals(one(), expected)
        val after = gpu.expertCache.get
        assertEquals(after.residentUses - before.residentUses, winners)
        assertEquals(after.uploadedBytes, before.uploadedBytes)
      }
    }

  // Six of the sixteen slots leave room for only three experts per layer on average.
  for
    (exact, slots, by) <- Seq((true, None, None), (true, Some(6), None), (false, None, None),
      (false, Some(6), None), (false, Some(6), Some("float")), (false, Some(6), Some("upload")),
      (true, None, Some("host")), (false, None, Some("host")))
    pin <- if by.contains("float") then Seq(false, true) else Seq(false)
  do
    test(s"the card's logits match the processor's, exact=$exact slots=$slots experts=$by pinned=$pin"):
      assume(Fixtures.hasCuda, "requires CUDA")
      if pin then
        assume(Fixtures.ownDeviceMemory, "a card with shared memory does not pin experts")
        assume(HostMemory.besidesCache.zip(HostMemory.total).exists((now, all) => now > all / 8 + (1L << 30)), "needs host memory to pin")
      Lfm2MoeFixture().withFile { file =>
        val expected = Using.resource(CpuBackend())(cpu => after(Transformer(cpu, file, maxBatch = 64)))
        Using.resource(CudaBackend(exact = exact, dense = Some(request(file)), expertCacheBytes = slots.map(_ * ExpertBytes),
          expertsBy = by, expertFiles = Option.when(pin)(file).toSeq)) { gpu =>
          val model = Transformer(gpu, file, maxBatch = 64)
          val sets = gpu.setup.expertStore.fresh
          assertEquals(sets.size, Layers - DenseLayers)
          assertEquals(gpu.setup.kernels.wideExperts, !exact)
          gpu.prefetch(0L)
          if slots.isEmpty then assertEquals(gpu.expertCache.get.loaded, total.toLong)
          gpu.servingReady()
          if pin then
            val limit = 20.seconds.fromNow
            while !sets.forall(_.isPinned) && limit.hasTimeLeft() do Thread.sleep(5)
          for set <- sets do
            assertEquals(set.isPinned, pin)
            assertEquals(set.onHost.choice.map(_.toList), Some(SelectionBias.toList))
          val errors = after(model).zip(expected).map(Fixtures.relativeError)
          assertEquals(errors.size, parts.size)
          assert(errors.forall(_ < (if exact then 1e-5 else 1e-2)), clues(errors, gpu.expertCache))
          placement(gpu.expertCache.get, slots, by, exact)
        }
      }
