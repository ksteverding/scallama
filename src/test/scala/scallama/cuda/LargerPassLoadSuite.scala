package scallama.cuda

import java.lang.reflect.{InvocationTargetException, Proxy}
import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.*
import scala.util.{Try, Using}
import scallama.{CardSuite, Engine, EngineOptions, Fixtures, PairedDecoder, Speculation, withValue}
import scallama.backend.{Backend, Footprint, KvCacheType}
import scallama.gguf.GgufFile
import scallama.model.ModelStore

/** The memory choice behind passes of 2,048 rows (`LoadParts.passRows`) against loads of real models, with the
  * image encoder and the assistant they come with: with the least free memory that takes such passes,
  * every expert still fits. The load ends before an expert is on the card, so a card of 16 GB can hold it.
  */
class LargerPassLoadSuite extends CardSuite:
  override val cardLimit = 5.minutes

  private object Loaded extends RuntimeException("everything but the experts is loaded")

  /** Whether the experts fitted, and what was left of `ExpertCache.Spare` when they were asked to. */
  private final case class Fitted(fits: Boolean, spareLeft: Long)

  /** For each time the rows were chosen, whether the experts then fitted and what was left of the
    * margin. A load whose assistant has no room begins again without it.
    */
  private def fitted(name: String, options: EngineOptions): Seq[Fitted] =
    val budget = DeviceBudget()
    val fits   = ArrayBuffer.empty[Fitted]
    var limit  = 0L
    var reserved = 0L
    def edge(gpu: CudaBackend): Backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val arguments = Option(args).toSeq.flatten
      def invoke() =
        try method.invoke(gpu, arguments*)
        catch case wrapped: InvocationTargetException => throw wrapped.getCause
      (method.getName, arguments) match
        case ("spares", Seq(bytes: java.lang.Long)) =>
          budget.leave(bytes + Footprint.ScratchReserve + ExpertCache.Spare)
          limit = budget.used + bytes + Footprint.ScratchReserve + ExpertCache.Spare
          reserved = 0L
          assert(gpu.spares(bytes))
          java.lang.Boolean.TRUE
        case ("reserve", Seq(bytes: java.lang.Long, _: java.lang.Long)) =>
          reserved += bytes
          invoke()
        case ("reserve", Seq(bytes: java.lang.Long)) =>
          reserved += bytes
          invoke()
        case ("prefetchAtLoad", Seq(more: java.lang.Long)) =>
          val fitsHere = gpu.holdsExperts(more)
          val payload = gpu.setup.expertStore.fresh.map(s => s.slotBytes * s.count).sum
          val free = limit - budget.used + gpu.setup.decodedWeights.heldBytes
          fits += Fitted(fitsHere, free - reserved - more - payload - Footprint.ScratchReserve)
          throw Loaded
        case _ => invoke()
    ).asInstanceOf[Backend]
    def backend() = edge(CudaBackend.arenaDriver.withValue(budget.on(_))(CudaBackend(exact = options.exact, kvCacheType = options.kvCacheType)))
    val draft = Option.when(Speculation.choosesPaired(options, false))(name).flatMap(PairedDecoder.usable)
    val files = GgufFile.open(ModelStore.resolve(name).toOption.get)
    val ended = Try(Using.resource(Engine(name, files, _ => draft.map(GgufFile.open), ModelStore.projector(name).map(GgufFile.open), options, Some(backend)))(_ => ()))
    assert(ended.failed.toOption.exists(_ eq Loaded), clues(ended))
    fits.toSeq

  private def check(name: String, what: String, options: EngineOptions): Unit =
    test(s"with the least memory that takes the larger pass, every expert of $name still fits$what") {
      assume(Fixtures.hasCuda && ModelStore.resolve(name).isRight, s"requires CUDA and $name")
      val fits = fitted(name, options)
      assert(fits.nonEmpty && fits.forall(_.fits), clues(fits))
      val floor = 64L << 20
      assert(fits.forall(_.spareLeft >= floor), clues(fits.map(f => f"${f.fits}, ${f.spareLeft >> 20} MiB of Spare left")))
    }

  for name <- Seq("gemma4:26b", "qwen4:latest", "qwen3:30b", "gpt-oss:20b") do
    check(name, "", EngineOptions(contextSize = 8192, assistantAsComes = true))
    check(name, ", exact", EngineOptions(contextSize = 8192, exact = true))
  check("gemma4:26b", " beside a longer 8-bit cache", EngineOptions(contextSize = 16384, kvCacheType = KvCacheType.Q8, assistantAsComes = true))
  check("gemma4:26b", " beside four slots of an 8-bit cache", EngineOptions(contextSize = 8192, parallel = 4, kvCacheType = KvCacheType.Q8, assistantAsComes = true))
  check("qwen4:latest", " beside its prediction layer", EngineOptions(contextSize = 8192, assistantModel = Some("auto")))
