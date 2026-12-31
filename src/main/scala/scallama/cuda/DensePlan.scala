package scallama.cuda

import scallama.HeapRestart
import scallama.backend.KvCacheType
import scallama.cpu.{DenseLayout, DenseWeights}
import scallama.model.DenseRequest

private[cuda] object DensePlan:
  type Boundary = DenseBudget.Pick[DenseSize]
  final case class Selection(chosen: Boundary, context: Int, alone: Boundary,
      boundaryChoice: Option[DenseBoundary.Choice], serial: Option[Boundary])

/** The target and each proposed draft must try the same batch sizes, host formats and routes. */
private[cuda] final class DensePlan(val arena: DeviceMemory, val kernels: Kernels, val stable: Boolean,
    val format: KvCacheType, autoKv: Boolean, val deviceKey: String, val reporting: Boolean = false):
  import DenseBudget.{Pick, Split}
  import DensePlan.{Boundary, Selection}

  val exact = kernels.exact
  def hosts: Seq[KvCacheType] = DenseBudget.hostFormats(format, autoKv, HeapRestart.restarted)
  def route(request: DenseRequest): Option[Boolean] =
    if DenseRecurrent.enabled(request.config) then
      require(!request.route.contains(true), "SCALLAMA_DENSE_BATCH=stream cannot stage recurrent layers. Use SCALLAMA_DENSE_BATCH=cpu.")
      Some(false)
    else request.overrides.effective(exact, stable)
  def routes(request: DenseRequest): Seq[Boolean] = route(request).fold(Seq(true, false))(Seq(_))

  def sizes(request: DenseRequest, host: KvCacheType, room: DenseBudget.HostRoom, device: KvCacheType = format): Seq[DenseSize] =
    DenseBudget.batches(request.batch, request.config.causal, request.imageRows).map { batch =>
      DenseSize(request.copy(batch = batch), kernels, arena, exact, device, host, room)
    }

  private def onHost(size: DenseSize, result: Either[String, Split]): Either[String, Split] =
    result.flatMap(split => size.fitsHost(split).map(_ => split))

  def best(sizes: Seq[DenseSize], free: Long, stream: Option[Boolean]): Either[String, Pick[DenseSize]] =
    DenseBudget.best(sizes.map(s => s -> onHost(s, s.choose(free, stream))))

  /** Report the last refusal, after trying every batch in route order. A heap restart
    * takes precedence over dropping a draft that would displace the target cache.
    */
  private def boundaries(request: DenseRequest, sizes: Seq[DenseSize], free: Long): Seq[Pick[DenseSize]] =
    val attempts = routes(request).map(stream => sizes.map(s => s -> s.choose(free, Some(stream))))
    val all = attempts.flatten
    lastRefusal(all.map(_._2)).foreach(why => throw scallama.DenseLoading.Capacity(CudaError(why)))
    val choices = attempts.map(group => DenseBudget.best(group.map((size, result) => size -> onHost(size, result))))
    lastRefusal(choices).foreach { message =>
      DenseBudget.demandHeap(attempts)
      val why = DenseHostShortage(message)
      if request.hostDraft && all.exists((s, p) => p.exists(x => s.fitsHost(x, withProposer = false).isRight)) then
        throw scallama.LoadParts.WithoutPartner(IllegalArgumentException(s"The host proposer would displace the target KV. ${why.getMessage}"))
      throw why
    }
    choices.flatMap(_.toOption)

  private def lastRefusal(results: Seq[Either[String, ?]]): Option[String] =
    if results.exists(_.isRight) then None else results.last.left.toOption

  private def compare(request: DenseRequest, host: KvCacheType, staged: Boundary, plain: Boundary): DenseBoundary.Choice =
    val Pick(a, x) = staged
    val Pick(b, y) = plain
    val identity = Seq(x.count, a.batch, y.count, b.batch, format, host, exact, stable, request.positions, request.slots,
      request.draft.flatMap(_.mappedIdentity), request.hostDraft, request.draft.map(_ => request.draftLimit), request.overlap, sys.env.get("SCALLAMA_DENSE_LAYOUT"),
      DenseLayout.Room(b.available(y, request.positions), b.hostNeed(y, request.positions)).fits(DenseWeights.bytes(b.matrices.take(y.count).flatten)),
      DenseLayout.Room(a.available(x, request.positions), a.hostNeed(x, request.positions)).fits(DenseWeights.bytes(a.matrices.take(x.count).flatten))).mkString("|")
    DenseBoundary(request.file, identity, deviceKey, demand = false)

  def select(host: KvCacheType, request: DenseRequest, memory: DenseBudget.Snapshot, aloneFormat: KvCacheType): Selection =
    val batches = sizes(request, host, memory.host)
    val legal = boundaries(request, batches, memory.free)
    val linked = legal.find(_.split.stage > 0)
    val serial = legal.find(_.split.stage == 0)
    val comparison = for
      staged <- linked
      plain <- serial if staged.split.count > plain.split.count && request.overlap.isEmpty
    yield Comparison(compare(request, host, staged, plain), staged, plain)
    val default = linked.filter(_ => request.overlap.contains(true)).getOrElse(legal.minBy(_.split))
    val chosen = comparison.fold(default)(_.selected)
    val alone = if !request.splitPrediction && (request.draft.isEmpty || request.hostDraft) then chosen else
      val plain = if request.splitPrediction then request.copy(predictionMode = DenseRequest.Prediction.Off) else request.unpaired
      val unpaired = sizes(plain, host, memory.host, aloneFormat)
      DenseBudget.best(unpaired.map(s => s -> s.choose(memory.free, route(request)))).getOrElse(chosen)
    val context = request.servingContext(chosen.size.context(chosen.split, memory.free))
    Selection(chosen, context, alone, comparison.map(_.choice), serial)

  private final case class Comparison(choice: DenseBoundary.Choice, staged: Boundary, plain: Boundary):
    def selected: Boundary = if choice.stage then staged else plain
