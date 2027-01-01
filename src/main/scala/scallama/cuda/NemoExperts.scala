package scallama.cuda

import scallama.Sizes
import scallama.backend.{ExpertGating, ExpertRouting, NemoOps, RouterBiasSpace, Routes, Routing}
import Kernels.{blocks, MaxGridY, PairInputs, Warp}

/** The router and the latent projection use the same saved read. Only latent rows enter the
  * two expert products. Even when the processor serves some of a row's experts, one ordered
  * sum on the card comes before the routed RMS norm and expansion.
  */
private[cuda] final class NemoExperts(kernels: Kernels, memory: DeviceMemory, store: ExpertCache, isBatch: Int => Boolean, way: Option[ExpertWay]):
  private val driver = kernels.driver
  private val module = kernels.load("nemo_experts.cu")
  private val normalize = module.kernel("nemo_shares")
  private lazy val logitRoute = module.kernel("nemo_route_logit")
  private val squared = module.kernel("nemo_relu_squared")
  private val choices = memory.scratch()
  private val permutation = memory.scratch()
  private val inputs = memory.scratch()
  private val groups = memory.scratch()
  private val hidden = memory.scratch()
  private val results = memory.scratch()

  def squaredRelu(values: DevPtr, count: Int): Unit =
    if count > 0 then squared.launch(blocks(count, 256), 1, 256)(values, count)

  /** Scores are raw router logits. Bias affects selection alone. */
  def route(scores: DevPtr, bias: DevPtr, ids: DevPtr, shares: DevPtr, rows: Int, count: Int, used: Int,
      biasSpace: RouterBiasSpace = RouterBiasSpace.Score): Unit =
    require(rows > 0 && rows <= MaxGridY && bias != DevPtr.Null)
    require(used > 0 && used <= count && count <= ExpertRouting.MostExperts && used <= ExpertRouting.MostUsed)
    val threads = blocks(count, Warp) * Warp
    biasSpace match
      case RouterBiasSpace.Logit => logitRoute.launch(1, rows, threads)(scores, shares, ids, count, used, bias)
      case RouterBiasSpace.Score =>
        kernels.sigmoidRoute.launch(1, rows, threads)(scores, DevPtr.Null, DevPtr.Null, shares, ids, count, used, DevPtr.Null, 0, 1f, bias)
        normalize.launch(blocks(rows, 128), 1, 128)(shares, rows, used)

  def ungated(x: DevPtr, scores: DevPtr, n: Int, set: DevExperts, bias: DevPtr, used: Int, routing: ExpertRouting, out: DevPtr): Unit =
    require(set.ungated && set.used == used)
    require(routing.gating == ExpertGating.Sigmoid && routing.normalize && routing.scale == 3.16f, s"unsupported NemoChonk routing $routing")
    // Bound scratch by the same number of expert slots as the sliced expert products.
    val step = ExpertTiles.SliceSlots / used
    for first <- 0 until n by step do
      val rows = step.min(n - first)
      val at = first.toLong * set.dim
      val batch = Batch(set, x.floats(at), rows)
      batch.run(scores.floats(first.toLong * set.count), bias, routing, out.floats(at))

  /** Take the operands before looking up any expert addresses. The workspace may reclaim lent
    * expert slots for any of them, even if all experts fitted at first.
    */
  final class Batch(set: DevExperts, x: DevPtr, rows: Int):
    import set.{dim, used}
    private val slots = Math.multiplyExact(rows, used)
    val shares = choices(ExpertRouter.ChoiceBytes * slots)
    private val ids = ExpertRouter.idsAt(shares, slots)
    private val places = permutation(8L * slots)
    private val rowOf = places + slots * 4L
    private val desc = groups((GroupedSlots.Group.Bytes + 8L) * slots)
    private val gathered = inputs(slots * 4L * dim)
    private val h = hidden(slots * 4L * set.hidden)
    private val y = results(slots * 4L * dim)
    private val pairs = ExpertTiles.pairs(set)
    private lazy val inverse = new Array[Int](slots)

    private def fetch(from: DevPtr, to: Array[Int] | Array[Float]): Unit =
      driver.decides()
      if store.partial then store.read(from, to) else driver.download(from, to)

    private def read(): Routes =
      val both = new Array[Int](Sizes.elements(slots, 2))
      fetch(shares, both)
      Routes(both.drop(slots), Array.tabulate(slots)(i => java.lang.Float.intBitsToFloat(both(i))))

    private def select(scores: DevPtr, bias: DevPtr, policy: ExpertRouting): Routes =
      val raw = new Array[Float](Sizes.elements(rows, set.count))
      val pick = new Array[Float](set.count)
      fetch(scores, raw)
      fetch(bias, pick)
      Routing.select(raw, rows, set.count, used, policy, Some(IArray.unsafeFromArray(pick)), NemoOps.leastSum(policy.biasSpace))

    def run(scores: DevPtr, bias: DevPtr, policy: ExpertRouting, out: DevPtr): Unit =
      if way.contains(ExpertWay.Host) then
        val picks = select(scores, bias, policy)
        driver.upload(shares, picks.weights, slots)
        placed(picks, out)
      else
        route(scores, bias, ids, shares, rows, set.count, used, policy.biasSpace)
        val table = if pairs && way.isEmpty then store.table(set) else None
        table match
          case Some(at) =>
            // One descriptor per pair, with room for one short group per expert.
            val count = slots.min(set.count + slots / PairInputs + 1)
            val ordered = desc + count * GroupedSlots.Group.Bytes
            kernels.expertTiles.launch(set.count, 1, 256)(ids, at, desc, ordered, rowOf, places, slots, used, PairInputs, slots)
            paired(slots, count, y)
            mix(out)
            store.taken(slots, partial = store.partial)
          case None => placed(read(), out)

    private def placed(picks: Routes, out: DevPtr): Unit =
      store.placement(set) match
        case Some(hybrid: store.Hybrid) =>
          val tier = hybrid.tier
          tier.observe(set, picks.experts, rows)
          ExpertLending.settled:
            val misses = tier.missing(set, picks.experts)
            val division = tier.divide(set, picks, rows, misses, isBatch(rows))(store.admit(set, _, _))
            tier.holding(set, division.coming):
              val active = division.processor.fold(picks.experts.indices.toArray)(_.resident)
              def card(): Unit =
                val (here, late) = if division.coming.isEmpty then (active, Array.emptyIntArray)
                  else active.partition(i => tier.address(set, picks.experts(i)).isDefined)
                def run(indices: Array[Int], offset: Int): Unit =
                  group(picks, indices, offset)(hybrid.addresses(set, _, ahead = isBatch(rows)))
                tier.land(set, division.coming)(run(here, 0), run(late, here.length))(store.bring)
              division.processor match
                case None => card()
                case Some(split) =>
                  val input = new Array[Float](Math.multiplyExact(rows, dim))
                  fetch(x, input)
                  host(split.cold, tier.products(set, split, input)(card()))
              val cold = slots - active.length
              store.served(slots - misses, cold, misses - cold)
        case _ => ExpertLending.settled:
          group(picks, picks.experts.indices.toArray, 0)(store.locate(set, _, replacing = !isBatch(rows)))
      finish(out)

    /** Resident expert slots, then uploads, then host products occupy disjoint rows of y. Only
      * the inverse permutation and y survive from one group to the next.
      */
    def group(picks: Routes, active: Array[Int], offset: Int)(locate: Seq[Int] => Map[Int, DevPtr]): Unit = if active.nonEmpty then
      val order = GroupedSlots(picks.experts, active, used)
      active.foreach(i => inverse(i) = offset + order.slotOf(i))
      driver.upload(rowOf, order.slotRow)
      val dst = y.floats(offset.toLong * dim)
      store.placement(set) match
        case Some(stream: store.ExactStream) =>
          // The next lookup may overwrite this expert's slot. Schedule both products on the
          // upload stream before asking for another address.
          gather(active.length)
          order.served.foreach(run => single(stream.address(set, run.value, run.until - run.from), run.from, run.until, dst))
        case _ =>
          val addresses = locate(order.served.map(_.value))
          if pairs then
            val table = order.served.flatMap { run =>
              val base = addresses(run.value)
              (run.from until run.until by PairInputs).map(i => GroupedSlots.Group(base, i, PairInputs.min(run.until - i)))
            }
            driver.upload(desc, order.descriptors(table, biased = false))
            paired(active.length, table.size, dst)
          else
            gather(active.length)
            order.served.foreach(run => single(addresses(run.value), run.from, run.until, dst))

    private def gather(n: Int): Unit =
      kernels.expertGather.launch(blocks(dim, 256), n, 256)(x, rowOf, gathered, dim)

    private def paired(n: Int, count: Int, dst: DevPtr): Unit =
      gather(n)
      ExpertTiles.paired(kernels, set.up.tpe, desc, count, 0L, gathered, h, set.hidden, dim)
      squaredRelu(h, Math.multiplyExact(n, set.hidden))
      ExpertTiles.paired(kernels, set.down.tpe, desc, count, set.downAt, h, dst, dim, set.hidden)

    private def single(base: DevPtr, from: Int, until: Int, dst: DevPtr): Unit =
      val size = until - from
      val at = from.toLong * dim
      kernels.floatMatmul(set.up.tpe, base, gathered.floats(at), h, set.hidden, dim, size)
      squaredRelu(h, Math.multiplyExact(size, set.hidden))
      kernels.floatMatmul(set.down.tpe, base + set.downAt, h, dst.floats(at), dim, set.hidden, size)

    def host(cold: Array[Int], values: Array[Float]): Unit =
      val start = slots - cold.length
      scallama.loop(cold.length)(i => inverse(cold(i)) = start + i)
      driver.upload(y.floats(start.toLong * dim), values, values.length)

    def finish(out: DevPtr): Unit =
      driver.upload(places, inverse)
      mix(out)

    private def mix(out: DevPtr): Unit =
      kernels.expertMix.launch(blocks(dim, 256), rows, 256)(y, shares, places, out, dim, used, 0)
