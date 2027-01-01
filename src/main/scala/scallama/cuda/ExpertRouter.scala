package scallama.cuda

import scallama.Sizes
import scallama.backend.{ExpertGating, ExpertRouting, RouterBiasSpace, Routes, Routing}
import ExpertRouting.{MostExperts, MostUsed}
import Kernels.{blocks, MaxGridY, Warp}

/** Keeps routing weights in routing order, whether the weights stay on the device or the host
  * must first bring them in. Only a resident layer has a permanent table.
  */
private final class ExpertRouter(scratch: DeviceMemory#Scratch, tiles: ExpertTiles, expertStore: ExpertCache, way: Option[ExpertWay]):
  import tiles.kernels
  import kernels.driver

  // The card is still working on the layer, and with a partial pool other threads copy at the same time.
  private def fetch(src: DevPtr, dst: Array[Float] | Array[Int]): Unit =
    driver.decides()
    if expertStore.partial then expertStore.read(src, dst) else driver.download(src, dst)

  def bases(count: Int): DevPtr = scratch(ExpertRouter.SlotBytes * count)

  private def supported(set: DevExperts, used: Int): Boolean =
    set.count <= MostExperts && used > 0 && used <= Math.min(MostUsed, set.count)

  def choosing(set: DevExperts, used: Int): Option[DevPtr] =
    expertStore.table(set).filter(_ => !way.contains(ExpertWay.Host) && supported(set, used))

  /** The host needs the IDs for admission and use counts. The routing weights can stay on the
    * device until a miss or a product without a grouped tile needs them.
    */
  final class Selection(val experts: Array[Int], val routeWeights: DevPtr, val ids: DevPtr):
    /** Uploads where the chosen experts are, from this pass's pool and stage. Admission may have
      * reused any expert slot since the last pass.
      */
    def upload(set: DevExperts, places: Map[Int, DevPtr]): DevPtr =
      val addresses = new Array[Long](set.count)
      places.foreach((e, at) => addresses(e) = at.address)
      val table = routeWeights + ExpertRouter.ChoiceBytes * experts.length
      driver.upload(table, addresses)
      table

    def read(): Routes =
      val weights = new Array[Float](experts.length)
      driver.decides()
      driver.download(routeWeights, weights)
      Routes(experts, weights)

  private def launch(scores: DevPtr, table: DevPtr, bases: DevPtr, shares: DevPtr, ids: DevPtr, set: DevExperts,
      n: Int, used: Int, policy: ExpertRouting): Unit =
    val threads = blocks(set.count, Warp) * Warp
    policy.gating match
      case ExpertGating.Softmax =>
        val kernel = if table == DevPtr.Null then kernels.orderedRoute else kernels.expertRoute
        kernel.launch(1, n, threads)(scores, table, bases, shares, ids, set.count, used, set.routerBias)
      case ExpertGating.Sigmoid =>
        kernels.sigmoidRoute.launch(1, n, threads)(scores, table, bases, shares, ids, set.count, used, set.routerBias,
          if policy.normalize then 1 else 0, policy.scale, set.choice.fold(DevPtr.Null)(_.card))

  private def launchOrdered(scores: DevPtr, n: Int, set: DevExperts, used: Int, policy: ExpertRouting, shares: DevPtr): (Int, DevPtr) =
    val count = n * used
    val ids = ExpertRouter.idsAt(shares, count)
    for first <- 0 until n by MaxGridY do
      val at = first * 4L * used
      launch(scores.floats(first.toLong * set.count), DevPtr.Null, DevPtr.Null, shares + at, ids + at,
        set, Math.min(n - first, MaxGridY), used, policy)
    (count, ids)

  private def ordered(scores: DevPtr, n: Int, set: DevExperts, used: Int, policy: ExpertRouting, shares: DevPtr): Selection =
    val (count, ids) = launchOrdered(scores, n, set, used, policy, shares)
    val indices = new Array[Int](count)
    fetch(ids, indices)
    Selection(indices, shares, ids)

  // Keep the choices and the temporary address table outside the scratch memory that the
  // products reuse for their groups.
  def partial(scores: DevPtr, n: Int, set: DevExperts, used: Int, policy: ExpertRouting, workspace: DeviceMemory#Scratch): Option[Selection] =
    Option.when(way.isEmpty && supported(set, used) && n.toLong * used <= MaxGridY && tiles.groupsMissing(set, n.toLong * used)) {
      ordered(scores, n, set, used, policy, workspace(ExpertRouter.ChoiceBytes * n * used + 8L * set.count))
    }

  def select(scores: DevPtr, n: Int, set: DevExperts, used: Int, policy: ExpertRouting): Routes =
    // Keep the same exp and reduction for exact products even when the pool is partial or a
    // pass exceeds the device's grouping limit. Shares and IDs lie side by side, so one
    // settled transfer reads both.
    if kernels.exact && way.isEmpty && supported(set, used) && ExpertTiles.pairs(set) then
      val shares = scratch(ExpertRouter.ChoiceBytes * n * used)
      val (count, _) = launchOrdered(scores, n, set, used, policy, shares)
      val both = new Array[Int](Sizes.elements(2, count))
      fetch(shares, both)
      ExpertRouter.unpackChoices(both, count)
    else
      if set.routerBias != DevPtr.Null then
        kernels.addBias.launch(blocks(n.toLong * set.count, 256), 1, 256)(scores, set.routerBias, n.toLong * set.count, set.count)
      val all = new Array[Float](Sizes.elements(n, set.count))
      fetch(scores, all)
      Routing.select(all, n, set.count, used, policy, set.choice.map(_.host))

  /** One upload for addresses, routing weights and IDs in the layout read by the routed kernels. */
  def uploadSlots(bases: DevPtr, chosen: Array[Int], weights: Array[Float], address: Int => DevPtr): Unit =
    driver.upload(bases, ExpertRouter.packed(chosen, weights, address))

  /** A base address, a routing weight and an expert ID per chosen expert. */
  def route(scores: DevPtr, table: DevPtr, bases: DevPtr, set: DevExperts, n: Int, used: Int, policy: ExpertRouting): Unit =
    val slots = n * used
    val shares = ExpertRouter.weightsAt(bases, slots)
    launch(scores, table, bases, shares, ExpertRouter.idsAt(shares, slots), set, n, used, policy)

private object ExpertRouter:
  // Three consecutive arrays. When the number of routed experts is odd, the last routing
  // weight and the first ID share one word.
  inline val ChoiceBytes = 4L + 4L
  inline val SlotBytes = 8L + ChoiceBytes
  inline def weightsAt(bases: DevPtr, slots: Int): DevPtr = bases + slots * 8L
  inline def idsAt(shares: DevPtr, slots: Int): DevPtr = shares + slots * 4L

  def packed(chosen: Array[Int], weights: Array[Float], address: Int => DevPtr): Array[Long] =
    val slots = chosen.length
    val table = new Array[Long](Sizes.elements((SlotBytes / 8).toInt, slots))
    scallama.loop(slots) { slot =>
      table(slot) = address(chosen(slot)).address
      table(slots + slot / 2) |= (java.lang.Float.floatToRawIntBits(weights(slot)) & 0xffffffffL) << (32 * (slot % 2))
      table(slots + (slots + slot) / 2) |= chosen(slot).toLong << (32 * ((slots + slot) % 2))
    }
    table

  def unpackChoices(both: Array[Int], count: Int): Routes =
    val weights = new Array[Float](count)
    val experts = new Array[Int](count)
    scallama.loop(count) { i =>
      weights(i) = java.lang.Float.intBitsToFloat(both(i))
      experts(i) = both(count + i)
    }
    Routes(experts, weights)

  /** Ranking by logit + bias is in `NemoExperts` alone. */
  def supports(policy: ExpertRouting): Boolean = policy.biasSpace == RouterBiasSpace.Score && (policy.gating match
    case ExpertGating.Softmax => policy.normalize && policy.scale == 1f
    case ExpertGating.Sigmoid => policy.scale.isFinite && policy.scale > 0f
  )
