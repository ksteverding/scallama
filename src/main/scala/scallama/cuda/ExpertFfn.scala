package scallama.cuda

import scallama.backend.{Activation, ExpertRouting, Routes}
import CudaBackend.{DevWeight, code}
import Kernels.{blocks, MaxGridY, MaxRowsPerPass, RowsPerBlock, Warp}
import Products.Quantized
import GroupedSlots.Group

/** The feed-forward block of a mixture-of-experts layer on the device (`Backend.expertFfn`,
  * `Backend.expertBlock`).
  *
  * A few rows go expert slot by expert slot (`few`): an expert slot is one of a row's
  * experts, and every product finds its expert by a table of where the experts of the
  * expert slots are. Where every expert of the layer is on the device to stay
  * (`ExpertCache.table`), the device fills that table itself: the router's scores stay on
  * the device and a kernel takes the best experts for each row. A layer is then seven
  * launches and nothing else (nine for several rows), so a decode step is launches from its
  * first to its last and can be given to the device early, before the host reaches it
  * (`Foresight`). With a partial pool, the host selects for a few rows. For eligible batches
  * the device chooses and sends back just the IDs for cache accounting. If every expert slot
  * is a hit, it can also group them. Resident expert slots run here together with one
  * weighted CPU mix per row. The forced upload path reads the scores, chooses on the host,
  * and brings missing experts to the card.
  *
  * Several rows often choose the same expert, and its weights are then read once for all
  * of them: a kernel puts the expert slots in the order of their experts (`expert_groups`),
  * and the products go by the groups of that order.
  *
  * Resident batches with MXFP4 or K-quant weights can keep routing, grouping, and products
  * on the device. Exact pairs also cover Q4_0. Where the exact pool cannot hold all the
  * weights, the device sends its choices to the host for grouping.
  *
  * @param way what is named in place of the engine's choice: by `SCALLAMA_EXPERTS`, or by a
  *            test one of the simple routings (`Overrides.expertRoutings`)
  */
private final class ExpertFfn(driver: Driver, memory: DeviceMemory, kernels: Kernels, products: Products, expertStore: ExpertCache, way: Option[ExpertWay]):
  import ExpertFfn.*

  private val routerScores = memory.scratch() // router scores of an expert layer
  private val expertTables = memory.scratch() // groups, input row of each expert slot, expert slots, weights per row
  private val expertInput  = memory.scratch() // floats in expert slot order or a quantized copy in input order
  private val expertGate   = memory.scratch() // gate products, then the activations
  private val expertUp     = memory.scratch()
  private val expertOut    = memory.scratch() // result of each expert slot
  private val expertHalf   = memory.scratch() // inputs of a batched expert product as float16
  private val groupTable   = memory.scratch() // groups by place, then each place's row, then each expert slot's place
  private val rowForm      = memory.scratch() // the quantized rows, read by every expert of a row
  private val placeForm    = memory.scratch() // the same quantized rows in the order of the groups
  private val innerForm    = memory.scratch() // the quantized inner activations of each expert slot

  private val tiles = ExpertTiles(kernels, products)
  lazy val nemo = NemoExperts(kernels, memory, expertStore, products.isBatch, way)
  private val groupedExperts = GroupedExperts(driver, kernels, products, expertStore, tiles)(
    expertTables, expertInput, expertGate, expertUp, expertOut, expertHalf)
  private val routing = ExpertRouter(expertTables, tiles, expertStore, way)
  export tiles.{eligible, mix}
  import tiles.activateRows

  def trial(sample: ExpertBatchTrials.Sample, method: ExpertBatchTrials.Method): Unit =
    import sample.*
    groupedExperts.run(x, n, set, used, Activation.Silu.code, out, adding = false)(
      picks, active, _ => places, prepared = None, candidate = Some(method))

  private val cpuMix = memory.scratch()
  private type IntegerProducts = Seq[KernelRows.Experts[kernels.Kernel]]
  private final case class Prepared(rows: Quantized, integer: IntegerProducts)
  private final case class Resident(tile: tiles.Layout, table: DevPtr)

  /** The kernels of a layer's three products for a pass of `n` rows that counts as few. */
  private def fewRows(set: DevExperts, n: Int, used: Int): Option[IntegerProducts] =
    val few = !way.contains(ExpertWay.ByUse) && !products.isBatch(n) && n * used <= MostSlots && set.dim % Warp == 0 && set.hidden % Warp == 0
    Option.when(few)(Seq(set.gate, set.up, set.down).flatMap(t => kernels.integer.get(t.tpe).flatMap(_.experts))).filter(_.sizeIs == 3)

  /** `out` = the experts' mix for the `n` rows of `x`; `x` may be `out`. */
  def apply(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, out: DevPtr, policy: ExpertRouting = ExpertRouting()): Unit =
    require(ExpertRouter.supports(policy), s"unsupported CUDA expert routing $policy")
    fewRows(set, n, used) match
      case Some(integer) =>
        val rows = form(kernels, rowForm, n, set.dim)
        kernels.quantize.launch(blocks(set.dim / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, rows.values, rows.scales, rows.sums, set.dim)
        routedFew(x, rows, integer, n, router, set, used, activation, out, policy, adding = false)
      case None => placed(set, direct(set, n, used).isDefined)(splitPass(_, x, None, n, router, set, used, activation, out, policy, adding = false)):
        grouped(x, n, router, set, used, activation.code, out, policy)

  /** The whole sub-block for a few rows. It writes the normalized rows as floats into `via`
    * and in integer form, then adds the experts' mix to `x`. It returns false and does
    * nothing for a pass that the host groups.
    */
  def adding(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, via: DevPtr, policy: ExpertRouting)(
      gain: DevPtr, dim: Int, eps: Float, shares: Int): Boolean =
    prepared(via, n, router, set, used, activation, policy, x, adding = true)(rows =>
      kernels.normQuantizeKeep.launch(if via == x then 1 else shares, n, 256)(x, gain, via, rows.values, rows.scales, rows.sums, dim, eps))

  /** Calls `prepare` to populate the normalized floats in `x` and the quantized codes in
    * `rows`. Then it writes the experts' mix into `out`, or adds it there.
    */
  def prepared(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, policy: ExpertRouting, out: DevPtr,
      adding: Boolean = false, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router)(prepare: Quantized => Unit): Boolean =
    require(ExpertRouter.supports(policy), s"unsupported CUDA expert routing $policy")
    fewRows(set, n, used).exists { integer =>
      val rows = form(kernels, rowForm, n, set.dim); prepare(rows)
      routedFew(x, rows, integer, n, router, set, used, activation, out, policy, adding, score); true
    }

  private def routedFew(x: DevPtr, rows: Quantized, integer: IntegerProducts, n: Int, router: DevWeight, set: DevExperts,
      used: Int, act: Activation, out: DevPtr, policy: ExpertRouting, adding: Boolean, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): Unit =
    placed(set, routing.choosing(set, used).isDefined)(splitPass(_, x, Some(new Prepared(rows, integer)), n, router, set, used, act, out, policy, adding, score)):
      few(x, rows, n, router, set, used, act.code, integer, out, policy, adding, score)

  /** A pool that borrows is as good as one that keeps every expert permanently while it
    * holds them all and the device can choose (`resident`). An operand that grows can end
    * this within the layer, and the layer then begins again.
    */
  private def placed(set: DevExperts, resident: => Boolean)(split: expertStore.Hybrid => Unit)(whole: => Unit): Unit = ExpertLending.settled:
    expertStore.placement(set) match
      case Some(hybrid: expertStore.Hybrid) if !resident => split(hybrid)
      case _ => whole

  /** How a batch is routed and grouped on the device when every expert of the layer is on the device. */
  private def direct(set: DevExperts, n: Int, used: Int): Option[Resident] =
    val slots = n.toLong * used
    if slots > MaxGridY || way.nonEmpty then None else
      for
        tile <- tiles.resident(set, slots)
        table <- routing.choosing(set, used)
      yield new Resident(tile, table)

  private def scoresOf(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): DevPtr =
    val scores = routerScores(n.toLong * set.count * 4L); score(x, n, router, scores); scores

  private def splitPass(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[Prepared], n: Int, router: DevWeight,
      set: DevExperts, used: Int, act: Activation, out: DevPtr, policy: ExpertRouting, adding: Boolean, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): Unit =
    val tier = hybrid.tier
    val scores = scoresOf(x, n, router, set, score)
    val selected = if form.isEmpty && products.isBatch(n) then routing.partial(scores, n, set, used, policy, groupTable) else None
    selected match
      case Some(picked) =>
        tier.observe(set, picked.experts, n)
        lazy val picks = picked.read()
        // With every chosen expert on the card, staged or resident, the card groups the rows itself.
        val chosen = tier.chosen(set, picked.experts)
        ExpertLending.settled:
          val misses = tier.missing(set, picked.experts)
          val division = tier.divide(set, picks, n, misses, products.isBatch(n))(expertStore.admit(set, _, _))
          val tile = if division.processor.isDefined then None else tiles.batch(set, picked.experts.length, chosen.size, products.batched(n).isDefined)
          tile match
            case Some(layout) =>
              tiled(x, n, scores, picked.upload(set, hybrid.addresses(set, chosen, ahead = true)), set, used, act.code, out, layout, policy, Option.when(set.bias.isEmpty)(picked))
              expertStore.served(picked.experts.length - misses, 0, misses, chosen = if misses == 0 then picked.experts.length else 0)
            case None => splitProducts(hybrid, x, form, n, set, used, act, out, adding, picks, misses, division)
      case None =>
        val picks = routing.select(scores, n, set, used, policy)
        tier.observe(set, picks.experts, n)
        ExpertLending.settled:
          val misses = tier.missing(set, picks.experts)
          splitProducts(hybrid, x, form, n, set, used, act, out, adding, picks, misses, tier.divide(set, picks, n, misses, products.isBatch(n))(expertStore.admit(set, _, _)))

  private def splitProducts(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[Prepared], n: Int, set: DevExperts, used: Int, act: Activation,
      out: DevPtr, adding: Boolean, picks: Routes, misses: Int, division: HybridExperts.Division): Unit = hybrid.tier.holding(set, division.coming):
    val tier = hybrid.tier
    import division.{processor as cpu, coming}
    val cold = cpu.fold(0)(_.cold.length)
    def onCard(slots: Array[Int], adding: Boolean): Unit = form match
      case _ if slots.isEmpty => ()
      case Some(prepared) if slots.length == picks.experts.length || n == 1 =>
        val chosen = slots.map(picks.experts)
        val bases = routing.bases(picks.experts.length)
        routing.uploadSlots(bases, chosen, slots.map(picks.weights), hybrid.addresses(set, chosen.toIndexedSeq.distinct, ahead = false))
        fewProducts(prepared.rows, n, set, chosen.length / n, act.code, prepared.integer, out, adding, bases)
      case _ =>
        groupedExperts.run(x, n, set, used, act.code, out, adding)(
          picks, slots, hybrid.addresses(set, _, products.isBatch(n)), form.map(_.rows), candidate = None)
    // The card begins with the experts it already has while the others are on their way.
    // It does not do so if their products would read rows that the first mix has overwritten.
    // Both rounds ask for the memory of all expert slots, so nothing moves once the first has
    // written its mix.
    def card(): Unit =
      val slots = cpu.fold(picks.experts.indices.toArray)(_.resident)
      val (late, here) = if coming.isEmpty then (Array.emptyIntArray, slots) else
        slots.partition(s => tier.address(set, picks.experts(s)).isEmpty || (form.isEmpty && out == x))
      tier.land(set, coming)(onCard(here, adding), onCard(late, adding || here.nonEmpty))(expertStore.bring)
    cpu match
      case None => card()
      case Some(split) =>
        val input = new Array[Float](n * set.dim)
        driver.download(x, input)
        // This is taken before the card writes to `out`; until then the layer can begin again.
        val mix = if split.resident.isEmpty && !adding then DevPtr.Null else cpuMix(input.length * 4L)
        val sum = tier.alongside(set, split, input, act)(card())
        if mix == DevPtr.Null then driver.upload(out, sum, sum.length)
        else
          driver.upload(mix, sum, sum.length)
          kernels.add.launch(blocks(sum.length, 256), 1, 256)(out, mix, sum.length)
    expertStore.served(picks.experts.length - misses, cold, misses - cold)

  /** A few rows, with `used` expert slots per row in the order the row chose them.
    *
    * @param h    the rows as floats, for the router
    * @param rows the same rows as integer codes
    */
  private def few(h: DevPtr, rows: Quantized, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Int, integer: IntegerProducts, out: DevPtr,
      policy: ExpertRouting, adding: Boolean, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): Unit =
    val slots = n * used
    val scores = scoresOf(h, n, router, set, score)
    val bases = routing.bases(slots)
    def multiply() = fewProducts(rows, n, set, used, activation, integer, out, adding, bases)
    routing.choosing(set, used) match
      case Some(table) =>
        routing.route(scores, table, bases, set, n, used, policy)
        multiply()
        expertStore.taken(slots, partial = expertStore.partial)
      case None =>
        // The host chooses: the cache has to know, and brings the experts that are not on the device.
        val Routes(chosen, weights) = routing.select(scores, n, set, used, policy)
        ExpertLending.settled:
          routing.uploadSlots(bases, chosen, weights, expertStore.locate(set, chosen.toIndexedSeq.distinct, replacing = true))
          multiply()

  private def fewProducts(rows: Quantized, n: Int, set: DevExperts, used: Int, activation: Int, integer: IntegerProducts,
      out: DevPtr, adding: Boolean, bases: DevPtr): Unit =
    import set.{dim, hidden}
    val (slots, threads) = (n * used, RowsPerBlock * Warp)
    val shares = ExpertRouter.sharesAt(bases, slots)
    val ids = ExpertRouter.idsAt(shares, slots)
    // For all expert slots of the rows, even where this pass uses only some of them.
    val room = n * used.max(set.used)
    val g = expertGate(room.toLong * hidden * 4L)
    val u = if set.ungated then g else expertUp(room.toLong * hidden * 4L) // without a gate, the product is read twice
    val y = expertOut(room.toLong * dim * 4L)
    val Seq(gate, up, down) = integer
    val (inner, outer)      = (blocks(hidden, RowsPerBlock), blocks(dim, RowsPerBlock))
    val both                = if set.ungated then inner else 2 * inner
    val activated           = form(kernels, innerForm, room, hidden)
    // When gate and up have the same format, one launch computes both, which saves the
    // launch between them.
    val paired = set.gate.tpe == set.up.tpe
    val places =
      if n > 1 && n <= MaxRowsPerPass && !way.contains(ExpertWay.Slots) then
        // The expert slots in the order of their experts: an expert's weights are read once for its rows.
        val groups = groupTable(room * (Group.Bytes + 8L))
        val rowOf  = afterGroups(groups, slots)
        val slotOf = afterIndices(rowOf, slots)
        kernels.expertGroups.launch(1, 1, blocks(slots, Warp) * Warp)(ids, bases, groups, rowOf, slotOf, slots, used)
        val placed = form(kernels, placeForm, room, dim)
        kernels.expertGatherForms.launch(blocks(dim / 16, 256), slots, 256)(rows.values, rows.scales, rows.sums, rowOf, placed.values, placed.scales, placed.sums, dim)
        if paired then gate.grouped.launch(both, slots, threads)(groups, 0L, set.upAt, placed.values, placed.scales, placed.sums, g, u, hidden, dim, inner)
        else
          gate.grouped.launch(inner, slots, threads)(groups, 0L, 0L, placed.values, placed.scales, placed.sums, g, g, hidden, dim, inner)
          up.grouped.launch(inner, slots, threads)(groups, set.upAt, set.upAt, placed.values, placed.scales, placed.sums, u, u, hidden, dim, inner)
        tiles.activate(set, activation, slots, g, u, activated, bases, groups)
        down.grouped.launch(outer, slots, threads)(groups, set.downAt, set.downAt, activated.values, activated.scales, activated.sums, y, y, dim, hidden, outer)
        slotOf
      else
        // Each expert slot reads its own expert. Expert slots of one row share its integer codes.
        if paired then gate.routed.launch(both, slots, threads)(bases, 0L, set.upAt, rows.values, rows.scales, rows.sums, g, u, hidden, dim, used, inner)
        else
          gate.routed.launch(inner, slots, threads)(bases, 0L, 0L, rows.values, rows.scales, rows.sums, g, g, hidden, dim, used, inner)
          up.routed.launch(inner, slots, threads)(bases, set.upAt, set.upAt, rows.values, rows.scales, rows.sums, u, u, hidden, dim, used, inner)
        tiles.activate(set, activation, slots, g, u, activated, bases)
        down.routed.launch(outer, slots, threads)(bases, set.downAt, set.downAt, activated.values, activated.scales, activated.sums, y, y, dim, hidden, 1, outer)
        DevPtr.Null
    mix(set, n, used, y, shares, places, out, adding, bases)

  private def grouped(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Int, out: DevPtr, policy: ExpertRouting): Unit =
    val scores = scoresOf(x, n, router, set)
    direct(set, n, used) match
      case Some(resident) =>
        tiled(x, n, scores, resident.table, set, used, activation, out, resident.tile, policy)
        expertStore.taken(n * used, partial = expertStore.partial)
      case None =>
        val picks = routing.select(scores, n, set, used, policy)
        ExpertLending.settled:
          groupedExperts.run(x, n, set, used, activation, out, adding = false)(
            picks, picks.experts.indices.toArray, expertStore.locate(set, _, replacing = !products.isBatch(n)),
            prepared = None, candidate = None)

  /** Each expert gets enough groups of expert slots to hold its selection. The final sum
    * keeps the router order, and all three products use the group order. An empty group
    * costs one block row and no reads.
    */
  private def tiled(x: DevPtr, n: Int, scores: DevPtr, table: DevPtr, set: DevExperts, used: Int, activation: Int, out: DevPtr,
      tile: tiles.Layout, policy: ExpertRouting, selected: Option[routing.Selection] = None): Unit =
    import set.{dim, hidden}
    val slots = n * used
    val slice = if x == out then slots else tile.slice(slots) // a later part would read rows the first has overwritten
    val total = slots.min(set.count + slots / tile.rows + slots / slice)
    // A partial pool already has its routing weights and IDs in `groupTable`. Only a resident
    // batch needs space here for a second copy of the addresses.
    val prefix = if selected.isDefined then 0L else slots * ExpertRouter.SlotBytes
    val bases = expertTables(prefix + slots * 16L + total * Group.Bytes)
    val shares = selected.fold(ExpertRouter.sharesAt(bases, slots))(_.shares)
    val ids = selected.fold(ExpertRouter.idsAt(shares, slots))(_.ids)
    val groups = bases + prefix
    val ordered = afterGroups(groups, total)
    val rowOf = afterAddresses(ordered, slots)
    val slotOf = afterIndices(rowOf, slots)
    if selected.isEmpty then routing.route(scores, table, bases, set, n, used, policy)
    kernels.expertTiles.launch(set.count, 1, 256)(ids, table, groups, ordered, rowOf, slotOf, slots, used, tile.rows, slice)
    val g = expertGate(slice.toLong * hidden * 4L)
    val u = if set.ungated then g else expertUp(slice.toLong * hidden * 4L)
    val y = expertOut(slice.toLong * dim * 4L)
    tile match
      case tiles.Pairs =>
        val rows = expertInput(slots.toLong * dim * 4L)
        kernels.expertGather.launch(blocks(dim, 256), slots, 256)(x, rowOf, rows, dim)
        tiles.paired(set.gate.tpe, groups, total, 0L, rows, g, hidden, dim)
        if !set.ungated then tiles.paired(set.up.tpe, groups, total, set.upAt, rows, u, hidden, dim)
        activateRows(set, activation, slots, g, u, ordered)
        tiles.paired(set.down.tpe, groups, total, set.downAt, g, y, dim, hidden)
      case plan: tiles.Plan =>
        val rows = form(kernels, expertInput, n, dim)
        kernels.quantize.launch(blocks(dim / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, rows.values, rows.scales, rows.sums, dim)
        val q = products.quantized(slots, dim.max(hidden))
        kernels.expertGatherForms.launch(blocks(dim / 16, 256), slots, 256)(rows.values, rows.scales, rows.sums, rowOf, q.values, q.scales, q.sums, dim)
        plan.multiply(set, groups, total, q, g, u, y)(tiles.activate(set, activation, slots, g, u, q, ordered))
      case halves: tiles.Halves => halves.sliced(set, groups, total, x, rowOf, slotOf, shares, n, used, slice, activation, g, u, y, out)
    if !tile.mixes then mix(set, n, used, y, shares, slotOf, out, false, bases)

private object ExpertFfn:
  // Each table starts immediately after the preceding array.
  inline def afterGroups(base: DevPtr, count: Int): DevPtr = base + count * Group.Bytes
  inline def afterAddresses(base: DevPtr, count: Int): DevPtr = base + count * 8L
  inline def afterIndices(base: DevPtr, count: Int): DevPtr = base + count * 4L

  /** `rows` rows of width `cols` in integer form, in one block of `scratch` memory. */
  inline def form(kernels: Kernels, scratch: DeviceMemory#Scratch, rows: Int, cols: Int): Quantized =
    val scales = rows.toLong * (cols / Warp) * 4L
    val codes = rows.toLong * cols * kernels.codeBytes
    val values = scratch(codes + 2L * scales)
    Quantized(values, values + codes, values + codes + scales)

  /** The most experts of a layer and the most experts a row uses, among which the device
    * chooses (ROUTE_MAX and ROUTE_USED in kernels.cu), and the most expert slots in a pass of
    * a few rows (EXPERT_SLOTS).
    */
  val MostExperts = 1024
  val MostUsed    = 32
  val MostSlots   = 256
