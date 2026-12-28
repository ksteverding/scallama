package scallama.cuda

import scallama.backend.{Activation, ExpertRouting, Routes}
import scallama.Stretch
import scallama.gguf.TensorInfo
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
  * @param way what `SCALLAMA_EXPERTS` names to compare with. `host`: the host chooses in
  *            every layer. `slots`: several rows are not put in the order of their experts,
  *            and every expert slot reads its expert for itself. `by-use`: the host chooses
  *            and makes the groups whatever the rows.
  */
private final class ExpertFfn(driver: Driver, memory: DeviceMemory, kernels: Kernels, products: Products, expertStore: ExpertCache, way: Option[String]):
  import ExpertFfn.*
  import kernels.convert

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
  private val routing = ExpertRouter(expertTables, tiles, expertStore, way)
  export tiles.{eligible, mix}
  import tiles.activateRows

  def trial(sample: ExpertBatchTrials.Sample, method: ExpertBatchTrials.Method): Unit =
    import sample.*
    groupProducts(x, n, set, used, Activation.Silu.code, out, false, picks, active, _ => places, candidate = Some(method))

  private val cpuMix = memory.scratch()
  private type IntegerProducts = Seq[KernelRows.Experts[kernels.Kernel]]

  /** `rows` rows of width `cols` in integer form, in one block of `scratch` memory. */
  private def form(scratch: memory.Scratch, rows: Int, cols: Int): Quantized =
    val scales = rows.toLong * (cols / Warp) * 4L
    val codes = rows.toLong * cols * kernels.codeBytes
    val values = scratch(codes + 2L * scales)
    Quantized(values, values + codes, values + codes + scales)

  /** The kernels of a layer's three products for a pass of `n` rows that counts as few. */
  private def fewRows(set: DevExperts, n: Int, used: Int): Option[IntegerProducts] =
    val few = !way.contains("by-use") && !products.isBatch(n) && n * used <= MostSlots && set.dim % Warp == 0 && set.hidden % Warp == 0
    Option.when(few)(Seq(set.gate, set.up, set.down).flatMap(t => kernels.integer.get(t.tpe).flatMap(_.experts))).filter(_.sizeIs == 3)

  /** `out` = the experts' mix for the `n` rows of `x`; `x` may be `out`. */
  def apply(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, out: DevPtr, policy: ExpertRouting = ExpertRouting()): Unit =
    require(ExpertRouter.supports(policy), s"unsupported CUDA expert routing $policy")
    fewRows(set, n, used) match
      case Some(integer) =>
        val rows = form(rowForm, n, set.dim)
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
      val rows = form(rowForm, n, set.dim); prepare(rows)
      routedFew(x, rows, integer, n, router, set, used, activation, out, policy, adding, score); true
    }

  private def routedFew(x: DevPtr, rows: Quantized, integer: IntegerProducts, n: Int, router: DevWeight, set: DevExperts,
      used: Int, act: Activation, out: DevPtr, policy: ExpertRouting, adding: Boolean, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): Unit =
    placed(set, routing.choosing(set, used).isDefined)(splitPass(_, x, Some(rows -> integer), n, router, set, used, act, out, policy, adding, score)):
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
  private def direct(set: DevExperts, n: Int, used: Int): Option[(tiles.Layout, DevPtr)] =
    val slots = n.toLong * used
    if slots > MaxGridY || way.nonEmpty then None else
      for
        tile <- tiles.resident(set, slots)
        table <- routing.choosing(set, used)
      yield (tile, table)

  private def scoresOf(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, score: (DevPtr, Int, DevWeight, DevPtr) => Unit = products.router): DevPtr =
    val scores = routerScores(n.toLong * set.count * 4L); score(x, n, router, scores); scores

  private def splitPass(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[(Quantized, IntegerProducts)], n: Int, router: DevWeight,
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

  private def splitProducts(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[(Quantized, IntegerProducts)], n: Int, set: DevExperts, used: Int, act: Activation,
      out: DevPtr, adding: Boolean, picks: Routes, misses: Int, division: HybridExperts.Division): Unit = hybrid.tier.holding(set, division.coming):
    val tier = hybrid.tier
    import division.{processor as cpu, coming}
    val cold = cpu.fold(0)(_.cold.length)
    def onCard(slots: Array[Int], adding: Boolean): Unit = form match
      case _ if slots.isEmpty => ()
      case Some((rows, integer)) if slots.length == picks.experts.length || n == 1 =>
        val chosen = slots.map(picks.experts)
        val bases = routing.bases(picks.experts.length)
        routing.uploadSlots(bases, chosen, slots.map(picks.weights), hybrid.addresses(set, chosen.toIndexedSeq.distinct, ahead = false))
        fewProducts(rows, n, set, chosen.length / n, act.code, integer, out, adding, bases)
      case _ => groupProducts(x, n, set, used, act.code, out, adding, picks, slots,
        hybrid.addresses(set, _, products.isBatch(n)), form.map(_._1))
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
    val activated           = form(innerForm, room, hidden)
    // When gate and up have the same format, one launch computes both, which saves the
    // launch between them.
    val paired = set.gate.tpe == set.up.tpe
    val places =
      if n > 1 && n <= MaxRowsPerPass && !way.contains("slots") then
        // The expert slots in the order of their experts: an expert's weights are read once for its rows.
        val groups = groupTable(room * (Group.Bytes + 8L))
        val rowOf  = groups + slots * Group.Bytes
        val slotOf = rowOf + slots * 4L
        kernels.expertGroups.launch(1, 1, blocks(slots, Warp) * Warp)(ids, bases, groups, rowOf, slotOf, slots, used)
        val placed = form(placeForm, room, dim)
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
      case Some((tile, table)) =>
        tiled(x, n, scores, table, set, used, activation, out, tile, policy); expertStore.taken(n * used, partial = expertStore.partial)
      case None =>
        val picks = routing.select(scores, n, set, used, policy)
        ExpertLending.settled(groupProducts(x, n, set, used, activation, out, false, picks, picks.experts.indices.toArray,
          expertStore.locate(set, _, replacing = !products.isBatch(n))))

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
    val ordered = groups + total * Group.Bytes
    val rowOf = ordered + slots * 8L
    val slotOf = rowOf + slots * 4L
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
        val rows = form(expertInput, n, dim)
        kernels.quantize.launch(blocks(dim / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, rows.values, rows.scales, rows.sums, dim)
        val q = products.quantized(slots, dim.max(hidden))
        kernels.expertGatherForms.launch(blocks(dim / 16, 256), slots, 256)(rows.values, rows.scales, rows.sums, rowOf, q.values, q.scales, q.sums, dim)
        plan.multiply(set, groups, total, q, g, u, y)(tiles.activate(set, activation, slots, g, u, q, ordered))
      case halves: tiles.Halves => halves.sliced(set, groups, total, x, rowOf, slotOf, shares, n, used, slice, activation, g, u, y, out)
    if !tile.mixes then mix(set, n, used, y, shares, slotOf, out, false, bases)

  private def groupProducts(x: DevPtr, n: Int, set: DevExperts, used: Int, activation: Int, out: DevPtr, adding: Boolean,
      picks: Routes, active: Array[Int], locate: Seq[Int] => Map[Int, DevPtr], prepared: Option[Quantized] = None, candidate: Option[ExpertBatchTrials.Method] = None): Unit =
    import set.{dim, hidden}
    val Routes(chosen, weights) = picks
    // One expert slot per (row, expert) pair, ordered by expert, so that the rows of an
    // expert follow each other. Pair `p` is use `p % used` of row `p / used`.
    val slots = active.length
    val all = n * used
    val layout = GroupedSlots(chosen, active, used)
    import layout.{served, slotOf, slotRow}
    val integer = Seq(set.gate, set.up, set.down).map(t => kernels.integer.get(t.tpe).flatMap(_.experts)) match
      case Seq(Some(gate), Some(up), Some(down)) if hidden % Warp == 0 => Some((gate, up, down))
      case _                                                           => None
    val mx = Seq(set.gate, set.up, set.down).forall(_.tpe == scallama.gguf.GgmlType.MXFP4) && integer.isDefined
    val measured = mx && served.exists(s => products.isBatch(s.until - s.from))
    // On the host, we know how many experts actually got expert slots. On the device,
    // reading that number back would serialize the entire layer.
    val avgRows = if served.isEmpty then 0.0 else slots.toDouble / served.length
    val blasBatched = products.batched(n)
    val grid = if !mx && (products.isBatch(n) || candidate.isDefined) then
      tiles.host(set, avgRows, candidate, blasBatched.isDefined)
    else None
    val useSmallInt = !mx && blasBatched.isDefined && grid.isEmpty && integer.isDefined && avgRows <= MaxRowsPerPass
    val batched = blasBatched.filterNot(_ => mx || set.uncapped || grid.isDefined || useSmallInt)
    candidate.foreach {
      // Without tiles, an expert with at most eight rows uses the row kernels, and a larger one uses cuBLAS.
      case ExpertBatchTrials.Method.Blas => require(batched.isDefined || useSmallInt || set.uncapped, "missing cuBLAS product for grouped trial")
      case tile                          => require(grid.isDefined, s"missing tile for ${tile.label}")
    }

    // An exact partial pool needs only one live address. Its other tables (gather, inverse
    // permutation, original routing weights) are the same as in the all-resident path.
    val exact = expertStore.placement(set).collect { case stream: expertStore.ExactStream => stream }
    val paired = exact.isEmpty && integer.isEmpty && batched.isEmpty && grid.isEmpty && tiles.pairs(set)
    val groups = if exact.isDefined then Seq.empty else
      val address = locate(served.map(_.value))
      val perGroup =
        if paired then Kernels.PairInputs
        else if measured || batched.isDefined then Int.MaxValue
        else grid.fold(MaxRowsPerPass)(_.rows)
      for Stretch(expert, from, until) <- served; first <- from until until by perGroup yield Group(address(expert), first, Math.min(perGroup, until - first))

    // Where each expert slot's expert is, once in group order and once in router order. The
    // activation and the sum add the biases from these addresses (`expert_gated_bias`,
    // `expert_mix_bias`). This is not done where the processor serves some expert
    // slots, because those point at a row of zeros.
    val biased = set.bias.isDefined && groups.nonEmpty && slots == all
    val longs = layout.descriptors(groups, biased)
    val tables      = expertTables(all * (Group.Bytes + 32L))
    val placeTable  = tables + groups.length * Group.Bytes
    val routerTable = placeTable + (if biased then slots * 8L else 0L)
    val rowTable    = tables + longs.length * 8L
    val slotTable   = rowTable + slots * 4L
    val shareTable  = slotTable + all * 4L
    if longs.nonEmpty then driver.upload(tables, longs)
    driver.upload(rowTable, slotRow)
    driver.upload(slotTable, slotOf)
    driver.upload(shareTable, weights, all)

    val g  = expertGate(all.toLong * hidden * 4L)
    val u  = if set.ungated then g else expertUp(all.toLong * hidden * 4L)
    val y = expertOut((all.toLong + 1) * dim * 4L)
    if slots < all then driver.zero(y.floats(slots.toLong * dim), dim * 4L)
    lazy val xs =
      val gathered = expertInput(all.toLong * dim * 4L)
      for first <- 0 until slots by MaxGridY do
        val m = Math.min(MaxGridY, slots - first)
        kernels.expertGather.launch(blocks(dim, 256), m, 256)(x, rowTable + first * 4L, gathered.floats(first.toLong * dim), dim)
      gathered
    def biasRows(base: DevPtr, first: Int, m: Int, offset: Long, result: DevPtr, width: Int): Unit =
      if set.bias.isDefined then kernels.addBias.launch(blocks(m.toLong * width, 256), 1, 256)(
        result.floats(first.toLong * width), base + offset, m.toLong * width, width)
    def activateInner(): Unit =
      if !biased && set.bias.isDefined then for Group(base, first, rows) <- groups do
        biasRows(base, first, rows, set.gateBiasAt, g, hidden)
        biasRows(base, first, rows, set.upBiasAt, u, hidden)
      activateRows(set, activation, slots, g, u, if biased then placeTable else DevPtr.Null)

    val threads = RowsPerBlock * Warp
    def quantizeRows(src: DevPtr, q: Quantized, rows: Int, cols: Int): Unit =
      val scaleStride = (cols / Warp) * 4L
      for first <- 0 until rows by MaxGridY do
        val m = Math.min(MaxGridY, rows - first)
        kernels.quantize.launch(blocks(cols / Warp, RowsPerBlock), m, threads)(
          src.floats(first.toLong * cols), q.values + first.toLong * cols * kernels.codeBytes, q.scales + first.toLong * scaleStride, q.sums + first.toLong * scaleStride, cols)
    // When several experts use a row, quantize the row once and permute its smaller
    // representation. A partial pool can have fewer expert slots than input rows.
    def integerInputs(): Quantized =
      val q = products.quantized(all, Math.max(dim, hidden))
      if slots <= n && prepared.isEmpty then quantizeRows(xs, q, slots, dim)
      else
        val rows = prepared.getOrElse {
          val input = form(expertInput, n, dim)
          quantizeRows(x, input, n, dim)
          input
        }
        for first <- 0 until slots by MaxGridY do
          val m = Math.min(MaxGridY, slots - first)
          val offset = first.toLong * dim
          kernels.expertGatherForms.launch(blocks(dim / 16, 256), m, 256)(
            rows.values, rows.scales, rows.sums, rowTable + first * 4L, q.values + offset * kernels.codeBytes,
            q.scales.floats(offset / Warp), q.sums.floats(offset / Warp), dim)
      q
    def activateQuantized(q: Quantized): Unit =
      if biased || set.bias.isEmpty then tiles.activate(set, activation, slots, g, u, q, placeTable)
      else
        activateInner()
        quantizeRows(g, q, slots, hidden)
    (batched, integer, exact) match
      case _ if measured =>
        def matrix(base: DevPtr, t: TensorInfo) = CudaBackend.DevWeight(base, t.tpe, t.shape(1), t.cols, staged = true)
        for Group(base, first, m) <- groups do
          products.matmul(xs.floats(first.toLong * dim), m, Seq(matrix(base, set.gate) -> g.floats(first.toLong * hidden),
            matrix(base + set.upAt, set.up) -> u.floats(first.toLong * hidden)))
        activateInner()
        for Group(base, first, m) <- groups do
          products.matmul(g.floats(first.toLong * hidden), m, Seq(matrix(base + set.downAt, set.down) -> y.floats(first.toLong * dim)))
      case _ if grid.isDefined => grid.foreach {
        case halves: tiles.Halves => halves.multiply(set, tables, groups.length, x, rowTable, 0, slots, activation, g, u, y)
        case tile: tiles.Plan =>
          val q = integerInputs()
          tile.multiply(set, tables, groups.length, q, g, u, y)(activateQuantized(q))
      }
      case (Some(gemm), _, _) =>
        val half = expertHalf(all.toLong * Math.max(dim, hidden) * 2L)
        convert(kernels.toHalf, xs, half, slots.toLong * dim)
        for Group(base, first, rows) <- groups do
          val in = half.halves(first.toLong * dim)
          gemm.halfMatmul(products.halfWeights(set.gate.tpe, base, hidden.toLong * dim), hidden, dim, in, rows, g.floats(first.toLong * hidden))
          gemm.halfMatmul(products.halfWeights(set.up.tpe, base + set.upAt, hidden.toLong * dim), hidden, dim, in, rows, u.floats(first.toLong * hidden))
        if set.bias.isEmpty then kernels.gatedHalf.launch(blocks(slots.toLong * hidden, 256), 1, 256)(g, u, half, slots.toLong * hidden, activation)
        else
          activateInner()
          convert(kernels.toHalf, g, half, slots.toLong * hidden)
        for Group(base, first, rows) <- groups do
          gemm.halfMatmul(products.halfWeights(set.down.tpe, base + set.downAt, hidden.toLong * dim), dim, hidden, half.halves(first.toLong * hidden), rows, y.floats(first.toLong * dim))
      case (None, Some((gate, up, down)), _) =>
        // One launch per product for all groups. A gate and up pair shares one launch when
        // they have the same format.
        val q = integerInputs()
        def runGrouped(kernel: kernels.Kernel, o0: Long, o1: Long, y0: DevPtr, y1: DevPtr, r: Int, c: Int, pair: Boolean): Unit =
          val b0 = blocks(r, RowsPerBlock)
          for first <- 0 until groups.length by MaxGridY do
            val m = Math.min(MaxGridY, groups.length - first)
            kernel.launch(if pair then 2 * b0 else b0, m, threads)(tables + first * Group.Bytes, o0, o1, q.values, q.scales, q.sums, y0, y1, r, c, b0)
        if set.gate.tpe == set.up.tpe then runGrouped(gate.grouped, 0L, set.upAt, g, u, hidden, dim, pair = !set.ungated)
        else
          runGrouped(gate.grouped, 0L, 0L, g, g, hidden, dim, pair = false)
          runGrouped(up.grouped, set.upAt, set.upAt, u, u, hidden, dim, pair = false)
        activateQuantized(q)
        runGrouped(down.grouped, set.downAt, set.downAt, y, y, dim, hidden, pair = false)
      case (None, None, Some(stream)) =>
        for Stretch(expert, from, until) <- served do
          val base = stream.address(set, expert, until - from)
          for first <- from until until by MaxRowsPerPass do
            val m = MaxRowsPerPass.min(until - first)
            val in = xs.floats(first.toLong * dim)
            val gate = g.floats(first.toLong * hidden)
            val up = u.floats(first.toLong * hidden)
            kernels.floatMatmul(set.gate.tpe, base, in, gate, hidden, dim, m)
            if !set.ungated then kernels.floatMatmul(set.up.tpe, base + set.upAt, in, up, hidden, dim, m)
            biasRows(base, first, m, set.gateBiasAt, g, hidden)
            biasRows(base, first, m, set.upBiasAt, u, hidden)
            kernels.gated.launch(blocks(m.toLong * hidden, 256), 1, 256)(gate, up, m * hidden, activation)
            kernels.floatMatmul(set.down.tpe, base + set.downAt, gate, y.floats(first.toLong * dim), dim, hidden, m)
            biasRows(base, first, m, set.downBiasAt, y, dim)
      case (None, None, None) =>
        def product(t: TensorInfo, at: Long, in: DevPtr, to: DevPtr, rows: Int, cols: Int): Unit =
          if paired then tiles.paired(t.tpe, tables, groups.size, at, in, to, rows, cols)
          else for Group(base, first, m) <- groups do
            kernels.floatMatmul(t.tpe, base + at, in.floats(first.toLong * cols), to.floats(first.toLong * rows), rows, cols, m)
        product(set.gate, 0L, xs, g, hidden, dim)
        if !set.ungated then product(set.up, set.upAt, xs, u, hidden, dim)
        activateInner()
        product(set.down, set.downAt, g, y, dim, hidden)
    if !biased && set.bias.isDefined then for Group(base, first, rows) <- groups do
      biasRows(base, first, rows, set.downBiasAt, y, dim)
    for first <- 0 until n by MaxGridY do
      val m = Math.min(MaxGridY, n - first)
      val off = first.toLong * used * 4L
      val biases = if biased then routerTable + 2 * off else DevPtr.Null
      mix(set, m, used, y, shareTable + off, slotTable + off, out.floats(first.toLong * dim), adding, biases)

private object ExpertFfn:
  /** The most experts of a layer and the most experts a row uses, among which the device
    * chooses (ROUTE_MAX and ROUTE_USED in kernels.cu), and the most expert slots in a pass of
    * a few rows (EXPERT_SLOTS).
    */
  val MostExperts = 1024
  val MostUsed    = 32
  val MostSlots   = 256
