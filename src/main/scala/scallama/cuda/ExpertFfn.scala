package scallama.cuda

import scallama.backend.{Activation, ExpertRouting, Routes}
import scallama.Stretch
import scallama.cpu.ExpertSplit
import scallama.gguf.TensorInfo
import CudaBackend.{DevWeight, code}
import Kernels.{blocks, MaxRowsPerPass, RowsPerBlock, Warp}
import Products.Quantized
import GroupedSlots.Group

/** The feed-forward block of a mixture-of-experts layer on the device (`Backend.expertFfn`,
  * `Backend.expertBlock`).
  *
  * A few rows go slot by slot (`few`): a slot is one of a row's experts, and every product
  * finds its expert by a table of where the slots' experts are. Where every expert of the
  * layer is on the device to stay (`ExpertCache.table`), the device fills that table itself:
  * the router's scores stay there and a kernel takes each row's best. A layer is then seven
  * launches and nothing else (nine for several rows), so a decode step is launches from its
  * first to its last and can be given to the device ahead (`Foresight`). A partial pool
  * selects on the host for a few rows. For eligible batches the device chooses and sends
  * back just the IDs for cache accounting. On a hit for every slot it can also group them.
  * Resident slots run here alongside one weighted CPU mix per row. The forced upload path
  * reads scores, chooses on the host and brings missing experts to the card.
  *
  * Several rows often choose the same expert, and its weights are then read once for all
  * of them: a kernel puts the slots in the order of their experts (`expert_groups`), and the
  * products go by the groups of that order.
  *
  * Resident MXFP4 and K-quant batches can keep routing, grouping and products
  * on the device. Exact pairs also cover Q4_0. Where the exact pool cannot
  * hold all the weights the device sends its choices to the host for grouping.
  *
  * @param way what `SCALLAMA_EXPERTS` names to compare with: `host` (the host chooses in
  *            every layer), `slots` (several rows are not put in the order of their experts:
  *            every slot reads its expert for itself) or `by-use` (the host chooses and makes
  *            the groups whatever the rows: the engine before 27 November 2026)
  */
private final class ExpertFfn(driver: Driver, memory: DeviceMemory, kernels: Kernels, products: Products, expertStore: ExpertCache, way: Option[String]):
  import ExpertFfn.*
  import kernels.convert

  private val routerScores = memory.scratch() // router scores of an expert layer
  private val expertTables = memory.scratch() // groups, input row of each slot, slots and weights of each row
  private val expertInput  = memory.scratch() // floats in slot order or a quantized copy in input order
  private val expertGate   = memory.scratch() // gate products, then the activations
  private val expertUp     = memory.scratch()
  private val expertOut    = memory.scratch() // result of each slot
  private val expertHalf   = memory.scratch() // inputs of a batched expert product as float16
  private val groupTable   = memory.scratch() // the groups by place, then each place's row, then each slot's place
  private val rowForm      = memory.scratch() // the quantized rows, read by every expert of a row
  private val placeForm    = memory.scratch() // the same in the order of the groups
  private val innerForm    = memory.scratch() // the quantized inner activations of each slot

  private val tiles = ExpertTiles(kernels, products)
  private val routing = ExpertRouter(expertTables, tiles, expertStore, way)
  export tiles.eligible

  def trial(sample: ExpertBatchTrials.Sample, method: ExpertBatchTrials.Method): Unit =
    import sample.*
    groupProducts(x, n, set, used, Activation.Silu.code, out, false, picks, active, _ => places, candidate = Some(method))

  private val cpuMix = memory.scratch()
  private type IntegerProducts = Seq[KernelRows.Experts[kernels.Kernel]]

  /** `rows` rows of width `cols` in integer form, in one block of `scratch`. */
  private def form(scratch: memory.Scratch, rows: Int, cols: Int): Quantized =
    val scales = rows.toLong * (cols / Warp) * 4L
    val codes = rows.toLong * cols * kernels.codeBytes
    val values = scratch(codes + 2L * scales)
    Quantized(values, values + codes, values + codes + scales)

  /** The kernels of a layer's three products for a pass of `n` rows that are few. */
  private def fewRows(set: DevExperts, n: Int, used: Int): Option[IntegerProducts] =
    val few = !way.contains("by-use") && !products.isBatch(n) && n * used <= MostSlots && set.dim % Warp == 0 && set.hidden % Warp == 0
    Option.when(few)(Seq(set.gate, set.up, set.down).flatMap(t => kernels.integer.get(t.tpe).flatMap(_.experts))).filter(_.sizeIs == 3)

  /** `out` = the experts' mix for the `n` rows of `x`, which may be `out`. */
  def apply(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, out: DevPtr, policy: ExpertRouting = ExpertRouting()): Unit =
    require(ExpertRouter.supports(policy), s"unsupported CUDA expert routing $policy")
    fewRows(set, n, used) match
      case Some(integer) =>
        val rows = form(rowForm, n, set.dim)
        kernels.quantize.launch(blocks(set.dim / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, rows.values, rows.scales, rows.sums, set.dim)
        routedFew(x, rows, integer, n, router, set, used, activation, out, policy, adding = false)
      case None => expertStore.placement(set) match
        case Some(hybrid: expertStore.Hybrid) => splitPass(hybrid, x, None, n, router, set, used, activation, out, policy, adding = false)
        case _ => grouped(x, n, router, set, used, activation.code, out, policy)

  /** The whole sub-block for a few rows: write the normalized rows as floats into `via`
    * and in integer form, then add the experts' mix to `x`.
    * False, and nothing done, for a pass that the host groups.
    */
  def adding(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Activation, via: DevPtr, policy: ExpertRouting)(
      gain: DevPtr, dim: Int, eps: Float, shares: Int): Boolean =
    require(ExpertRouter.supports(policy), s"unsupported CUDA expert routing $policy")
    fewRows(set, n, used).exists { integer =>
      val rows = form(rowForm, n, set.dim)
      kernels.normQuantizeKeep.launch(if via == x then 1 else shares, n, 256)(x, gain, via, rows.values, rows.scales, rows.sums, dim, eps)
      routedFew(via, rows, integer, n, router, set, used, activation, x, policy, adding = true)
      true
    }

  private def routedFew(x: DevPtr, rows: Quantized, integer: IntegerProducts, n: Int, router: DevWeight, set: DevExperts,
      used: Int, act: Activation, out: DevPtr, policy: ExpertRouting, adding: Boolean): Unit =
    expertStore.placement(set) match
      case Some(hybrid: expertStore.Hybrid) => splitPass(hybrid, x, Some(rows -> integer), n, router, set, used, act, out, policy, adding)
      case _ => few(x, rows, n, router, set, used, act.code, integer, out, policy, adding)

  private def scoresOf(x: DevPtr, n: Int, router: DevWeight, set: DevExperts): DevPtr =
    val scores = routerScores(n.toLong * set.count * 4L)
    products.router(x, n, router, scores)
    scores

  private def splitPass(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[(Quantized, IntegerProducts)], n: Int, router: DevWeight,
      set: DevExperts, used: Int, act: Activation, out: DevPtr, policy: ExpertRouting, adding: Boolean): Unit =
    val tier = hybrid.tier
    val scores = scoresOf(x, n, router, set)
    val selected = if form.isEmpty && products.isBatch(n) then routing.partial(scores, n, set, used, policy, groupTable) else None
    selected match
      case Some(picked) =>
        val misses = tier.observe(set, picked.experts, n)
        val plan = for
          addresses <- Option.when(misses == 0)(picked.addresses(set, tier))
          // Count only the selected experts, just as groupProducts does.
          average = picked.experts.length.toDouble / addresses.count(_ != 0L)
          tile <- tiles.host(set, average, None, products.batched(n).isDefined)
        yield (tile, addresses)
        plan match
          case Some((tile, addresses)) =>
            tiled(x, n, scores, picked.upload(addresses), set, used, act.code, out, tile, policy, Some(picked))
            expertStore.taken(picked.experts.length, partial = true)
          case None => splitProducts(hybrid, x, form, n, set, used, act, out, adding, picked.read(), misses)
      case None =>
        val picks = routing.select(scores, n, set, used, policy)
        splitProducts(hybrid, x, form, n, set, used, act, out, adding, picks, tier.observe(set, picks.experts, n))

  private def splitProducts(hybrid: expertStore.Hybrid, x: DevPtr, form: Option[(Quantized, IntegerProducts)], n: Int,
      set: DevExperts, used: Int, act: Activation, out: DevPtr, adding: Boolean, picks: Routes, misses: Int): Unit =
    val tier = hybrid.tier
    val cpu = Option.when(misses > 0) {
      tier.admit(set, picks, n)((e, to) => expertStore.admit(set, e, to))
      ExpertSplit(picks, n, e => tier.address(set, e).isDefined)
    }.filter(s => s.cold.nonEmpty && tier.onProcessor(set, s))
    val cold = cpu.fold(0)(_.cold.length)
    expertStore.served(picks.experts.length - misses, cold, misses - cold)
    def address(e: Int): DevPtr = hybrid.address(set, e)
    def card(): Unit = form match
      case Some((rows, integer)) if cpu.isEmpty || n == 1 =>
        val chosen = cpu.fold(picks.experts)(s => s.card.map(picks.experts))
        if chosen.nonEmpty then
          val shares = cpu.fold(picks.weights)(s => s.card.map(picks.weights))
          val bases = routing.bases(chosen.length)
          routing.uploadSlots(bases, chosen, shares, address)
          fewProducts(rows, n, set, chosen.length / n, act.code, integer, out, adding, bases)
      case _ =>
        val active = cpu.fold(picks.experts.indices.toArray)(_.card)
        if active.nonEmpty then groupProducts(x, n, set, used, act.code, out, adding, picks, active,
          needed => needed.map(e => e -> address(e)).toMap, form.map(_._1))
    cpu match
      case None => card()
      case Some(split) =>
        val input = new Array[Float](n * set.dim)
        driver.download(x, input)
        val sum = tier.alongside(set, split, input, act)(card())
        if split.card.isEmpty && !adding then driver.upload(out, sum, sum.length)
        else
          val mix = cpuMix(sum.length * 4L)
          driver.upload(mix, sum, sum.length)
          kernels.add.launch(blocks(sum.length, 256), 1, 256)(out, mix, sum.length)

  /** A few rows: `used` slots a row, in the order of the row's choice.
    *
    * @param h    the rows as floats, for the router
    * @param rows the same rows as integer codes
    */
  private def few(h: DevPtr, rows: Quantized, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Int, integer: IntegerProducts, out: DevPtr, policy: ExpertRouting, adding: Boolean): Unit =
    val slots = n * used
    val scores = scoresOf(h, n, router, set)
    val bases = routing.bases(slots)
    routing.choosing(set, used) match
      case Some(table) => routing.route(scores, table, bases, set, n, used, policy)
      case None =>
        // The host chooses: the cache has to know, and brings the experts that are not there.
        val Routes(chosen, weights) = routing.select(scores, n, set, used, policy)
        val address = expertStore.locate(set, chosen.toIndexedSeq.distinct, replacing = true)
        routing.uploadSlots(bases, chosen, weights, address)
    fewProducts(rows, n, set, used, activation, integer, out, adding, bases)

  private def fewProducts(rows: Quantized, n: Int, set: DevExperts, used: Int, activation: Int, integer: IntegerProducts,
      out: DevPtr, adding: Boolean, bases: DevPtr): Unit =
    import set.{dim, hidden}
    val slots = n * used
    val threads = RowsPerBlock * Warp
    val shares = bases + slots * 8L
    val ids = shares + slots * 4L
    val g = expertGate(slots.toLong * hidden * 4L)
    val u = expertUp(slots.toLong * hidden * 4L)
    val y = expertOut(slots.toLong * dim * 4L)
    val Seq(gate, up, down) = integer
    val (inner, outer)      = (blocks(hidden, RowsPerBlock), blocks(dim, RowsPerBlock))
    val activated           = form(innerForm, slots, hidden)
    // Gate and up of one format are one launch: what lies between two is saved.
    val paired = set.gate.tpe == set.up.tpe
    val places =
      if n > 1 && n <= MaxRowsPerPass && !way.contains("slots") then
        // The slots in the order of their experts: an expert's weights are read once for its rows.
        val groups = groupTable(slots * 24L)
        val rowOf  = groups + slots * 16L
        val slotOf = rowOf + slots * 4L
        kernels.expertGroups.launch(1, 1, blocks(slots, Warp) * Warp)(ids, bases, groups, rowOf, slotOf, slots, used)
        val placed = form(placeForm, slots, dim)
        kernels.expertGatherForms.launch(blocks(dim / 16, 256), slots, 256)(rows.values, rows.scales, rows.sums, rowOf, placed.values, placed.scales, placed.sums, dim)
        if paired then gate.grouped.launch(2 * inner, slots, threads)(groups, 0L, set.upAt, placed.values, placed.scales, placed.sums, g, u, hidden, dim, inner)
        else
          gate.grouped.launch(inner, slots, threads)(groups, 0L, 0L, placed.values, placed.scales, placed.sums, g, g, hidden, dim, inner)
          up.grouped.launch(inner, slots, threads)(groups, set.upAt, set.upAt, placed.values, placed.scales, placed.sums, u, u, hidden, dim, inner)
        tiles.activate(set, activation, slots, g, u, activated, bases, groups)
        down.grouped.launch(outer, slots, threads)(groups, set.downAt, set.downAt, activated.values, activated.scales, activated.sums, y, y, dim, hidden, outer)
        slotOf
      else
        // Each slot reads its own expert. Slots of one row share its integer codes.
        if paired then gate.routed.launch(2 * inner, slots, threads)(bases, 0L, set.upAt, rows.values, rows.scales, rows.sums, g, u, hidden, dim, used, inner)
        else
          gate.routed.launch(inner, slots, threads)(bases, 0L, 0L, rows.values, rows.scales, rows.sums, g, g, hidden, dim, used, inner)
          up.routed.launch(inner, slots, threads)(bases, set.upAt, set.upAt, rows.values, rows.scales, rows.sums, u, u, hidden, dim, used, inner)
        tiles.activate(set, activation, slots, g, u, activated, bases)
        down.routed.launch(outer, slots, threads)(bases, set.downAt, set.downAt, activated.values, activated.scales, activated.sums, y, y, dim, hidden, 1, outer)
        DevPtr.Null
    mix(set, n, used, y, shares, places, out, adding, bases)

  /** A null table of bias addresses means any biases were already added per group. */
  private def mix(set: DevExperts, n: Int, used: Int, y: DevPtr, shares: DevPtr, places: DevPtr, out: DevPtr, adding: Boolean, bases: DevPtr): Unit =
    val add = if adding then 1 else 0
    val dim = set.dim
    if bases != DevPtr.Null && set.bias.isDefined then
      kernels.expertMixBias.launch(blocks(dim, 256), n, 256)(y, shares, places, out, dim, used, add, bases, set.downBiasAt)
    else kernels.expertMix.launch(blocks(dim, 256), n, 256)(y, shares, places, out, dim, used, add)

  private def grouped(x: DevPtr, n: Int, router: DevWeight, set: DevExperts, used: Int, activation: Int, out: DevPtr, policy: ExpertRouting): Unit =
    val scores = scoresOf(x, n, router, set)
    val slots = n.toLong * used
    val resident = if slots > MaxGridY || way.nonEmpty then None else
      for
        tile <- tiles.resident(set, slots)
        table <- routing.choosing(set, used)
      yield (tile, table)
    resident match
      case Some((tile, table)) => tiled(x, n, scores, table, set, used, activation, out, tile, policy)
      case None =>
        val picks = routing.select(scores, n, set, used, policy)
        groupProducts(x, n, set, used, activation, out, false, picks, picks.experts.indices.toArray,
          expertStore.locate(set, _, replacing = !products.isBatch(n)))

  /** Each expert gets enough groups of slots to hold its selection.
    * Keep the router order for the final sum and use the group order for
    * all three products. An empty group costs one block row and no reads.
    */
  private def tiled(x: DevPtr, n: Int, scores: DevPtr, table: DevPtr, set: DevExperts, used: Int, activation: Int, out: DevPtr,
      tile: tiles.Layout, policy: ExpertRouting, selected: Option[routing.Selection] = None): Unit =
    import set.{dim, hidden}
    val slots = n * used
    val total = slots.min(set.count + slots / tile.rows)
    // A partial pool already has shares and IDs in groupTable. Only a
    // resident batch needs space here for a second copy of the addresses.
    val prefix = if selected.isDefined then 0L else slots * 16L
    val bases = expertTables(prefix + slots * 16L + total * 16L)
    val shares = selected.fold(bases + slots * 8L)(_.shares)
    val ids = selected.fold(shares + slots * 4L)(_.ids)
    val groups = bases + prefix
    val ordered = groups + total * 16L
    val rowOf = ordered + slots * 8L
    val slotOf = rowOf + slots * 4L
    if selected.isEmpty then routing.route(scores, table, bases, set, n, used, policy)
    kernels.expertTiles.launch(set.count, 1, 256)(ids, table, groups, ordered, rowOf, slotOf, slots, used, tile.rows)
    val g = expertGate(slots.toLong * hidden * 4L)
    val u = expertUp(slots.toLong * hidden * 4L)
    val y = expertOut(slots.toLong * dim * 4L)
    tile match
      case tiles.Pairs =>
        val rows = expertInput(slots.toLong * dim * 4L)
        kernels.expertGather.launch(blocks(dim, 256), slots, 256)(x, rowOf, rows, dim)
        tiles.paired(set.gate.tpe, groups, total, 0L, rows, g, hidden, dim)
        tiles.paired(set.up.tpe, groups, total, set.upAt, rows, u, hidden, dim)
        activateRows(set, activation, slots, g, u, ordered)
        tiles.paired(set.down.tpe, groups, total, set.downAt, g, y, dim, hidden)
      case plan: tiles.Plan =>
        val rows = form(expertInput, n, dim)
        kernels.quantize.launch(blocks(dim / Warp, RowsPerBlock), n, RowsPerBlock * Warp)(x, rows.values, rows.scales, rows.sums, dim)
        val q = products.quantized(slots, dim.max(hidden))
        kernels.expertGatherForms.launch(blocks(dim / 16, 256), slots, 256)(rows.values, rows.scales, rows.sums, rowOf, q.values, q.scales, q.sums, dim)
        plan.multiply(set, groups, total, q, g, u, y)(tiles.activate(set, activation, slots, g, u, q, ordered))
    mix(set, n, used, y, shares, slotOf, out, false, bases)

  /** Bias addresses in group order, where the bias has not already been added. */
  private def activateRows(set: DevExperts, activation: Int, slots: Int, g: DevPtr, u: DevPtr, bases: DevPtr): Unit =
    val hidden = set.hidden
    if set.bias.isDefined && bases != DevPtr.Null then for first <- 0 until slots by MaxGridY do
      val offset = first.toLong * hidden
      kernels.expertGatedBias.launch(blocks(hidden, 256), Math.min(MaxGridY, slots - first), 256)(
        g.floats(offset), u.floats(offset), hidden, activation, bases + first * 8L, set.gateBiasAt, set.upBiasAt)
    else kernels.gated.launch(blocks(slots.toLong * hidden, 256), 1, 256)(g, u, slots * hidden, activation)

  private def groupProducts(x: DevPtr, n: Int, set: DevExperts, used: Int, activation: Int, out: DevPtr, adding: Boolean,
      picks: Routes, active: Array[Int], locate: Seq[Int] => Map[Int, DevPtr], prepared: Option[Quantized] = None, candidate: Option[ExpertBatchTrials.Method] = None): Unit =
    import set.{dim, hidden}
    val Routes(chosen, weights) = picks
    // A slot per (row, expert) pair, ordered by expert, so that the rows of an expert follow
    // each other. Pair `p` is use `p % used` of row `p / used`.
    val slots = active.length
    val all = n * used
    val layout = GroupedSlots(chosen, active, used)
    import layout.{served, slotOf, slotRow}
    val integer = Seq(set.gate, set.up, set.down).map(t => kernels.integer.get(t.tpe).flatMap(_.experts)) match
      case Seq(Some(gate), Some(up), Some(down)) if hidden % Warp == 0 => Some((gate, up, down))
      case _                                                           => None
    val mx = Seq(set.gate, set.up, set.down).forall(_.tpe == scallama.gguf.GgmlType.MXFP4) && integer.isDefined
    val measured = mx && served.exists(s => products.isBatch(s.until - s.from))
    // On the host we know how many experts actually got slots. On the
    // device, reading that number back would serialize the entire layer.
    val avgRows = if served.isEmpty then 0.0 else slots.toDouble / served.length
    val blasBatched = products.batched(n)
    val grid = if !mx && (products.isBatch(n) || candidate.isDefined) then
      tiles.host(set, avgRows, candidate, blasBatched.isDefined)
    else None
    val useSmallInt = !mx && blasBatched.isDefined && grid.isEmpty && integer.isDefined && avgRows <= MaxRowsPerPass
    val batched = blasBatched.filterNot(_ => mx || grid.isDefined || useSmallInt)
    candidate.foreach {
      case ExpertBatchTrials.Method.Group(width) => require(grid.exists(_.rows == width), s"missing grouped tile for $width rows")
      case ExpertBatchTrials.Method.Blas => require(batched.isDefined, "missing cuBLAS product for grouped trial")
    }

    // An exact partial pool needs only one live address. Its other tables (gather,
    // inverse permutation, original shares) are identical to the all-resident path.
    val exact = expertStore.placement(set).collect { case stream: expertStore.ExactStream => stream }
    val paired = exact.isEmpty && integer.isEmpty && batched.isEmpty && grid.isEmpty && tiles.pairs(set)
    val groups = if exact.isDefined then Seq.empty else
      val address = locate(served.map(_.value))
      val perGroup =
        if paired then Kernels.PairInputs
        else if measured || batched.isDefined then Int.MaxValue
        else grid.fold(MaxRowsPerPass)(_.rows)
      for Stretch(expert, from, until) <- served; first <- from until until by perGroup yield Group(address(expert), first, Math.min(perGroup, until - first))

    // Where every slot's expert is, in the order of the groups and in the router's: the biases
    // are added by the activation and the sum (`expert_gated_bias`, `expert_mix_bias`). Not
    // where the processor serves some slots: those point at a row of zeros.
    val biased = set.bias.isDefined && groups.nonEmpty && slots == all
    val longs = layout.descriptors(groups, biased)
    val tables      = expertTables(longs.length * 8L + slots * 4L + all * 8L)
    val placeTable  = tables + groups.length * 16L
    val routerTable = placeTable + (if biased then slots * 8L else 0L)
    val rowTable    = tables + longs.length * 8L
    val slotTable   = rowTable + slots * 4L
    val shareTable  = slotTable + all * 4L
    if longs.nonEmpty then driver.upload(tables, longs)
    driver.upload(rowTable, slotRow)
    driver.upload(slotTable, slotOf)
    driver.upload(shareTable, weights, all)

    val g  = expertGate(slots.toLong * hidden * 4L)
    val u  = expertUp(slots.toLong * hidden * 4L)
    val y = expertOut((slots.toLong + (if slots < all then 1 else 0)) * dim * 4L)
    if slots < all then driver.zero(y.floats(slots.toLong * dim), dim * 4L)
    lazy val xs =
      val gathered = expertInput(slots.toLong * dim * 4L)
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
    // When several experts use a row, quantize it once and permute its smaller
    // representation. A partial pool can have fewer slots than input rows.
    def integerInputs(): Quantized =
      val q = products.quantized(slots, Math.max(dim, hidden))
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
      case _ if grid.isDefined => grid.foreach { tile =>
        val q = integerInputs()
        tile.multiply(set, tables, groups.length, q, g, u, y)(activateQuantized(q))
      }
      case (Some(gemm), _, _) =>
        val half = expertHalf(slots.toLong * Math.max(dim, hidden) * 2L)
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
        // One launch per product for all groups; paired gate+up shares one launch when same format.
        val q = integerInputs()
        def runGrouped(kernel: kernels.Kernel, o0: Long, o1: Long, y0: DevPtr, y1: DevPtr, r: Int, c: Int, pair: Boolean): Unit =
          val b0 = blocks(r, RowsPerBlock)
          for first <- 0 until groups.length by MaxGridY do
            val m = Math.min(MaxGridY, groups.length - first)
            kernel.launch(if pair then 2 * b0 else b0, m, threads)(tables + first * 16L, o0, o1, q.values, q.scales, q.sums, y0, y1, r, c, b0)
        if set.gate.tpe == set.up.tpe then runGrouped(gate.grouped, 0L, set.upAt, g, u, hidden, dim, pair = true)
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
            kernels.floatMatmul(set.up.tpe, base + set.upAt, in, up, hidden, dim, m)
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
        product(set.up, set.upAt, xs, u, hidden, dim)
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
  /** Most experts of a layer, and most that a row uses, among which the device chooses
    * (ROUTE_MAX and ROUTE_USED in kernels.cu), and most slots of a pass of a few rows
    * (EXPERT_SLOTS).
    */
  val MostExperts = 1024
  val MostUsed    = 32
  val MostSlots   = 256
  val MaxGridY = 65535
