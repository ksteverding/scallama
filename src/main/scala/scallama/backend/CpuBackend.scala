package scallama.backend

import scallama.{loop, soften, sumOf, VectorModule}
import scallama.cpu.DenseProducts
import scallama.gguf.{Dequant, GgmlType, TensorInfo}
import scallama.model.Architecture
import scala.annotation.unroll

/** Reference backend on JVM arrays. By default weights are decoded to floats at load.
  * A dense split supplies a product team and keeps its matrix weights in their mapped form.
  *
  * The scalar reductions define the reference answers for GPU kernels.
  * With the vector module, batched products keep that reduction order in
  * each lane. `preparing` reports the bytes of weights loaded.
  */
open class CpuBackend(@unroll kvCacheType: KvCacheType = KvCacheType.Auto, @unroll preparing: Preparing = Preparing.Silent,
    @unroll products: Option[DenseProducts] = None, @unroll parallelGateFrom: Int = Int.MaxValue) extends Backend:
  override private[scallama] def widthIndependent: Boolean = true
  import CpuBackend.*

  type Buf     = Array[Float]
  type Weight  = Matrix
  type KvCache = Kv
  type Experts = ExpertSet
  type Memory  = DeltaMemory

  val name = "cpu"

  private val hostAttention = CpuAttention()
  private val batch = CpuBatch()
  private val mixtures = CpuExperts()
  def close(): Unit =
    hostAttention.close()
    batch.close()
    mixtures.close()
    products.foreach(_.close())

  private[backend] def mappedProducts: Boolean = products.nonEmpty
  def alloc(elems: Int): Buf        = new Array[Float](elems)
  def weight(t: TensorInfo): Weight =
    preparing.advanced(Preparing.Step.Weights, t.data.byteSize())
    if products.nonEmpty && t.shape.length == 2 then Matrix.mapped(t) else Matrix(Dequant.all(t), t.rows, t.cols)

  /** The format of the caches: the processor's floats unless the 8-bit cache was asked for.
    * The engine's choice (`KvCacheType.Auto`) is the floats here, for the processor does not
    * say how much memory it has (`deviceMemory`).
    */
  override val kvChoice: KvChoice = KvChoice.asked(kvCacheType)

  override def kvCache(layout: KvLayout): KvCache = kvFormat match
    case KvCacheType.Q8 => Kv(IArray.empty, IArray.empty, layout, Some(CpuQ8Kv(layout)))
    case _ =>
      def layers = IArray.from(layout.layers.map(l => new Array[Float](Math.multiplyExact(l.width, l.capacity))))
      Kv(layers, layers, layout)

  override def growsKv: Boolean = true

  override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
    CpuPlainKv.grow(cache, wanted, rows, kvCache, kvCacheBytes)

  override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit = CpuPlainKv.copy(from, to, rows)
  override private[scallama] def windowRows(cache: KvCache, end: Int): Option[WindowRows[KvCache]] = CpuPlainKv.window(cache, end)

  override def cutsKv: Boolean = true

  override def cutKv(cache: KvCache, keep: Int, drop: Int, used: Int): Unit = CpuPlainKv.cut(cache, keep, drop, used)

  override def poolKv(cache: KvCache, pool: Option[KvPool]): Unit =
    require(cache.paging.isEmpty, "only a plain cache is given a pool")
    pool.foreach(p => require(p.fits(cache.layout), "a pool fits the layers and positions of the cache"))
    cache.pool = pool

  override def outKv(layout: KvLayout): KvOut[KvCache, Buf] = CpuKvOut(layout)

  override def turnKv(cache: KvCache, layer: Int, row0: Int, rows: Int, kvHeads: Int, headDim: Int, rotation: Rotation, by: Int): Unit =
    CpuPlainKv.turn(cache, layer, row0, rows, kvHeads, headDim, rotation, by)

  override def kvCacheBytes(layout: KvLayout): Long = kvFormat match
    case KvCacheType.Q8 => layout.layers.foldLeft(0L)((sum, l) => Math.addExact(sum, Math.multiplyExact(2L, CpuQ8Kv.layerBytes(l))))
    case _ => Math.multiplyExact(layout.elements, 8L)

  override def supportsPagedKv: Boolean = true

  override def pagedKvCache(layout: KvLayout): KvCache =
    Kv(IArray.empty, IArray.empty, layout, paging = Some(CpuPagedKv(layout, kvFormat, kvCache)))

  override def prepareKvAppend(cache: KvCache, from: Int, until: Int, optional: Boolean): Unit = cache.paging.foreach(_.table.prepare(from, until))
  override def truncateKv(cache: KvCache, keep: Int): Unit = cache.paging.foreach(_.table.truncate(keep))
  override def shareKvPrefix(source: KvCache, target: KvCache, tokens: Int): Unit =
    target.paging.get.shareFrom(source.paging.get, tokens)

  override def physicalKvBytes(caches: Seq[KvCache]): Long =
    KvPages.unique(caches.map(_.paging.get.table)).iterator.map(_.planeBytes).sum

  def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo): Experts =
    demandExpertKernel(gate, None)
    ExpertSet(gate, up, down)

  override def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int): Experts =
    experts(gate, up, down, used, None)

  override def experts(gate: TensorInfo, up: TensorInfo, down: TensorInfo, used: Int, bias: Option[ExpertBias[Weight]]): Experts =
    val set = ExpertSet(gate, up, down, bias)
    require(used > 0 && used <= set.count, s"a row uses $used of ${set.count} experts")
    demandExpertKernel(gate, bias)
    set

  def fusedExperts(gateUp: TensorInfo, down: TensorInfo, used: Int, downScale: Option[IArray[Float]], choice: Option[TensorInfo]): Experts =
    val set = ExpertSet(gateUp, gateUp, down, fused = true, downScale = downScale, choice = choice.map(t => IArray.unsafeFromArray(Dequant.all(t))))
    require(used > 0 && used <= set.count, s"a row uses $used of ${set.count} experts")
    demandExpertKernel(gateUp, None)
    set

  /** `CpuExperts` takes its vector kernel for a biased set or MXFP4 experts, and that kernel is
    * written against the module. A scalar routed model, whose experts are F32 and unbiased,
    * keeps the module out of the JVM. The check is at registration, which a draft loaded on
    * this backend also passes before generation rather than in the middle of a request.
    */
  private def demandExpertKernel(gate: TensorInfo, bias: Option[ExpertBias[Weight]]): Unit =
    if bias.nonEmpty || gate.tpe == GgmlType.MXFP4 then
      VectorModule.demand(VectorModule.Place.Processor(products = false, experts = true), "this model")

  def write(dst: Buf, src: Array[Float], elems: Int): Unit = System.arraycopy(src, 0, dst, 0, elems)
  override def lookUp(table: TensorInfo, rows: Array[Int], n: Int, out: Buf): Unit = loop(n)(i => Dequant.row(table, rows(i), out, i * table.cols))
  def read(src: Buf, offset: Int, dst: Array[Float]): Unit = System.arraycopy(src, offset, dst, 0, dst.length)
  def copy(src: Buf, srcOffset: Int, dst: Buf, dstOffset: Int, elems: Int): Unit =
    System.arraycopy(src, srcOffset, dst, dstOffset, elems)

  def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
    for (w, out) <- products do
      (w.stored, this.products) match
        case (Some(tensor), Some(kernel)) => kernel(tensor, x, n, out)
        case _ => batch.multiply(x, n, w, out)

  def rmsNorm(x: Buf, gain: Weight, n: Int, dim: Int, eps: Float, out: Buf, first: Int): Unit =
    val g = gain.data
    loop(n) { r =>
      val row = (first + r) * dim
      val mean = dot(x, row, x, row, dim) / dim + eps
      val squaredRms = if mean.isFinite then mean.toDouble else scallama.dot(x, row, x, row, dim) / dim + eps
      val scale = (1.0 / Math.sqrt(squaredRms)).toFloat
      loop(dim)(i => out(row + i) = x(row + i) * scale * g(i))
    }

  def layerNorm(x: Buf, gain: Weight, bias: Weight, n: Int, dim: Int, eps: Float, out: Buf): Unit =
    val g = gain.data
    val b = bias.data
    loop(n) { r =>
      val row      = r * dim
      val mean     = sumOf(dim)(i => x(row + i)) / dim
      val variance = sumOf(dim)(i => (x(row + i) - mean) * (x(row + i) - mean)) / dim
      val scale    = 1.0 / Math.sqrt(variance + eps)
      loop(dim)(i => out(row + i) = ((x(row + i) - mean) * scale).toFloat * g(i) + b(i))
    }

  def memory(layers: Int, size: MemorySize): Memory = DeltaMemory(IArray.fill(layers)(new Array[Float](size.matrices)), IArray.fill(layers)(new Array[Float](size.window)), new Array[Float](size.history))

  def clear(memory: Memory): Unit = memory.planes.foreach(java.util.Arrays.fill(_, 0f))

  def remember(from: Memory, to: Memory): Unit =
    for (source, target) <- from.planes.zip(to.planes) do System.arraycopy(source, 0, target, 0, source.length)
  private[scallama] def remember(from: Memory, to: Memory, part: MemorySize): Unit = from.copyTo(to, part)

  private val streams = CpuStreams((w, x, rows, out) => matmul(x, rows)(w -> out))
  override private[scallama] val loopOps: Option[CpuLoop] = Some(CpuLoop((w, x, rows, out) => matmul(x, rows)(w -> out)))
  // The processor implements streams itself; it does not go through `StreamOps`.
  override def hasStreams: Boolean = true
  override private[scallama] def pairStreams(x: Buf, streams: Buf, embedding: Weight, hidden: Weight, first: Int, n: Int,
      size: StreamSize, eps: Float, out: Buf): Unit =
    import size.{dim, width, count}
    val e = new Array[Float](n * dim)
    val h = streams.slice(first * width, (first + n) * width)
    rmsNorm(x, embedding, n, dim, eps, e)
    rmsNorm(h, hidden, n, width, eps, h)
    loop(n * count) { j =>
      System.arraycopy(e, j / count * dim, out, 2 * j * dim, dim)
      System.arraycopy(h, j * dim, out, (2 * j + 1) * dim, dim)
    }

  override def spread(x: Buf, n: Int, size: StreamSize, state: Buf): Unit = streams.spread(x, n, size, state)
  override def mixStreams(state: Buf, n: Int, size: StreamSize, eps: Float, mixer: StreamMixer[Weight], mixed: Buf, into: Buf): Unit =
    streams.mix(state, n, size, eps, mixer, mixed, into)
  override private[scallama] def addSharedToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf, expert: Buf, gate: Buf): Unit =
    gateBy(expert, gate, n, size.dim)
    add(out, expert, n * size.dim)
    addToStreams(state, n, size, out, shares)
  override def addToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf): Unit = streams.add(state, n, size, out, shares)
  override def ngramInput(state: Buf, rows: Buf, n: Int, runs: Seq[Continued], size: StreamSize, eps: Float, weights: NgramWeights[Weight], kernel: Int, dilation: Int): Unit =
    streams.ngrams(state, rows, n, runs.map(run => run.memory.history -> run.span), size, eps, weights, kernel, dilation)

  // The processor chooses blocks itself; it does not go through `StreamOps`.
  override def choosesBlocks: Boolean = true
  private def turning(choice: BlockChoice, turn: BlockTurn, places: Option[BlockPlaces])(x: Array[Float], span: Span, heads: Int, ofBlocks: Boolean): Unit =
    rope(x, span, heads, choice.dim, if ofBlocks && places.isEmpty then turn.blocks else turn.rows, turn.pairing, places.map(p => if ofBlocks then p.firsts else p.rows))
  override def keepBlockKeys(keys: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, eps: Float, turn: BlockTurn,
      places: Option[BlockPlaces]): Unit =
    CpuBlocks.keep(keys, run.memory.maps(slot), run.memory.inputs(slot), run.span, choice, keyGain.data, eps, turning(choice, turn, places))
  override def chooseBlocks(keys: Buf, queries: Buf, run: Continued, slot: Int, choice: BlockChoice, keyGain: Weight, queryGain: Weight, eps: Float,
      turn: BlockTurn, chosen: Buf, places: Option[BlockPlaces]): Unit =
    CpuBlocks.choose(keys, queries, run.memory.maps(slot), run.memory.inputs(slot), run.span, choice, keyGain.data, queryGain.data, eps,
      turning(choice, turn, places), chosen)
  override def attendChosen(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, chosen: Buf, choice: BlockChoice, out: Buf): Unit =
    require(cache.paging.isEmpty && !cache.layout.compact, "the processor reads chosen blocks from a cache that holds every position")
    val width = cache.layout.layers(layer).width
    import CpuBlocks.Plane
    val (keys, values) = cache.packed.fold((Plane.Floats(cache.k(layer), width), Plane.Floats(cache.v(layer), width))) { packed =>
      (Plane.Bytes(packed.k(layer), width), Plane.Bytes(packed.v(layer), width))
    }
    CpuBlocks.attend(q, keys, values, span, heads, kvHeads, headDim, scale, chosen, choice, out)

  def deltaNet(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, runs: Seq[Continued], slot: Int, weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit =
    for Continued(memory, span) <- runs do deltaRun(mixed, gate, beta, alpha, span, memory.maps(slot), memory.inputs(slot), weights, shape, eps, out)

  /** The rows of one stretch, with the matrices `maps` and the last `inputs` of its layer. */
  private def deltaRun(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, span: Span, maps: Array[Float], inputs: Array[Float], weights: DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit =
    import shape.*
    val taps           = weights.taps.data
    val mixedNow       = new Array[Float](mixedDim) // queries, keys and values of the row, after the convolution
    val read           = new Array[Float](headDim)
    def silu(v: Double): Double = v / (1.0 + Math.exp(-v))
    /** Brings `count` vectors of `headDim` from `at` on to length one. */
    def unitLength(at: Int, count: Int): Unit =
      loop(count) { head =>
        val from  = at + head * headDim
        val scale = 1.0 / Math.sqrt(sumOf(headDim)(i => mixedNow(from + i).toDouble * mixedNow(from + i)) + eps)
        loop(headDim)(i => mixedNow(from + i) = (mixedNow(from + i) * scale).toFloat)
      }
    loop(span.n) { t =>
      val row = span.row0 + t
      // The convolution: the last taps are the row itself, the ones before it the rows before.
      loop(mixedDim) { c =>
        val earlier = sumOf(kernel - 1)(j => inputs(j * mixedDim + c).toDouble * taps(c * kernel + j))
        mixedNow(c) = silu(earlier + mixed(row * mixedDim + c).toDouble * taps(c * kernel + kernel - 1)).toFloat
      }
      advanceHistory(inputs, mixed, row * mixedDim, mixedDim, kernel)
      unitLength(0, 2 * keyHeads)
      loop(valueHeads) { h =>
        val (query, key) = ((h % keyHeads) * headDim, keyDim + (h % keyHeads) * headDim)
        val share        = 1.0 / (1.0 + Math.exp(-beta(row * valueHeads + h)))
        val softplus     = { val l = alpha(row * valueHeads + h).toDouble + weights.decayBias.data(h); if l > 40.0 then l else Math.log1p(Math.exp(l)) }
        val decay        = Math.exp(softplus * weights.decayFactor.data(h)).toFloat
        // The matrix of a head is kept by columns: one column per component of the value.
        loop(headDim) { col =>
          val column = (h * headDim + col) * headDim
          val stored = sumOf(headDim)(i => maps(column + i).toDouble * mixedNow(key + i))
          val error  = ((mixedNow(2 * keyDim + h * headDim + col) - decay * stored) * share).toFloat
          loop(headDim)(i => maps(column + i) = decay * maps(column + i) + mixedNow(key + i) * error)
          read(col) = (sumOf(headDim)(i => maps(column + i).toDouble * mixedNow(query + i)) / Math.sqrt(headDim)).toFloat
        }
        val at    = row * valueDim + h * headDim
        val scale = 1.0 / Math.sqrt(sumOf(headDim)(i => read(i).toDouble * read(i)) / headDim + eps)
        def opened(g: Double) = if sigmoidGate then 1.0 / (1.0 + Math.exp(-g)) else silu(g)
        loop(headDim)(i => out(at + i) = (read(i) * scale * weights.gain.data(i) * opened(gate(at + i))).toFloat)
      }
    }

  def hadamard(x: Buf, n: Int, width: Int, block: Int, signs: Option[Weight], out: Buf): Unit =
    require(supportsHadamardBlock(block) && width % block == 0, s"a Hadamard block of $block in rows of $width")
    loop(n * width)(i => out(i) = signs.fold(x(i))(s => x(i) * s.data(i % width)))
    loop(n * width / block)(b => Hadamard.turn(out, b * block, block))

  def columns(src: Buf, n: Int, width: Int, from: Int, count: Int, dst: Buf): Unit =
    loop(n)(row => System.arraycopy(src, row * width + from, dst, row * count, count))

  def unzip(pairs: Buf, units: Int, width: Int, first: Buf, second: Buf): Unit =
    loop(units) { u =>
      System.arraycopy(pairs, 2 * u * width, first, u * width, width)
      System.arraycopy(pairs, (2 * u + 1) * width, second, u * width, width)
    }

  def gateBy(x: Buf, gate: Buf, units: Int, width: Int): Unit =
    loop(units) { u =>
      val share = 1.0 / (1.0 + Math.exp(-gate(u)))
      loop(width)(i => x(u * width + i) = (x(u * width + i) * share).toFloat)
    }

  def spectrogram(samples: Buf, frames: Int, hop: Int, size: Int, window: Weight, filters: Weight, bands: Int, loudness: Loudness, out: Buf): Unit =
    CpuSpectrogram(samples, frames, hop, size, window.data, filters.data, bands, loudness, out)

  def rowConv(x: Buf, n: Int, width: Int, taps: Weight, kernel: Int, behind: Int, out: Buf): Unit =
    loop(n * width) { i =>
      val (t, c) = (i / width, i % width)
      out(i) = sumOf(kernel) { j =>
        val row = t + j - behind
        if row < 0 || row >= n then 0.0 else x(row * width + c).toDouble * taps.data(c * kernel + j)
      }.toFloat
    }

  def attendByDistance(q: Buf, toDistances: Buf, k: Buf, v: Buf, distances: Buf, n: Int, how: ByDistance, gain: Option[Weight], out: Buf): Unit =
    import how.{ahead, back, cap, headDim, heads, offset}
    val width = heads * headDim
    loop(n * heads) { unit =>
      val (i, head)     = (unit / heads, unit % heads * headDim)
      val (at, first)   = (i * width + head, Math.max(0, i - back))
      val shares = Array.tabulate(Math.min(n - 1, i + ahead) - first + 1) { s =>
        val (key, distance) = ((first + s) * width + head, (offset + i - first - s) * width + head)
        val score = how.scale * sumOf(headDim)(d => gain.fold(1.0)(_.data(d).toDouble) * (q(at + d).toDouble * k(key + d) + toDistances(at + d).toDouble * distances(distance + d)))
        cap.fold(score)(most => most * Math.tanh(score / most))
      }
      soften(shares)
      loop(headDim)(d => out(at + d) = sumOf(shares.length)(s => shares(s) * v((first + s) * width + head + d)).toFloat)
    }

  def shortConv(bcx: Buf, runs: Seq[Continued], slot: Int, taps: Weight, dim: Int, kernel: Int, out: Buf): Unit =
    require(kernel > 0, s"short convolution needs a positive tap count, got $kernel")
    val products = new Array[Float](dim) // b · x of the row
    for Continued(_, span) <- runs if !span.causal do
      def product(t: Int, c: Int): Double =
        if t < 0 || t >= span.n then 0.0 else bcx((span.row0 + t) * 3 * dim + c).toDouble * bcx((span.row0 + t) * 3 * dim + 2 * dim + c)
      loop(span.n) { t =>
        loop(dim) { c =>
          val around = sumOf(kernel)(j => product(t + j - (kernel - 1) / 2, c) * taps.data(c * kernel + j))
          out((span.row0 + t) * dim + c) = (bcx((span.row0 + t) * 3 * dim + dim + c) * around).toFloat
        }
      }
    for Continued(memory, span) <- runs if span.causal do
      val kept = memory.inputs(slot)
      loop(span.n) { t =>
        val row = (span.row0 + t) * 3 * dim
        loop(dim) { c =>
          products(c) = bcx(row + c) * bcx(row + 2 * dim + c)
          val earlier = sumOf(kernel - 1)(j => kept(j * dim + c).toDouble * taps.data(c * kernel + j))
          out((span.row0 + t) * dim + c) = (bcx(row + dim + c) * (earlier + products(c).toDouble * taps.data(c * kernel + kernel - 1))).toFloat
        }
        advanceHistory(kept, products, 0, dim, kernel)
      }

  private def advanceHistory(history: Buf, current: Buf, at: Int, width: Int, kernel: Int): Unit =
    if kernel > 1 then
      val kept = (kernel - 2) * width
      System.arraycopy(history, width, history, 0, kept)
      System.arraycopy(current, at, history, kept, width)

  def addBias(x: Buf, bias: Weight, n: Int, dim: Int): Unit =
    val b = bias.data
    loop(n)(r => loop(dim)(i => x(r * dim + i) += b(i)))

  override private[scallama] def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation, packed: Boolean): Unit =
    super.prepareQueries(q, span, heads, headDim, norm, eps, rotation, packed)
    if packed && KvCacheType.rotatesQ8(headDim) then CpuQ8Kv.rotate(q, span.row0 * heads * headDim, span.n * heads * headDim)

  def rope(x: Buf, span: Span, heads: Int, headDim: Int, frequencies: Array[Double], pairing: RopePairing, positions: Option[AxisPositions]): Unit =
    val split = pairing.splitPairs(headDim)
    val lead = split.getOrElse(0)
    // The two components pair `i` of a head vector rotates together: the leading pairs lie
    // `lead` apart, the others side by side.
    def first(i: Int): Int = if i < lead then i else 2 * i
    def apart(i: Int): Int = if i < lead then lead else 1
    /** How far row `t` turns pair `i`: by its place in the sequence, or on the pair's own axis. */
    def angle(t: Int, i: Int): Double = positions match
      case None                                          => (span.pos0 + t) * frequencies(i)
      case Some(AxisPositions(at, axes)) if axes(i) >= 0 => at(3 * t + axes(i)) * frequencies(i)
      case Some(_)                                       => 0.0
    for t <- 0 until span.n; i <- 0 until split.getOrElse(headDim / 2) do
      val (cos, sin) = (Math.cos(angle(t, i)).toFloat, Math.sin(angle(t, i)).toFloat)
      loop(heads) { h =>
        val a        = ((span.row0 + t) * heads + h) * headDim + first(i)
        val b        = a + apart(i)
        val (xa, xb) = (x(a), x(b))
        x(a) = xa * cos - xb * sin
        x(b) = xa * sin + xb * cos
      }

  override def storeKeysValues(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf, kvHeads: Int, headDim: Int,
      keyNorm: Option[Weight], valueNorm: Option[Weight], eps: Float, rotation: Rotation): Unit =
    // A shared projection needs two independent inputs before the first in-place normalization.
    if k eq v then
      val width = kvHeads * headDim
      val keys = java.util.Arrays.copyOfRange(k, span.row0 * width, (span.row0 + span.n) * width)
      super.storeKeysValues(cache, layer, span.copy(row0 = 0), keys, keys.clone(), kvHeads, headDim, keyNorm, valueNorm, eps, rotation)
    else super.storeKeysValues(cache, layer, span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)

  def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
    CpuPagedKv.store(cache, layer, span, k, v)

  override def attend(q: Buf, k: Buf, v: Buf, out: Buf, layer: Int, sequences: Seq[Sequence], heads: Int, kvHeads: Int, headDim: Int,
      frequencies: Array[Double], pairing: RopePairing, queryNorm: Option[Weight], keyNorm: Option[Weight], valueNorm: Option[Weight],
      eps: Float, scale: Float, window: Int, sinks: Option[Weight], cap: Option[Float]): Unit =
    CpuAttention.checkHeadGroups(heads, kvHeads)
    sequences.foreach(s => CpuAttention.checkCapacity(s.cache, layer, s.span, window))
    super.attend(q, k, v, out, layer, sequences, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm,
      eps, scale, window, sinks, cap)

  def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float, window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
    hostAttention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)

  override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, headDim: Int, scale: Float, out: Buf): Unit =
    for span <- spans if span.n > 0 do CpuBatch.attend(q, k, v, span, heads, headDim, scale, out)

  def add(x: Buf, y: Buf, elems: Int): Unit              = loop(elems)(i => x(i) += y(i))
  def scale(x: Buf, factor: Float, elems: Int): Unit     = loop(elems)(i => x(i) *= factor)
  def gridConv(x: Buf, columns: Int, rows: Int, width: Int, taps: Weight, out: Buf): Unit =
    loop(rows * columns) { cell =>
      val (row, column) = (cell / columns, cell % columns)
      loop(width) { c =>
        out(cell * width + c) = sumOf(9) { tap =>
          val (y, x0) = (row + tap / 3 - 1, column + tap % 3 - 1)
          if y < 0 || y >= rows || x0 < 0 || x0 >= columns then 0.0 else x((y * columns + x0) * width + c).toDouble * taps.data(c * 9 + tap)
        }.toFloat
      }
    }

  def halvingConv(x: Buf, rows: Int, columns: Int, in: Int, taps: Weight, out: Int, perChannel: Boolean, offset: Int, made: Int, y: Buf): Unit =
    val halved = (columns + 1) / 2
    loop(made * halved) { cell =>
      val (j, p) = (cell / halved, cell % halved)
      loop(out) { o =>
        y(cell * out + o) = sumOf(9) { tap =>
          val (row, column) = (2 * j + offset + tap / 3, 2 * p - 1 + tap % 3)
          val at            = (row * columns + column) * in
          if row < 0 || row >= rows || column < 0 || column >= columns then 0.0
          else if perChannel then x(at + o).toDouble * taps.data(o * 9 + tap)
          else sumOf(in)(c => x(at + c).toDouble * taps.data((o * 9 + tap) * in + c))
        }.toFloat
      }
    }

  def clamp(x: Buf, low: Float, high: Float, elems: Int): Unit = loop(elems)(i => x(i) = Math.clamp(x(i), low, high))
  def softCap(x: Buf, cap: Float, elems: Int): Unit      = loop(elems)(i => x(i) = cap * Math.tanh(x(i) / cap).toFloat)
  def activate(x: Buf, elems: Int, a: Activation): Unit  = CpuBatch.activate(elems)(i => x(i) = a(x(i)))
  def gated(gate: Buf, up: Buf, elems: Int, a: Activation): Unit =
    products match
      case Some(team) if elems >= parallelGateFrom => team.gated(gate, up, elems, a, parallel = true)
      case Some(_) => loop(elems)(i => gate(i) = a.gated(gate(i), up(i)))
      case None    => CpuBatch.activate(elems)(i => gate(i) = a.gated(gate(i), up(i)))

  def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int, activation: Activation, out: Buf): Unit =
    require(router.rows == experts.count && router.cols == experts.dim, s"expert router must be ${experts.count}×${experts.dim}")
    val scores = new Array[Float](n * experts.count)
    matmul(x, n)(router -> scores)
    experts.bias.foreach(b => addBias(scores, b.router, n, experts.count))
    mixtures(x, n, experts, Routing.select(scores, n, experts.count, used), used, activation, out)

  override def supportsExpertRouting(routing: ExpertRouting): Boolean = true

  override def expertFfn(x: Buf, n: Int, router: Weight, experts: Experts, used: Int, activation: Activation, routing: ExpertRouting, out: Buf): Unit =
    if routing == ExpertRouting() && experts.choice.isEmpty then expertFfn(x, n, router, experts, used, activation, out) else mixtures.routed(x, n, router, experts, used, activation, routing, out, this)

object CpuBackend:
  private[scallama] def forModel(family: Architecture, tensors: Iterable[TensorInfo], kv: KvCacheType, preparing: Preparing): CpuBackend =
    CpuModel.forModel(family, tensors, kv, preparing)

  /** A decoded weight: `rows × cols` values, row after row. A vector is one row. */
  final class Matrix private (values: => Array[Float], val rows: Int, val cols: Int, val stored: Option[TensorInfo]):
    lazy val data: Array[Float] = values

  object Matrix:
    def apply(data: Array[Float], rows: Int, cols: Int): Matrix = new Matrix(data, rows, cols, None)
    def mapped(t: TensorInfo): Matrix = new Matrix(Dequant.all(t), t.rows, t.cols, Some(t))

  /** A dense allocation or one page owns its planes. A paged sequence owns the page table. */
  final case class Kv(k: IArray[Array[Float]], v: IArray[Array[Float]], layout: KvLayout, @unroll packed: Option[CpuQ8Kv] = None,
                      @unroll private[scallama] val paging: Option[CpuPagedKv] = None) extends KvWrites:
    // The pool the sequence that owns the cache gave it; set after the cache is made.
    private[backend] var pool: Option[KvPool] = None
    /** The keys and the values of layer `l` as they are stored, floats or packed bytes: what
      * rows are copied by, whatever the format (`System.arraycopy` takes either).
      */
    private[backend] def stored(l: Int): Seq[AnyRef] = packed.fold(Seq(k(l), v(l)))(p => Seq(p.k(l), p.v(l)))
    /** The elements of a stored plane that a row of `width` takes: floats, or packed bytes. */
    private[backend] def rowUnits(width: Int): Int = if packed.isEmpty then width else Math.toIntExact(KvCacheType.q8RowBytes(width))
    /** An empty plane of `units` elements in the cache's format, to copy rows through. */
    private[backend] def scratch(units: Int): AnyRef = if packed.isEmpty then new Array[Float](units) else new Array[Byte](units)
    private[backend] lazy val planeBytes: Long = packed match
      case Some(p) => p.k.iterator.map(_.length.toLong).sum + p.v.iterator.map(_.length.toLong).sum
      case None    => 4L * (k.iterator.map(_.length.toLong).sum + v.iterator.map(_.length.toLong).sum)

  /** The experts of a layer in their stored format; they are decoded when used.
    *
    * @param fused     `gate` and `up` are one tensor in which every expert has its gate rows and
    *                  then its up rows (Gemma 4)
    * @param downScale per expert, a factor of what its down matrix puts out (Gemma 4)
    * @param choice    per expert, what is added to its sigmoid share where a row chooses (Inkling 2)
    */
  final case class ExpertSet(gate: TensorInfo, up: TensorInfo, down: TensorInfo, bias: Option[ExpertBias[Matrix]] = None,
      fused: Boolean = false, downScale: Option[IArray[Float]] = None, choice: Option[IArray[Float]] = None):
    private val halves = if fused then 2 else 1
    require(
      gate.shape.length == 3 && up.shape.sameElements(gate.shape) && (!fused || (gate.eq(up) && bias.isEmpty && gate.shape(1) % 2 == 0)) &&
        down.shape.sameElements(Seq(gate.shape(0), gate.shape(2), gate.shape(1) / halves)) && downScale.forall(_.length == gate.shape(0)),
      s"unexpected expert tensor shapes: $gate, $up, $down",
    )
    // The cache of decoded experts knows this set by an object of its own, not by its tensors.
    private[backend] val cacheKey = new Object
    val count: Int  = gate.shape(0)
    val hidden: Int = gate.shape(1) / halves
    val dim: Int    = gate.shape(2)
    /** The row of `gate` that is row `j` of expert `e`'s gate matrix, and the row of `up` of its up matrix. */
    def gateRow(e: Int, j: Int): Long = e.toLong * halves * hidden + j
    def upRow(e: Int, j: Int): Long   = gateRow(e, j) + (halves - 1) * hidden
    /** The tensors the experts are stored in, each once. */
    def matrices: Seq[TensorInfo] = if fused then Seq(gate, down) else Seq(gate, up, down)
    def scale(e: Int): Float = downScale.fold(1f)(_(e))

  final case class Expert(gate: Array[Float], up: Array[Float], down: Array[Float]):
    def floats: Long = gate.length.toLong + up.length + down.length

  /** Floats of decoded experts that all CPU backends together may keep: a quarter of the maximum heap, 4 GiB at the most. */
  private[scallama] val DecodedExpertFloats: Long = (Runtime.getRuntime.maxMemory() / (4L * java.lang.Float.BYTES)).min(1L << 30)

  /** Runs `body` for every index below `n`, on all cores, and returns when all have run. */
  private[backend] def parallel(n: Int)(body: Int => Unit): Unit = AllCores.each(n)(body)

  /** The dot product of `len` values starting at `aOff` and `bOff`.
    * The four independent sums let the JIT issue several operations at once.
    */
  def dot(a: Array[Float], aOff: Int, b: Array[Float], bOff: Int, len: Int): Float =
    dotWith(a, aOff, len)(i => b(bOff + i))

  private[backend] inline def dotWith(a: Array[Float], aOff: Int, len: Int)(inline b: Int => Float): Float =
    var s0, s1, s2, s3 = 0.0f
    val whole          = len & ~3
    loop(0, whole, 4) { i =>
      s0 += a(aOff + i) * b(i)
      s1 += a(aOff + i + 1) * b(i + 1)
      s2 += a(aOff + i + 2) * b(i + 2)
      s3 += a(aOff + i + 3) * b(i + 3)
    }
    loop(whole, len, 1)(i => s0 += a(aOff + i) * b(i))
    s0 + s1 + s2 + s3
