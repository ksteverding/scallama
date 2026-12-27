package scallama.properties

import scallama.backend.{CpuBackend, RopePairing, Rotation, Span}
import scallama.cuda.CudaError
import scallama.gguf.TensorInfo

/** Boundaries of a retryable forward pass, after append reservation and before commit. */
private[properties] enum PassFault:
  case Upload, Uploaded, BatchPlan, BatchLayer, PrepareQueries, StoreKeysValues, PartialStore, BetweenPagedSlots, Attention, Projection, Readback, FirstRowRead

private[properties] object PassFault:
  val perSlot = values.toIndexedSeq.filterNot(_ == BetweenPagedSlots)

/** Fail on the receiver that does the work, including calls made inside the returned attention batch. */
private[properties] final class PassBackend extends CpuBackend():
  import PassFault.*
  var armed = Option.empty[PassFault]
  var fired = Option.empty[PassFault]

  private def check(phase: PassFault): Unit =
    if armed.contains(phase) then
      armed = None
      fired = Some(phase)
      throw CudaError(s"no scratch at $phase", outOfMemory = true)

  override private[scallama] def needsExpertPass: Boolean = false

  override def write(dst: Buf, src: Array[Float], elems: Int): Unit =
    check(Upload)
    super.write(dst, src, elems)
    check(Uploaded)

  override private[scallama] def attentionBatch(sequences: Seq[Sequence]): AttentionBatch =
    check(BatchPlan)
    super.attentionBatch(sequences)

  override def prepareQueries(q: Buf, span: Span, heads: Int, headDim: Int, norm: Option[Weight], eps: Float, rotation: Rotation): Unit =
    check(PrepareQueries)
    super.prepareQueries(q, span, heads, headDim, norm, eps, rotation)

  override def storeKeysValues(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf, kvHeads: Int, headDim: Int,
      keyNorm: Option[Weight], valueNorm: Option[Weight], eps: Float, rotation: Rotation): Unit =
    check(StoreKeysValues)
    super.storeKeysValues(cache, layer, span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, rotation)

  override def kvStore(cache: KvCache, layer: Int, span: Span, k: Buf, v: Buf): Unit =
    if armed.contains(PartialStore) then
      // One row really reaches this cache. Other rows and later slots still contain their old values.
      super.kvStore(cache, layer, span.copy(n = 1), k, v)
      check(PartialStore)
    super.kvStore(cache, layer, span, k, v)

  override def attention(q: Buf, cache: KvCache, layer: Int, span: Span, heads: Int, kvHeads: Int, headDim: Int, scale: Float,
      window: Int, out: Buf, sinks: Option[Weight], cap: Option[Float]): Unit =
    check(Attention)
    super.attention(q, cache, layer, span, heads, kvHeads, headDim, scale, window, out, sinks, cap)

  private var output = Option.empty[Weight]
  override def weight(t: TensorInfo): Weight =
    val loaded = super.weight(t)
    if t.name == "output.weight" then output = Some(loaded)
    loaded

  override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
    if armed.contains(Projection) && products.exists((w, _) => output.contains(w)) then check(Projection)
    super.matmul(x, n)(products*)

  override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
    check(Readback)
    super.read(src, offset, dst)
    check(FirstRowRead)

  /** For independent paged slots exercise the device's two-launch write order on real CPU pages.
    * A fault in the store can then follow preparation of every query and writes to just some slots.
    */
  override def attend(q: Buf, k: Buf, v: Buf, out: Buf, layer: Int, sequences: Seq[Sequence], heads: Int, kvHeads: Int,
      headDim: Int, frequencies: Array[Double], pairing: RopePairing, queryNorm: Option[Weight], keyNorm: Option[Weight],
      valueNorm: Option[Weight], eps: Float, scale: Float, window: Int, sinks: Option[Weight], cap: Option[Float]): Unit =
    check(BatchLayer)
    if sequences.sizeIs > 1 && sequences.forall(_.cache.paging.nonEmpty) then
      for s <- sequences do
        prepareQueries(q, s.span, heads, headDim, queryNorm, eps, Rotation(frequencies, pairing, s.places))
        scaleQueries(q, s.span, heads * headDim, s.temperature, s.places)
      for s <- sequences do
        storeKeysValues(s.cache, layer, s.span, k, v, kvHeads, headDim, keyNorm, valueNorm, eps, Rotation(frequencies, pairing, s.places))
        check(BetweenPagedSlots)
      for s <- sequences do attention(q, s.cache, layer, s.span, heads, kvHeads, headDim, scale, window, out, sinks, cap)
    else super.attend(q, k, v, out, layer, sequences, heads, kvHeads, headDim, frequencies, pairing, queryNorm, keyNorm, valueNorm, eps, scale, window, sinks, cap)
