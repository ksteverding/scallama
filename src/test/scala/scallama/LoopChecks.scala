package scallama

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import scallama.backend.{Activation, Backend, ExpertGating, ExpertRouting, KvLayout, LogScale, LoopControl, LoopGate, LoopHeard, LoopQkv, MemorySize, OwnTaps, RelativeHeads, Span, Within}
import scallama.backend.LoopFusion.{Done, RunSteps}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.inkling2.{Inkling2Attention, Inkling2Config, Inkling2Conv, Inkling2Ffn, Inkling2Mix, Inkling2Ops, Inkling2Weights, SlotState}

/** The operations of a looped model on a backend (`LoopOps`) against the reference pass, with
  * the weights of the tiny model and made-up rows. Each check returns its largest difference,
  * relative to the largest value the reference gives. The processor's suite and the card's
  * run the same checks.
  */
final class LoopChecks[B <: Backend & Singleton](val backend: B, file: GgufFile):
  import backend.{Buf, Weight}
  val c: Inkling2Config  = Inkling2Config.fromGguf(file).fold(why => throw AssertionError(why), identity)
  val w: Inkling2Weights = Inkling2Weights.load(file, c).fold(why => throw AssertionError(why), identity)
  import c.{headDim, nConv, nEmbd, nHead, nHeadKv, nRelative}
  private val ops   = backend.loopOps.getOrElse(throw AssertionError(s"${backend.name} has no operations for a looped model"))
  private val kvDim = nHeadKv * headDim

  private def buf(values: Array[Float]): Buf =
    val held = backend.alloc(values.length)
    backend.write(held, values, values.length)
    held
  private def read(from: Buf, elems: Int): Array[Float] =
    val values = new Array[Float](elems)
    backend.read(from, 0, values)
    values
  private def weight(name: String, rows: Int, cols: Int, values: Array[Float]): Weight =
    require(values.length == rows * cols, s"$name has ${values.length} values for $rows × $cols")
    backend.weight(Fixtures.f32Tensor(name, rows, cols, values))
  private def flat(rows: Seq[Array[Float]]): Array[Float] = Array.concat(rows*)
  private def q8Tensor(t: TensorInfo): TensorInfo =
    val out = ByteBuffer.allocate(GgmlType.Q8_0.byteSize(t.elems).toInt).order(ByteOrder.LITTLE_ENDIAN)
    for block <- t.data.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED).grouped(32) do
      val scale = (block.map(_.abs).max / 127f).max(1e-30f)
      out.putShort(java.lang.Float.floatToFloat16(scale))
      block.foreach(v => out.put(Math.round(v / scale).toByte))
    val seg = Arena.global().allocate(out.capacity().toLong, 64)
    seg.copyFrom(MemorySegment.ofArray(out.array()))
    TensorInfo(t.name, t.shape, GgmlType.Q8_0, seg)

  /** Attention over `count` blocks and the current state, of five rows, for the queries given. */
  def mix(count: Int, queries: Array[Float]): Double =
    val (n, stride) = (5, (count + 2) * nEmbd)
    val rows        = queries.length / nEmbd
    // The blocks lie after a vector that is not one, and the current state after another.
    val blocks = Fixtures.randomVector(n * stride, 11)
    val cur    = Fixtures.randomVector(n * 2 * nEmbd, 12)
    val outs   = Seq.fill(rows)(backend.alloc(n * nEmbd))
    ops.mix(Within(buf(blocks), stride, nEmbd), count, Within(buf(cur), 2 * nEmbd, nEmbd), n, nEmbd, weight("queries", rows, nEmbd, queries), outs)
    val expected = (0 until n).map { t =>
      val saved = (0 until count).map(s => blocks.slice(t * stride + (s + 1) * nEmbd, t * stride + (s + 2) * nEmbd))
      Inkling2Mix.mix(saved, cur.slice((2 * t + 1) * nEmbd, (2 * t + 2) * nEmbd), queries, rows)
    }
    outs.indices.map(j => Fixtures.relativeError(read(outs(j), n * nEmbd), flat(expected.map(_(j))))).max

  /** A vector of every row saved among others, and taken from among others, plus three-way boundary moves. */
  def move(): Double =
    val (n, stride) = (5, 3 * nEmbd)
    val x     = Fixtures.randomVector(n * nEmbd, 13)
    val state = buf(Fixtures.randomVector(n * stride, 14))
    val back  = backend.alloc(n * 2 * nEmbd)
    ops.move(Within(buf(x), nEmbd, 0), Within(state, stride, 2 * nEmbd), n, nEmbd)
    ops.move(Within(state, stride, 2 * nEmbd), Within(back, 2 * nEmbd, nEmbd), n, nEmbd)
    val single = Fixtures.relativeError(Inkling2Fixtures.split(read(back, n * 2 * nEmbd), 2 * nEmbd).flatMap(_.drop(nEmbd)).toArray, x)
    // Also exercise moveThree with overlapping buffers (now -> heardEnd while restart -> now).
    val sStride = 4 * nEmbd
    val sHost   = Fixtures.randomVector(n * sStride, 15)
    val xHost   = Fixtures.randomVector(n * nEmbd, 16)
    val (sBuf, xBuf) = (buf(sHost), buf(xHost))
    ops.moveThree(Within(sBuf, sStride, 0), Within(sBuf, sStride, nEmbd), Within(xBuf, nEmbd, 0), Within(sBuf, sStride, 2 * nEmbd),
      Within(sBuf, sStride, 3 * nEmbd), Within(xBuf, nEmbd, 0), n, nEmbd)
    val sRead = Inkling2Fixtures.split(read(sBuf, n * sStride), sStride)
    val xRead = read(xBuf, n * nEmbd)
    val sOrig = Inkling2Fixtures.split(sHost, sStride)
    val e0 = Fixtures.relativeError(flat(sRead.map(_.slice(nEmbd, 2 * nEmbd))), flat(sOrig.map(_.slice(0, nEmbd))))
    val e1 = Fixtures.relativeError(flat(sRead.map(_.slice(2 * nEmbd, 3 * nEmbd))), xHost)
    val e2 = Fixtures.relativeError(xRead, flat(sOrig.map(_.slice(3 * nEmbd, 4 * nEmbd))))
    Seq(single, e0, e1, e2).max

  /** The gate between passes of the first core layer, for one of its four inputs, of `n` rows. */
  def control(input: Int, n: Int = 5): Double =
    val gates   = w.loop(0)
    val cur     = Fixtures.randomVector(n * nEmbd, 21, 3f)
    val message = Fixtures.randomVector(n * nEmbd, 22, 0.5f)
    val gate    = LoopGate(weight("down", c.gateRank, 2 * nEmbd, gates.ctrlDown(input)), weight("gain", nEmbd, c.gateRank, gates.ctrlGain(input)),
      weight("forget", nEmbd, c.gateRank, gates.ctrlForget(input)))
    val out     = backend.alloc(n * nEmbd)
    ops.control(buf(cur), buf(message), n, nEmbd, gate, out)
    val expected = (0 until n).map { t =>
      Inkling2Mix.control(cur.slice(t * nEmbd, (t + 1) * nEmbd), message.slice(t * nEmbd, (t + 1) * nEmbd), gates.ctrlDown(input), gates.ctrlGain(input),
        gates.ctrlForget(input), c.gateRank)
    }
    Fixtures.relativeError(read(out, n * nEmbd), flat(expected))

  /** Three input gates applied together, either from three inputs or from one shared buffer that the first overwrites. */
  def controls(shared: Boolean, n: Int): Double =
    val gates    = w.loop(0)
    val cursHost = IndexedSeq.tabulate(if shared then 1 else 3)(j => Fixtures.randomVector(n * nEmbd, 23 + j, 3f))
    val msgsHost = IndexedSeq.tabulate(3)(j => Fixtures.randomVector(n * nEmbd, 27 + j, 0.5f))
    val outs     = IndexedSeq.tabulate(3)(j => if shared && j == 0 then buf(cursHost(0)) else if !shared then buf(cursHost(j)) else backend.alloc(n * nEmbd))
    val curs     = IndexedSeq.tabulate(3)(j => if shared then outs(0) else outs(j))
    val msgs     = msgsHost.map(buf)
    val loopGates = IndexedSeq.tabulate(3)(j => LoopGate(weight(s"down$j", c.gateRank, 2 * nEmbd, gates.ctrlDown(j)),
      weight(s"gain$j", nEmbd, c.gateRank, gates.ctrlGain(j)), weight(s"forget$j", nEmbd, c.gateRank, gates.ctrlForget(j))))
    ops.controls(curs, msgs, n, nEmbd, loopGates, outs)
    (0 until 3).map { j =>
      val cur = cursHost(if shared then 0 else j)
      val msg = msgsHost(j)
      val expected = (0 until n).map { t =>
        Inkling2Mix.control(cur.slice(t * nEmbd, (t + 1) * nEmbd), msg.slice(t * nEmbd, (t + 1) * nEmbd), gates.ctrlDown(j), gates.ctrlGain(j),
          gates.ctrlForget(j), c.gateRank)
      }
      Fixtures.relativeError(read(outs(j), n * nEmbd), flat(expected))
    }.max

  /** Heads of queries shortened to the model's threshold, with and without the layer's own factors. */
  def clip(scaled: Boolean): Double =
    val n      = 6
    val scale  = Option.when(scaled)(w.layers(0).attnQClip)
    // Some heads are longer than the threshold and some are not.
    val x      = Fixtures.randomVector(n * nHead * headDim, 31).zipWithIndex.map((v, i) => if i / headDim % 3 == 0 then v * 0.1f else v * 2f)
    val held   = buf(x)
    ops.clip(held, n, nHead, headDim, scale.map(weight("scale", nHead, headDim, _)), c.qkClip)
    val expected = (0 until n * nHead).map { vector =>
      val own = scale.map(_.slice(vector % nHead * headDim, (vector % nHead + 1) * headDim))
      Inkling2Ops.l2Clip(x.slice(vector * headDim, (vector + 1) * headDim), own, c.qkClip)
    }
    Fixtures.relativeError(read(held, x.length), flat(expected))

  /** Two sequences side by side, read in three passes of different lengths: the keys' convolution
    * with the taps a row makes for itself, or the convolution after attention, which has none.
    */
  def convolve(own: Boolean): Double =
    val layer             = w.layers(2)
    val (channels, taps)  = if own then (kvDim, layer.attnKConv) else (nEmbd, layer.attnPostConv)
    val offset            = if own then 0 else 2 * kvDim
    val size              = MemorySize(0, (nConv - 1) * c.nSconvChannels)
    val memories          = Seq.fill(2)(backend.memory(1, size))
    memories.foreach(backend.clear)
    val tapsOn = weight("taps", channels, nConv, taps)
    val pieces = Seq(3, 1, 5)
    val errors = pieces.indices.foldLeft((Seq.fill(2)(new Array[Float]((nConv - 1) * c.nSconvChannels)), Seq.empty[Double])) { case ((histories, worst), piece) =>
      val n     = pieces(piece)
      val x     = Fixtures.randomVector(2 * n * channels, 41 + piece)
      val made  = Option.when(own)(Fixtures.randomVector(2 * n * nHeadKv * nConv, 51 + piece, 0.3f))
      val out   = backend.alloc(2 * n * channels)
      val runs  = memories.indices.map(s => memories(s) -> Span(s * n, n, pieces.take(piece).sum))
      ops.convolve(buf(x), runs, 0, offset, channels, tapsOn, nConv, made.map(values => OwnTaps(buf(values), headDim)), out)
      val expected = histories.indices.map { s =>
        def rows(values: Array[Float], width: Int) = Inkling2Fixtures.split(values.slice(s * n * width, (s + 1) * n * width), width)
        Inkling2Conv.convolve(rows(x, channels), taps, made.map(rows(_, nHeadKv * nConv)), headDim, histories(s), offset, nConv)
      }
      (expected.map(_(1)), worst :+ Fixtures.relativeError(read(out, 2 * n * channels), flat(expected.flatMap(_(0)))))
    }
    errors(1).max

  /** The experts of a layer as the file has them, chosen with the file's bias and gated by the
    * model's function, for `n` rows that are not all alike in length.
    */
  def experts(physical: Int, n: Int = 7): Double =
    val layer  = w.layers(physical)
    def tensor(name: String) = file.tensor(s"blk.$physical.$name")
    val set    = backend.fusedExperts(tensor("ffn_gate_up_exps.weight"), tensor("ffn_down_exps.weight"), layer.nExpertUsed, None, file.tensorOpt(s"blk.$physical.exp_probs_b.bias"))
    val scale  = if layer.expertWeightsScale == 0f then 1f else layer.expertWeightsScale
    val x      = Fixtures.randomVector(n * nEmbd, 71).zipWithIndex.map((v, i) => v * (1 + i / nEmbd))
    val out    = backend.alloc(n * nEmbd)
    backend.expertFfn(buf(x), n, backend.weight(tensor("ffn_gate_inp.weight")), set, layer.nExpertUsed, Activation.Situ(c.situBeta, c.situLinearBeta),
      ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale), out)
    Fixtures.relativeError(read(out, n * nEmbd), flat((0 until n).map(t => Inkling2Ffn.experts(c, layer, x.slice(t * nEmbd, (t + 1) * nEmbd)))))

  /** The attention of a layer for two sequences side by side, read in passes of `pieces` rows:
    * what the projections, the clips, the convolutions, the store and `attend` make of made-up
    * layer inputs, against the reference's attention of the layer.
    */
  def attend(physical: Int, pieces: Seq[Int] = Seq(5, 1, 6)): Double =
    val layer  = w.layers(physical)
    val swa    = c.isSwa(physical)
    val shape  = RelativeHeads(nHead, nHeadKv, headDim, nRelative, if swa then c.slidingWindow else c.nRelativeExtent,
      if swa then c.slidingWindow else Int.MaxValue, Option.unless(swa)(LogScale(c.logScaleFloor, c.logScaleAlpha)))
    val size     = MemorySize(0, (nConv - 1) * c.nSconvChannels)
    val memories = Seq.fill(2)(backend.memory(1, size))
    memories.foreach(backend.clear)
    val caches = Seq.fill(2)(backend.kvCache(KvLayout.dense(pieces.sum.max(32), Seq(kvDim))))
    def matrix(name: String, rows: Int, cols: Int, values: Array[Float]) = weight(s"blk.$physical.$name", rows, cols, values)
    val (qW, kW, vW)   = (matrix("q", nHead * headDim, nEmbd, layer.attnQ), matrix("k", kvDim, nEmbd, layer.attnK), matrix("v", kvDim, nEmbd, layer.attnV))
    val (relW, sinkW)  = (matrix("rel", nHead * nRelative, nEmbd, layer.attnRel), matrix("sink", nHead, nEmbd, layer.attnSinkProj))
    val (gateW, outW)  = (matrix("gate", nHead * headDim, nEmbd, layer.attnGate), matrix("output", nEmbd, nHead * headDim, layer.attnOutput))
    val ownK           = layer.attnKConvProj.map(matrix("k_taps", nHeadKv * nConv, nEmbd, _))
    val ownV           = layer.attnVConvProj.map(matrix("v_taps", nHeadKv * nConv, nEmbd, _))
    val bias           = matrix("bias", layer.attnRelBias.length / nRelative, nRelative, layer.attnRelBias)
    val unitGain       = weight("unit", 1, headDim, Array.fill(headDim)(1f))
    val (qClip, rClip) = (matrix("q_clip", nHead, headDim, layer.attnQClip), matrix("rel_clip", nHead, nRelative, layer.attnRelClip))
    val (kTaps, vTaps) = (matrix("k_conv", kvDim, nConv, layer.attnKConv), matrix("v_conv", kvDim, nConv, layer.attnVConv))
    val postTaps       = matrix("post_conv", nEmbd, nConv, layer.attnPostConv)
    val errors = pieces.indices.foldLeft((Seq.fill(2)(SlotState.empty(c)), Seq.empty[Double])) { case ((states, worst), piece) =>
      val n     = pieces(piece)
      val first = pieces.take(piece).sum
      val rows  = 2 * n
      val Seq(qIn, kIn, vIn) = (0 until 3).map(i => Fixtures.randomVector(rows * nEmbd, 61 + 3 * piece + i))
      val (qOn, kOn, vOn)    = (buf(qIn), buf(kIn), buf(vIn))
      val spans = caches.indices.map(s => Span(s * n, n, first))
      def alloc(width: Int) = backend.alloc(rows * width)
      val (q, rel, sinks, gate)    = (alloc(nHead * headDim), alloc(nHead * nRelative), alloc(nHead), alloc(nHead * headDim))
      val (k, v, kMade, vMade)     = (alloc(kvDim), alloc(kvDim), alloc(nHeadKv * nConv), alloc(nHeadKv * nConv))
      val (keys, values, attended) = (alloc(kvDim), alloc(kvDim), alloc(nHead * headDim))
      val (projected, out)         = (alloc(nEmbd), alloc(nEmbd))
      val continued                = memories.zip(spans)
      backend.matmul(qOn, rows)(qW -> q, relW -> rel, sinkW -> sinks, gateW -> gate)
      backend.matmul(kOn, rows)((Seq(kW -> k) ++ ownK.map(_ -> kMade))*)
      backend.matmul(vOn, rows)((Seq(vW -> v) ++ ownV.map(_ -> vMade))*)
      ops.clip(q, rows, nHead, headDim, Some(qClip), c.qkClip)
      ops.clip(rel, rows, nHead, nRelative, Some(rClip), c.relativeClip)
      ops.convolve(k, continued, 0, 0, kvDim, kTaps, nConv, ownK.map(_ => OwnTaps(kMade, headDim)), keys)
      ops.clip(keys, rows, nHeadKv, headDim, None, c.qkClip)
      ops.convolve(v, continued, 0, kvDim, kvDim, vTaps, nConv, ownV.map(_ => OwnTaps(vMade, headDim)), values)
      backend.rmsNorm(values, unitGain, rows * nHeadKv, headDim, c.rmsEps, values)
      for (cache, span) <- caches.zip(spans) do backend.kvStore(cache, 0, span, keys, values)
      ops.attend(q, rel, sinks, caches.zip(spans), 0, shape, bias, attended)
      backend.gateBy(attended, gate, rows * nHead * headDim, 1)
      backend.matmul(attended, rows)(outW -> projected)
      ops.convolve(projected, continued, 0, 2 * kvDim, nEmbd, postTaps, nConv, None, out)
      val expected = states.indices.map { s =>
        def of(values: Array[Float]) = Inkling2Fixtures.split(values.slice(s * n * nEmbd, (s + 1) * n * nEmbd), nEmbd)
        Inkling2Attention.run(c, layer, swa, of(qIn), of(kIn), of(vIn), (first until first + n).toVector, states(s))
      }
      (expected.map(_(1)), worst :+ Fixtures.relativeError(read(out, rows * nEmbd), flat(expected.flatMap(_(0)))))
    }
    errors(1).max

  /** Fused QKV preparation across several sequences with distinct starting positions (including
    * negative position offsets and ring wrap-around), checked against the reference attention.
    */
  def prepareQkv(physical: Int, sequences: Int, starts: Seq[Int], steps: Seq[Int], capacity: Int): Double =
    require(starts.length == sequences)
    val layer    = w.layers(physical)
    val swa      = c.isSwa(physical)
    val shape    = RelativeHeads(nHead, nHeadKv, headDim, nRelative, if swa then c.slidingWindow else c.nRelativeExtent,
      if swa then c.slidingWindow else Int.MaxValue, Option.unless(swa)(LogScale(c.logScaleFloor, c.logScaleAlpha)))
    val size     = MemorySize(0, (nConv - 1) * c.nSconvChannels)
    val memories = Seq.fill(sequences)(backend.memory(2, size))
    memories.foreach(backend.clear)
    val caches   = Seq.fill(sequences)(backend.kvCache(KvLayout.dense(capacity, Seq(kvDim, kvDim))))
    def matrix(name: String, rows: Int, cols: Int, values: Array[Float]) = weight(s"blk.$physical.$name", rows, cols, values)
    val (qW, kW, vW)   = (matrix("q", nHead * headDim, nEmbd, layer.attnQ), matrix("k", kvDim, nEmbd, layer.attnK), matrix("v", kvDim, nEmbd, layer.attnV))
    val (relW, sinkW)  = (matrix("rel", nHead * nRelative, nEmbd, layer.attnRel), matrix("sink", nHead, nEmbd, layer.attnSinkProj))
    val (gateW, outW)  = (matrix("gate", nHead * headDim, nEmbd, layer.attnGate), matrix("output", nEmbd, nHead * headDim, layer.attnOutput))
    val ownK           = layer.attnKConvProj.map(matrix("k_taps", nHeadKv * nConv, nEmbd, _))
    val ownV           = layer.attnVConvProj.map(matrix("v_taps", nHeadKv * nConv, nEmbd, _))
    val bias           = matrix("bias", layer.attnRelBias.length / nRelative, nRelative, layer.attnRelBias)
    val qkvShape       = LoopQkv(nHead, nHeadKv, headDim, nRelative, nConv, matrix("q_clip", nHead, headDim, layer.attnQClip),
      matrix("rel_clip", nHead, nRelative, layer.attnRelClip), c.qkClip, c.relativeClip,
      matrix("k_conv", kvDim, nConv, layer.attnKConv), matrix("v_conv", kvDim, nConv, layer.attnVConv), c.rmsEps)
    val postTaps       = matrix("post_conv", nEmbd, nConv, layer.attnPostConv)
    // Prime each sequence up to its distinct starting position so later steps run with staggered pos0.
    val initStates = starts.indices.map { s =>
      val n = starts(s)
      if n == 0 then SlotState.empty(c)
      else
        val Seq(qIn, kIn, vIn) = (0 until 3).map(i => Fixtures.randomVector(n * nEmbd, 101 + 10 * s + i))
        def alloc(width: Int) = backend.alloc(n * width)
        val (q, rel, sinks, gate) = (alloc(nHead * headDim), alloc(nHead * nRelative), alloc(nHead), alloc(nHead * headDim))
        val (k, v, kMade, vMade)  = (alloc(kvDim), alloc(kvDim), alloc(nHeadKv * nConv), alloc(nHeadKv * nConv))
        val (attended, projected, out) = (alloc(nHead * headDim), alloc(nEmbd), alloc(nEmbd))
        backend.matmul(buf(qIn), n)(qW -> q, relW -> rel, sinkW -> sinks, gateW -> gate)
        backend.matmul(buf(kIn), n)((Seq(kW -> k) ++ ownK.map(_ -> kMade))*)
        backend.matmul(buf(vIn), n)((Seq(vW -> v) ++ ownV.map(_ -> vMade))*)
        val sp = Span(0, n, 0)
        assert(ops.prepareQkv(q, rel, k, v, n, qkvShape, ownK.map(_ => OwnTaps(kMade, headDim)), ownV.map(_ => OwnTaps(vMade, headDim)), 1, Seq(caches(s) -> sp), Seq(memories(s) -> sp)) eq Done)
        ops.attend(q, rel, sinks, Seq(caches(s) -> sp), 1, shape, bias, attended)
        backend.gateBy(attended, gate, n * nHead * headDim, 1)
        backend.matmul(attended, n)(outW -> projected)
        ops.convolve(projected, Seq(memories(s) -> sp), 1, 2 * kvDim, nEmbd, postTaps, nConv, None, out)
        Inkling2Attention.run(c, layer, swa, Inkling2Fixtures.split(qIn, nEmbd), Inkling2Fixtures.split(kIn, nEmbd), Inkling2Fixtures.split(vIn, nEmbd), (0 until n).toVector, SlotState.empty(c))._2
    }
    val errors = steps.indices.foldLeft((initStates, starts, Seq.empty[Double])) { case ((states, positions, worst), step) =>
      val n    = steps(step)
      val rows = sequences * n
      val Seq(qIn, kIn, vIn) = (0 until 3).map(i => Fixtures.randomVector(rows * nEmbd, 201 + 3 * step + i))
      val spans = (0 until sequences).map(s => Span(s * n, n, positions(s)))
      def alloc(width: Int) = backend.alloc(rows * width)
      val (q, rel, sinks, gate) = (alloc(nHead * headDim), alloc(nHead * nRelative), alloc(nHead), alloc(nHead * headDim))
      val (k, v, kMade, vMade)  = (alloc(kvDim), alloc(kvDim), alloc(nHeadKv * nConv), alloc(nHeadKv * nConv))
      val (attended, projected, out) = (alloc(nHead * headDim), alloc(nEmbd), alloc(nEmbd))
      backend.matmul(buf(qIn), rows)(qW -> q, relW -> rel, sinkW -> sinks, gateW -> gate)
      backend.matmul(buf(kIn), rows)((Seq(kW -> k) ++ ownK.map(_ -> kMade))*)
      backend.matmul(buf(vIn), rows)((Seq(vW -> v) ++ ownV.map(_ -> vMade))*)
      assert(ops.prepareQkv(q, rel, k, v, rows, qkvShape, ownK.map(_ => OwnTaps(kMade, headDim)), ownV.map(_ => OwnTaps(vMade, headDim)), 1, caches.zip(spans), memories.zip(spans)) eq Done)
      ops.attend(q, rel, sinks, caches.zip(spans), 1, shape, bias, attended)
      backend.gateBy(attended, gate, rows * nHead * headDim, 1)
      backend.matmul(attended, rows)(outW -> projected)
      ops.convolve(projected, memories.zip(spans), 1, 2 * kvDim, nEmbd, postTaps, nConv, None, out)
      val expected = states.indices.map { s =>
        def of(values: Array[Float]) = Inkling2Fixtures.split(values.slice(s * n * nEmbd, (s + 1) * n * nEmbd), nEmbd)
        Inkling2Attention.run(c, layer, swa, of(qIn), of(kIn), of(vIn), (positions(s) until positions(s) + n).toVector, states(s))
      }
      (expected.map(_(1)), positions.map(_ + n), worst :+ Fixtures.relativeError(read(out, rows * nEmbd), flat(expected.flatMap(_(0)))))
    }
    errors(2).max

  /** Fused post-conv residual update (both adding and saving a block start) across several
    * sequences in single-row and multi-row passes, checked against the reference convolution.
    */
  def convolveResidual(save: Boolean, sequences: Int, pieces: Seq[Int]): Double =
    val layer    = w.layers(0)
    val taps     = layer.attnPostConv
    val offset   = 2 * kvDim
    val size     = MemorySize(0, (nConv - 1) * c.nSconvChannels)
    val memories = Seq.fill(sequences)(backend.memory(2, size))
    memories.foreach(backend.clear)
    val tapsOn   = weight("post_conv", nEmbd, nConv, taps)
    val stride   = 3 * nEmbd
    val errors   = pieces.indices.foldLeft((Seq.fill(sequences)(new Array[Float]((nConv - 1) * c.nSconvChannels)), Seq.empty[Double])) { case ((histories, worst), piece) =>
      val n     = pieces(piece)
      val rows  = sequences * n
      val xHost = Fixtures.randomVector(rows * nEmbd, 301 + piece)
      val rHost = Fixtures.randomVector(rows * nEmbd, 331 + piece)
      val sHost = Fixtures.randomVector(rows * stride, 361 + piece)
      val (xBuf, rBuf, sBuf) = (buf(xHost), buf(rHost), buf(sHost))
      val runs  = memories.indices.map(s => memories(s) -> Span(s * n, n, pieces.take(piece).sum))
      val saveW = Option.when(save)(Within(sBuf, stride, nEmbd))
      assert(ops.convolveResidual(xBuf, runs, 1, offset, nEmbd, tapsOn, nConv, rBuf, saveW) eq Done)
      val expected = histories.indices.map { s =>
        val xSlice = Inkling2Fixtures.split(xHost.slice(s * n * nEmbd, (s + 1) * n * nEmbd), nEmbd)
        Inkling2Conv.convolve(xSlice, taps, None, headDim, histories(s), offset, nConv)
      }
      val convFlat = flat(expected.flatMap(_(0)))
      val expRes   = if save then convFlat else Array.tabulate(rows * nEmbd)(i => rHost(i) + convFlat(i))
      val resErr   = Fixtures.relativeError(read(rBuf, rows * nEmbd), expRes)
      val saveErr  = if !save then 0.0 else
        val actualSaved = Inkling2Fixtures.split(read(sBuf, rows * stride), stride).flatMap(_.slice(nEmbd, 2 * nEmbd)).toArray
        Fixtures.relativeError(actualSaved, rHost)
      (expected.map(_(1)), worst :+ resErr.max(saveErr))
    }
    errors(1).max

  /** Fused sigmoid gate + quantized matmul for `w.out` against separate `gateBy` + `matmul`. */
  def gateMatmul(n: Int, expectFused: Boolean = false): Double =
    val qDim   = nHead * headDim
    val xHost  = Fixtures.randomVector(n * qDim, 401)
    val gHost  = Fixtures.randomVector(n * qDim, 402)
    val outW   = backend.weight(q8Tensor(file.tensor("blk.0.attn_output.weight")))
    val (xRef, gBuf, refOut, fusedOut) = (buf(xHost), buf(gHost), backend.alloc(n * nEmbd), backend.alloc(n * nEmbd))
    backend.gateBy(xRef, gBuf, n * qDim, 1)
    backend.matmul(xRef, n)(outW -> refOut)
    val xFused = buf(xHost)
    val result = ops.gateMatmul(xFused, gBuf, n, qDim, outW, fusedOut)
    if expectFused then assert(result eq Done, "expected fused gateMatmul on Q8_0 weights")
    if result eq RunSteps then
      backend.gateBy(xFused, gBuf, n * qDim, 1)
      backend.matmul(xFused, n)(outW -> fusedOut)
    Fixtures.relativeError(read(fusedOut, n * nEmbd), read(refOut, n * nEmbd))

  /** Fused mix + norm + quantize (and listening pair + controls + 3-way norm + quantize) against separate steps. */
  def enterProject(physical: Int, listening: Boolean, n: Int, expectFused: Boolean = false): Double =
    val layer  = w.layers(physical)
    val swa    = c.isSwa(physical)
    val count  = 2
    val stride = 5 * nEmbd
    val stHost = Fixtures.randomVector(n * stride, 501 + physical)
    val xHost  = Fixtures.randomVector(n * nEmbd, 511 + physical)
    val (stBuf, xBuf) = (buf(stHost), buf(xHost))
    val qDim   = nHead * headDim
    val qW     = backend.weight(q8Tensor(file.tensor(s"blk.$physical.attn_q.weight")))
    val kW     = backend.weight(q8Tensor(file.tensor(s"blk.$physical.attn_k.weight")))
    val vW     = backend.weight(q8Tensor(file.tensor(s"blk.$physical.attn_v.weight")))
    val qQ     = layer.attnResQuery.map(v => weight("inq", if swa then 1 else 3, nEmbd, v))
    val gains  =
      if swa then IndexedSeq(weight("gn", 1, nEmbd, layer.attnNorm.get))
      else IndexedSeq(weight("gnq", 1, nEmbd, layer.attnQInpNorm.get), weight("gnk", 1, nEmbd, layer.attnKInpNorm.get), weight("gnv", 1, nEmbd, layer.attnVInpNorm.get))
    val heard = Option.when(listening) {
      val lg = w.loop(0)
      val gs = IndexedSeq.tabulate(4)(j => LoopGate(weight(s"d$j", c.gateRank, 2 * nEmbd, lg.ctrlDown(j)),
        weight(s"g$j", nEmbd, c.gateRank, lg.ctrlGain(j)), weight(s"f$j", nEmbd, c.gateRank, lg.ctrlForget(j))))
      LoopHeard(Within(stBuf, stride, 2 * nEmbd), 1, Within(stBuf, stride, 3 * nEmbd), weight("mq", 4, nEmbd, lg.msgQuery), gs, IndexedSeq.fill(4)(backend.alloc(n * nEmbd)))
    }
    def runSeparate(): (Array[Float], Array[Float], Array[Float]) =
      val (qO, kO, vO) = (backend.alloc(n * qDim), backend.alloc(n * kvDim), backend.alloc(n * kvDim))
      val inps = IndexedSeq.fill(3)(backend.alloc(n * nEmbd))
      val msgs = heard.map(h => IndexedSeq.fill(4)(backend.alloc(n * nEmbd)))
      for h <- heard; ms <- msgs do ops.mix(h.blocks, h.count, h.end, n, nEmbd, h.queries, ms)
      val mixed = inps.take(if swa then 1 else 3)
      ops.mix(Within(stBuf, stride, 0), count, Within(xBuf, nEmbd, 0), n, nEmbd, qQ.get, mixed)
      for h <- heard; ms <- msgs; j <- Seq(2, 1, 0) do ops.control(mixed(j % mixed.length), ms(j), n, nEmbd, h.gates(j), inps(j))
      val readIn = if heard.isDefined then inps else mixed
      for (to, j) <- readIn.zipWithIndex do backend.rmsNorm(to, gains(j % gains.length), n, nEmbd, c.rmsEps, to, 0)
      if readIn.length == 1 then backend.matmul(readIn(0), n)(qW -> qO, kW -> kO, vW -> vO)
      else
        backend.matmul(readIn(0), n)(qW -> qO)
        backend.matmul(readIn(1), n)(kW -> kO)
        backend.matmul(readIn(2), n)(vW -> vO)
      (read(qO, n * qDim), read(kO, n * kvDim), read(vO, n * kvDim))
    val (rq, rk, rv) = runSeparate()
    val (fq, fk, fv) = (backend.alloc(n * qDim), backend.alloc(n * kvDim), backend.alloc(n * kvDim))
    val groups = if swa && !listening then IndexedSeq(Seq(qW -> fq, kW -> fk, vW -> fv)) else IndexedSeq(Seq(qW -> fq), Seq(kW -> fk), Seq(vW -> fv))
    val inps   = IndexedSeq.fill(3)(backend.alloc(n * nEmbd))
    val result = ops.enterProject(Within(stBuf, stride, 0), count, Within(xBuf, nEmbd, 0), n, nEmbd, c.rmsEps, qQ, gains, inps, heard, groups)
    if expectFused then assert(result eq Done, "expected fused enterProject on Q8_0 weights")
    if result eq RunSteps then 0.0
    else Seq(Fixtures.relativeError(read(fq, n * qDim), rq), Fixtures.relativeError(read(fk, n * kvDim), rk), Fixtures.relativeError(read(fv, n * kvDim), rv)).max

  /** Fused FFN mix + optional control + norm + quantize + experts against separate steps. */
  def feedForward(physical: Int, listening: Boolean, n: Int, expectFused: Boolean = false): Double =
    val layer  = w.layers(physical)
    val count  = 2
    val stride = 3 * nEmbd
    val stBuf  = buf(Fixtures.randomVector(n * stride, 521 + physical))
    val xBuf   = buf(Fixtures.randomVector(n * nEmbd, 531 + physical))
    val qW     = weight("ffnq", 1, nEmbd, layer.ffnResQuery)
    val gW     = weight("ffng", 1, nEmbd, layer.ffnNorm)
    val ctrl   = Option.when(listening) {
      val lg = w.loop(0)
      LoopControl(buf(Fixtures.randomVector(n * nEmbd, 541 + physical)),
        LoopGate(weight("df", c.gateRank, 2 * nEmbd, lg.ctrlDown(3)), weight("gf", nEmbd, c.gateRank, lg.ctrlGain(3)), weight("ff", nEmbd, c.gateRank, lg.ctrlForget(3))))
    }
    def tensor(name: String) = file.tensor(s"blk.$physical.$name")
    val router  = backend.weight(tensor("ffn_gate_inp.weight"))
    val set     = backend.fusedExperts(q8Tensor(tensor("ffn_gate_up_exps.weight")), q8Tensor(tensor("ffn_down_exps.weight")), layer.nExpertUsed, None, file.tensorOpt(s"blk.$physical.exp_probs_b.bias"))
    val scale   = if layer.expertWeightsScale == 0f then 1f else layer.expertWeightsScale
    val routing = ExpertRouting(ExpertGating.Sigmoid, normalize = true, scale)
    val act     = Activation.Situ(c.situBeta, c.situLinearBeta)
    val (fedRef, outRef, fedFused, outFused) = (backend.alloc(n * nEmbd), backend.alloc(n * nEmbd), backend.alloc(n * nEmbd), backend.alloc(n * nEmbd))
    ops.mix(Within(stBuf, stride, 0), count, Within(xBuf, nEmbd, 0), n, nEmbd, qW, Seq(fedRef))
    for lc <- ctrl do ops.control(fedRef, lc.message, n, nEmbd, lc.gate, fedRef)
    backend.rmsNorm(fedRef, gW, n, nEmbd, c.rmsEps, fedRef, 0)
    backend.expertFfn(fedRef, n, router, set, layer.nExpertUsed, act, routing, outRef)
    val result = ops.feedForward(Within(stBuf, stride, 0), count, Within(xBuf, nEmbd, 0), n, nEmbd, c.rmsEps, qW, gW, fedFused, ctrl,
      router, set, layer.nExpertUsed, act, routing, outFused)
    if expectFused then assert(result eq Done, "expected fused feedForward on Q8_0 experts")
    if result eq RunSteps then 0.0 else Fixtures.relativeError(read(outFused, n * nEmbd), read(outRef, n * nEmbd))

object LoopChecks:
  def common(checked: String => (LoopChecks[?] => Double) => Unit): Unit =
    for count <- Seq(0, 1, 3) do
      checked(s"attention over depth reads $count blocks like the reference, for one query, three and four") { checks =>
        Seq(checks.w.layers(1).ffnResQuery, checks.w.layers(2).attnResQuery.get, checks.w.loop(0).msgQuery).map(checks.mix(count, _)).max
      }
    checked("a state is saved among a row's others and taken up again")(_.move())
    for input <- 0 until 4 do
      checked(s"the gate between passes is the reference's, input $input")(_.control(input))
    for shared <- Seq(true, false); n <- Seq(1, 4, 8) do
      checked(s"three gates together are the reference's, shared: $shared, rows: $n")(_.controls(shared, n))
    for scaled <- Seq(true, false) do
      checked(s"heads are shortened to the threshold like the reference, with the layer's factors: $scaled")(_.clip(scaled))
    for own <- Seq(true, false) do
      checked(s"the convolution carries its rows from pass to pass like the reference, with a row's own taps: $own")(_.convolve(own))
    for physical <- Seq(0, 5) do
      checked(s"the experts of layer $physical are chosen, gated and weighed like the reference's")(_.experts(physical))
