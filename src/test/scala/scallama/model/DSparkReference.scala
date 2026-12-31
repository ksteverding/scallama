package scallama.model

import scallama.{loop, sumOf}
import scallama.model.inkling2.Inkling2Weights

/** Independent double-precision reference for Inkling 2 Mini's DSpark drafter.
  *
  * Follows the pinned sources: llama.cpp `dflash.cpp` (build_inject_ctx_mix, build_layers),
  * `dspark.cpp` (build_dspark_inp_block, build_dspark_markov_head, block_uniform SWA), and
  * vLLM `vllm/models/inkling2/nvidia/dspark.py` + `ops/dspark.py`.
  */
private[scallama] object DSparkReference:
  final case class Result(
      layers: Vector[Array[Double]],
      states: Vector[Array[Double]],
      logits: Vector[Array[Double]],
      tokens: Vector[Int],
  )

  private type Row  = Array[Double]
  private type Rows = Array[Row]

  // For the tiny heads Attention.attendBatched multiplies half queries and cached keys,
  // then half softmax probabilities and cached values. Leave the sums in Double.
  enum Precision:
    case Full, HalfKv, HalfAttention

  def apply(f: TinyDSpark, target: Inkling2Weights, features: Array[Float], pending: Int, length: Int,
      choose: (Int, Array[Double]) => Option[Int] = (_, row) => Some(argmax(row)), precision: Precision = Precision.Full): Result =
    Draft(f, target, precision).run(features, pending, length, choose)

  def argmax(values: Array[Double]): Int =
    var best = 0
    loop(1, values.length, 1)(i => if values(i) > values(best) then best = i)
    best

  private def linear(weights: Array[Float], cols: Int)(x: Row): Row =
    Array.tabulate(weights.length / cols)(r => sumOf(cols)(c => x(c) * weights(r * cols + c)))

  private final class Draft(f: TinyDSpark, target: Inkling2Weights, precision: Precision):
    private def rounded(x: Double): Double = java.lang.Float.float16ToFloat(java.lang.Float.floatToFloat16(x.toFloat)).toDouble
    private val half = f.headDim / 2
    private val frequency = Array.tabulate(half)(j => Math.pow(f.theta.toDouble, -2.0 * j / f.headDim))

    private def rms(x: Row, gain: Array[Float]): Row =
      val meanSq = sumOf(x.length)(i => x(i) * x(i)) / x.length
      val inv = 1.0 / Math.sqrt(meanSq + f.eps)
      Array.tabulate(x.length)(i => x(i) * inv * gain(i))

    private def rotate(head: Row, position: Int): Row =
      val out = new Array[Double](f.headDim)
      loop(half) { j =>
        val angle = position * frequency(j)
        val cos = Math.cos(angle)
        val sin = Math.sin(angle)
        out(j) = head(j) * cos - head(j + half) * sin
        out(j + half) = head(j) * sin + head(j + half) * cos
      }
      out

    private def mixRow(taps: Rows, coeffs: Array[Float], norm: Array[Float]): Row =
      val mixed = Array.tabulate(f.dim)(c => sumOf(taps.length)(t => coeffs(t).toDouble * taps(t)(c)))
      rms(mixed, norm)

    def run(features: Array[Float], pending: Int, length: Int, choose: (Int, Array[Double]) => Option[Int]): Result =
      require(features.length > 0 && features.length % f.stateWidth == 0 && length >= 1 && length < f.blockSize)
      val ctxLen = features.length / f.stateWidth
      val ctxTaps: Array[Rows] = Array.tabulate(ctxLen) { r =>
        Array.tabulate(f.targetLayers.size) { t =>
          val off = r * f.stateWidth + t * f.dim
          Array.tabulate(f.dim)(c => features(off + c).toDouble)
        }
      }
      val fRnn = mixRow(ctxTaps.last, f.draft("markov_ctx_mix.weight"), f.draft("markov_ctx_norm.weight"))

      val rows = length + 1
      val anchorRaw = Array.tabulate(f.dim)(c => target.tokEmbd(pending * f.dim + c).toDouble)
      val anchor = rms(anchorRaw, f.draft("token_embd_norm.weight"))
      val maskTable = f.draft("mask_embd.weight")
      val block0: Rows = Array.tabulate(rows) { r =>
        if r == 0 then anchor
        else Array.tabulate(f.dim)(c => maskTable((r - 1) * f.dim + c).toDouble)
      }

      val layerOuts = Vector.range(0, f.layers).scanLeft(block0) { (input, i) =>
        val ctx = ctxTaps.map(mixRow(_, f.draft(s"blk.$i.ctx_mix.weight"), f.draft(s"blk.$i.ctx_norm.weight")))
        val afterAttn = attention(i, ctx, input, ctxLen)
        feedForward(i, afterAttn)
      }.tail

      val proposals = layerOuts.last.slice(1, rows).map(rms(_, f.draft("output_norm.weight")))
      // Target output matrix has vocabPadded rows; take only the unpadded vocabulary rows.
      val unpaddedOut = java.util.Arrays.copyOf(target.output, f.vocab * f.dim)
      val baseLogits = proposals.map(linear(unpaddedOut, f.dim))

      val w1 = f.draft("markov_w1.weight")
      val w2 = f.draft("markov_w2.weight")
      val w2Bias = f.draft("markov_w2.bias")
      val jointProj = f.draft("joint_proj.weight")
      val jointBias = f.draft("joint_proj.bias")

      var rnn = new Array[Double](f.rank)
      var prev = pending
      val statesOut = Vector.newBuilder[Array[Double]]
      val logitsOut = Vector.newBuilder[Array[Double]]
      val pickedOut = Vector.newBuilder[Int]
      var running = true
      var i = 0
      while i < length && running do
        val w1Prev = Array.tabulate(f.rank)(j => w1(prev * f.rank + j).toDouble)
        val joined = rnn ++ w1Prev ++ proposals(i) ++ fRnn
        val raw = linear(jointProj, f.jointIn)(joined)
        loop(f.jointOut)(j => raw(j) += jointBias(j))
        val nextRnn = new Array[Double](f.rank)
        val corr = new Array[Double](f.rank)
        loop(f.rank) { j =>
          val gate = 1.0 / (1.0 + Math.exp(-raw(j)))
          val cand = Math.tanh(raw(f.rank + j))
          nextRnn(j) = gate * rnn(j) + (1.0 - gate) * cand
          corr(j) = Math.tanh(raw(2 * f.rank + j))
        }
        rnn = nextRnn
        statesOut += rnn.clone()
        val bias = linear(w2, f.rank)(corr)
        val logits = Array.tabulate(f.vocab) { v =>
          val sum = baseLogits(i)(v) + bias(v) + w2Bias(v)
          f.softCap * Math.tanh(sum / f.softCap)
        }
        logitsOut += logits
        choose(i, logits) match
          case Some(tok) =>
            pickedOut += tok
            prev = tok
          case None =>
            running = false
        i += 1

      Result(layerOuts.map(_.flatten), statesOut.result(), logitsOut.result(), pickedOut.result())

    private def attention(i: Int, context: Rows, block: Rows, ctxLen: Int): Rows =
      val kCtxW = f.draft(s"blk.$i.attn_k_ctx.weight")
      val vCtxW = f.draft(s"blk.$i.attn_v_ctx.weight")
      val kCtxN = f.draft(s"blk.$i.attn_k_ctx_norm.weight")
      val qW = f.draft(s"blk.$i.attn_q.weight")
      val kW = f.draft(s"blk.$i.attn_k.weight")
      val vW = f.draft(s"blk.$i.attn_v.weight")
      val oW = f.draft(s"blk.$i.attn_output.weight")
      val qN = f.draft(s"blk.$i.attn_q_norm.weight")
      val kN = f.draft(s"blk.$i.attn_k_norm.weight")
      val norm = f.draft(s"blk.$i.attn_norm.weight")

      val normed = block.map(rms(_, norm))
      val ctxK = Array.tabulate(ctxLen)(p => linear(kCtxW, f.dim)(context(p)).grouped(f.headDim).map(h => rotate(rms(h, kCtxN), p)).toArray)
      val ctxV = context.map(linear(vCtxW, f.dim))
      val blkQ = Array.tabulate(block.length)(r => linear(qW, f.dim)(normed(r)).grouped(f.headDim).map(h => rotate(rms(h, qN), ctxLen + r)).toArray)
      val blkK = Array.tabulate(block.length)(r => linear(kW, f.dim)(normed(r)).grouped(f.headDim).map(h => rotate(rms(h, kN), ctxLen + r)).toArray)
      val blkV = normed.map(linear(vW, f.dim))

      val allK = if precision == Precision.Full then ctxK ++ blkK else (ctxK ++ blkK).map(_.map(_.map(rounded)))
      val allV = if precision == Precision.Full then ctxV ++ blkV else (ctxV ++ blkV).map(_.map(rounded))
      val halfProducts = precision == Precision.HalfAttention
      val firstVisible = if f.windowed(i) then Math.max(0, ctxLen - f.preceding) else 0
      val visible = (firstVisible until allK.length).toArray
      val group = f.heads / f.kvHeads

      Array.tabulate(block.length) { r =>
        val attended = Array.tabulate(f.heads) { h =>
          val kv = h / group
          val q = if halfProducts then blkQ(r)(h).map(rounded) else blkQ(r)(h)
          val scores = visible.map(t => sumOf(f.headDim)(d => q(d) * allK(t)(kv)(d)) / Math.sqrt(f.headDim))
          val peak = scores.max
          val weights = scores.map(s => Math.exp(s - peak))
          val total = weights.sum
          val factors = if halfProducts then weights.map(p => rounded(p / total)) else weights
          val divisor = if halfProducts then 1.0 else total
          Array.tabulate(f.headDim)(d => sumOf(visible.length)(u => factors(u) * allV(visible(u))(kv * f.headDim + d)) / divisor)
        }
        val proj = linear(oW, f.qDim)(attended.flatten)
        Array.tabulate(f.dim)(c => block(r)(c) + proj(c))
      }

    private def feedForward(i: Int, input: Rows): Rows =
      val norm = f.draft(s"blk.$i.ffn_norm.weight")
      val gateW = f.draft(s"blk.$i.ffn_gate.weight")
      val upW = f.draft(s"blk.$i.ffn_up.weight")
      val downW = f.draft(s"blk.$i.ffn_down.weight")
      input.map { x =>
        val h = rms(x, norm)
        val g = linear(gateW, f.dim)(h)
        val u = linear(upW, f.dim)(h)
        val act = Array.tabulate(f.hidden)(j => g(j) / (1.0 + Math.exp(-g(j))) * u(j))
        val out = linear(downW, f.hidden)(act)
        Array.tabulate(f.dim)(c => x(c) + out(c))
      }
