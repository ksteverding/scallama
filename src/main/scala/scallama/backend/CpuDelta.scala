package scallama.backend

import scallama.{loop, sumOf}

/** The gated delta rule on the CPU backend. A row has one convolution and one decay, even
  * when it makes several corrections to each head's matrix before it reads that matrix
  * (Gated DeltaProduct).
  */
private[backend] object CpuDelta:
  private type Buf = Array[Float]

  // NemoChonk normalizes each query and key with this epsilon. The RMS of the gated output has its own (`eps`).
  inline val MultiUpdateQkEps = 1e-6f

  def run(cpu: CpuBackend)(mixed: Buf, gate: Buf, beta: Buf, alpha: Buf, span: Span, state: DeltaMemory, slot: Int,
      weights: cpu.DeltaWeights, shape: DeltaShape, eps: Float, out: Buf): Unit =
    import shape.*
    val maps     = state.maps(slot)
    val inputs   = state.inputs(slot)
    val taps     = weights.taps.data
    val gain     = weights.gain.data
    val mixedNow = new Array[Float](mixedDim)
    val read     = new Array[Float](valueHeadDim)
    val qkEps    = if updates > 1 then MultiUpdateQkEps else eps
    val threshold = if updates > 1 then 20.0 else 40.0
    def silu(v: Double): Double = v / (1.0 + Math.exp(-v))
    def opened(g: Double): Double = if sigmoidGate then 1.0 / (1.0 + Math.exp(-g)) else silu(g)

    loop(span.n) { t =>
      val row = span.row0 + t
      // The last tap is the row itself. Keep the raw projections for the next row.
      loop(mixedDim) { c =>
        val earlier = sumOf(kernel - 1)(j => inputs(j * mixedDim + c).toDouble * taps(c * kernel + j))
        mixedNow(c) = silu(earlier + mixed(row * mixedDim + c).toDouble * taps(c * kernel + kernel - 1)).toFloat
      }
      cpu.advanceHistory(inputs, mixed, row * mixedDim, mixedDim, kernel)
      // One set of queries is followed by one set of keys for each update; each head is brought to unit length.
      loop((1 + updates) * keyHeads) { head =>
        val from  = head * headDim
        val scale = 1.0 / Math.sqrt(sumOf(headDim)(i => mixedNow(from + i).toDouble * mixedNow(from + i)) + qkEps)
        loop(headDim)(i => mixedNow(from + i) = (mixedNow(from + i) * scale).toFloat)
      }
      loop(valueHeads) { h =>
        val query    = (h % keyHeads) * headDim
        val logit    = alpha(row * valueHeads + h).toDouble + weights.decayBias.data(h)
        val softplus = if logit > threshold then logit else Math.log1p(Math.exp(logit))
        val logDecay = softplus * weights.decayFactor.data(h)
        val decay    = Math.exp(if decayMin < 0f then Math.max(logDecay, decayMin.toDouble) else logDecay).toFloat
        val head     = h * valueHeadDim
        val at       = row * valueDim + head
        loop(updates) { step =>
          // In a GGUF row each update has all the heads, for keys, values and beta alike.
          val key   = (step + 1) * keyDim + query
          val value = (1 + updates) * keyDim + step * valueDim + head
          val share = 1.0 / (1.0 + Math.exp(-beta((row * updates + step) * valueHeads + h)))
          val keep  = if step == 0 then decay else 1f
          // A column of the matrix holds one component of the value across all key components.
          loop(valueHeadDim) { col =>
            val column = (head + col) * headDim
            val stored = sumOf(headDim)(i => maps(column + i).toDouble * mixedNow(key + i))
            val error  = ((mixedNow(value + col) - keep * stored) * share).toFloat
            loop(headDim)(i => maps(column + i) = keep * maps(column + i) + mixedNow(key + i) * error)
          }
        }
        loop(valueHeadDim) { col =>
          val column = (head + col) * headDim
          read(col) = (sumOf(headDim)(i => maps(column + i).toDouble * mixedNow(query + i)) / Math.sqrt(headDim)).toFloat
        }
        // NemoChonk gates before the per-head RMS and has a separate gain for every head.
        if updates > 1 then loop(valueHeadDim)(i => read(i) = (read(i) * opened(gate(at + i))).toFloat)
        val scale = 1.0 / Math.sqrt(sumOf(valueHeadDim)(i => read(i).toDouble * read(i)) / valueHeadDim + eps)
        if updates > 1 then loop(valueHeadDim)(i => out(at + i) = (read(i) * scale * gain(head + i)).toFloat)
        else loop(valueHeadDim)(i => out(at + i) = (read(i) * scale * gain(i) * opened(gate(at + i))).toFloat)
      }
      // A rejected proposal restores the matrix and the convolution at the same row.
      if state.after.nonEmpty then for mark <- state.after if mark.rows == t + 1 do
        maps.copyToArray(mark.state.maps(slot)): Unit
        inputs.copyToArray(mark.state.inputs(slot)): Unit
    }
