package scallama.backend

import scallama.{loop, sumOf, unitRms}

/** Serial Mamba-2, from the input projection through the gated group normalization. */
private[backend] object CpuMamba:
  private def silu(x: Double): Float = (x / (1.0 + Math.exp(-x))).toFloat

  def run(cpu: CpuBackend)(rows: cpu.Buf, runs: Seq[cpu.Continued], slot: Int, weights: MambaWeights[cpu.Weight],
      shape: MambaShape, eps: Float, out: cpu.Buf): Unit =
    import shape.*
    val taps = weights.taps.data
    val bias = weights.bias.data
    val gain = weights.gain.data
    val mixed = new Array[Float](mixedDim)
    for run <- runs do
      val history = run.memory.inputs(slot)
      val matrix = run.memory.maps(slot)
      loop(run.span.n) { t =>
        val row = run.span.row0 + t
        val gate = row * projected
        val raw = gate + inner
        val output = row * inner
        // Oldest tap first. Only raw xBC goes into the next row's window.
        loop(mixedDim) { c =>
          val previous = sumOf(kernel - 1)(i => history(i * mixedDim + c).toDouble * taps(c * kernel + i))
          mixed(c) = silu(previous + rows(raw + c).toDouble * taps(c * kernel + kernel - 1) + bias(c))
        }
        cpu.advanceHistory(history, rows, raw, mixedDim, kernel)

        loop(heads) { h =>
          val logit = rows(raw + mixedDim + h) + weights.dtBias.data(h)
          val dt = if logit > 20f then logit else Math.log1p(Math.exp(logit)).toFloat
          // The file already holds the signed coefficient, not its logarithm.
          val decay = Math.exp(weights.a.data(h) * dt).toFloat
          val skip = weights.d.data(h)
          val b = inner + h / (heads / groups) * state
          val c = b + groups * state
          loop(headDim) { p =>
            val channel = h * headDim + p
            val at = channel * state
            val x = mixed(channel)
            val scaled = x * dt
            loop(state)(i => matrix(at + i) = matrix(at + i) * decay + mixed(b + i) * scaled)
            val read = sumOf(state)(i => matrix(at + i).toDouble * mixed(c + i))
            out(output + channel) = (read.toFloat + x * skip) * silu(rows(gate + channel))
          }
        }
        loop(groups) { g =>
          val first = g * groupDim
          unitRms(out, output + first, groupDim, eps)
          loop(groupDim)(i => out(output + first + i) *= gain(first + i))
        }
      }
