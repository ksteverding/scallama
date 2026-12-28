package scallama.backend

import scallama.{loop, sumOf}
import scallama.audio.Fourier

/** Windowed spectra and their mel bands. Each worker handles a group of a few windows and
  * reuses one frame's storage for all of them. The last group can be partial.
  */
private object CpuSpectrogram:
  private val FramesPerGroup = 8

  def apply(samples: Array[Float], frames: Int, hop: Int, size: Int, window: Array[Float], filters: Array[Float],
            bands: Int, loudness: Loudness, out: Array[Float]): Unit =
    val bins = size / 2 + 1
    val fourier = Fourier(size)
    // Keep the summation order, including zeros inside a band.
    val spans = Array.tabulate(bands) { band =>
      val weights = filters.slice(band * bins, (band + 1) * bins)
      val first = weights.indexWhere(_ != 0f).max(0)
      (first, weights.lastIndexWhere(_ != 0f) + 1 - first)
    }
    CpuBackend.parallel(Math.ceilDiv(frames, FramesPerGroup)) { group =>
      val fft = new fourier.Frame
      val energy = new Array[Double](bins)
      val start = group * FramesPerGroup
      loop(start, start + Math.min(FramesPerGroup, frames - start), 1) { frame =>
        val waves = fft.forward(j => samples(frame * hop + j).toDouble * window(j))
        loop(bins) { bin =>
          val real = waves(2 * bin)
          val imaginary = waves(2 * bin + 1)
          energy(bin) = loudness.measured(real * real + imaginary * imaginary)
        }
        // Zero times an infinite or NaN bin must still propagate NaN.
        val finite = energy.forall(_.isFinite)
        loop(bands) { band =>
          val (first, count) = if finite then spans(band) else (0, bins)
          val value = sumOf(count)(j => energy(first + j) * filters(band * bins + first + j))
          out(frame * bands + band) = loudness.heard(value).toFloat
        }
      }
    }
