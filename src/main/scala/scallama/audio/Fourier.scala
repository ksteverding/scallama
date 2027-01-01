package scallama.audio

import scallama.Sizes
import scallama.{loop, sumOf}
import scala.annotation.tailrec

/** A mixed-radix Fourier transform of a real signal. At each level, the length is divided by
  * its smallest divisor, with a butterfly for radix two. A prime length uses the direct
  * transform.
  */
final class Fourier(val size: Int):
  require(size > 0, "a transform needs a positive frame size")

  // Roots of unity, also indexed by the subtransforms.
  private val turnCos = Array.tabulate(size)(j => Math.cos(2 * Math.PI * j / size))
  private val turnSin = Array.tabulate(size)(j => Math.sin(2 * Math.PI * j / size))

  /** The transform of `size` real values: per frequency its real and its imaginary part. */
  def forward(values: Array[Double]): Array[Double] = Frame().forward(values(_))

  /** Reuses one frame's storage across a group of windows on the same worker. Read the
    * returned spectrum before starting the next transform.
    */
  private[scallama] final class Frame:
    private val input = new Array[Double](Sizes.elements(2, size))
    private val out = new Array[Double](Sizes.elements(2, size))
    private val work = new Array[Double](Sizes.elements(2, size))
    def forward(sample: Int => Double): Array[Double] =
      loop(size)(i => input(2 * i) = sample(i))
      split(input, 0, 1, size, out, 0, work)
      out

  /** The real values whose transform has the frequencies `0 to size / 2` in `half` (each with
    * its real and imaginary part) and the mirror images of those frequencies above `size / 2`.
    */
  def inverseReal(half: Array[Float]): Array[Double] =
    // The transform of the mirrored spectrum is the sequence, times its length.
    val pairs = new Array[Double](Sizes.elements(2, size))
    loop(size / 2 + 1) { k =>
      pairs(2 * k) = half(2 * k)
      pairs(2 * k + 1) = -half(2 * k + 1)
    }
    loop(1, (size + 1) / 2, 1) { k =>
      pairs(2 * (size - k)) = half(2 * k)
      pairs(2 * (size - k) + 1) = half(2 * k + 1)
    }
    val turned = transform(pairs)
    Array.tabulate(size)(i => turned(2 * i) / size)

  private def transform(input: Array[Double]): Array[Double] =
    val out = new Array[Double](Sizes.elements(2, size))
    split(input, 0, 1, size, out, 0, new Array[Double](Sizes.elements(2, size)))
    out

  // The two output buffers swap roles at each level. A subtransform writes a contiguous range,
  // so sibling subtransforms can share both buffers.
  private def split(input: Array[Double], from: Int, step: Int, n: Int,
                    out: Array[Double], start: Int, work: Array[Double]): Unit =
    if n == 1 then
      out(start) = input(2 * from)
      out(start + 1) = input(2 * from + 1)
    else
      val radix = Fourier.leastFactor(n)
      val span = n / radix
      loop(radix) { r =>
        split(input, from + r * step, step * radix, span, work, start + 2 * r * span, out)
      }
      if radix == 2 then pairs(work, start, span, step, out)
      else loop(n) { k =>
        val first = start + 2 * (k % span)
        val real = sumOf(radix) { r =>
          val i = first + 2 * r * span
          val angle = (r.toLong * k % n).toInt * step
          work(i) * turnCos(angle) + work(i + 1) * turnSin(angle)
        }
        val imag = sumOf(radix) { r =>
          val i = first + 2 * r * span
          val angle = (r.toLong * k % n).toInt * step
          work(i + 1) * turnCos(angle) - work(i) * turnSin(angle)
        }
        out(start + 2 * k) = real
        out(start + 2 * k + 1) = imag
      }

  /** The even samples contribute the same value to frequencies `k` and `k + span`. The odd
    * samples contribute values with opposite signs to those two frequencies.
    */
  private def pairs(work: Array[Double], start: Int, span: Int, step: Int, out: Array[Double]): Unit =
    loop(span) { k =>
      val i = start + 2 * k
      val j = i + 2 * span
      val c = turnCos(k * step)
      val s = turnSin(k * step)
      val x = work(j) * c + work(j + 1) * s
      val y = work(j + 1) * c - work(j) * s
      out(i) = work(i) + x
      out(i + 1) = work(i + 1) + y
      out(j) = work(i) - x
      out(j + 1) = work(i + 1) - y
    }

object Fourier:
  private def leastFactor(n: Int): Int =
    @tailrec def odd(k: Int): Int =
      if k > n / k then n
      else if n % k == 0 then k
      else odd(k + 2)
    if n % 2 == 0 then 2 else odd(3)
