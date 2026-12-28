package scallama.vision

import scallama.{loop, sumOf}

/** OpenCV bicubic interpolation. A patch takes the float result directly, including
  * values outside the byte range at a sharp edge.
  */
private[vision] object PixtralPixels:
  private final case class Sample(offset: Int, weight: Double)

  private def axis(from: Int, to: Int, stride: Int): Array[Array[Sample]] =
    def cubic(x: Double): Double =
      if x < 1 then 1 + x * x * (1.25 * x - 2.25)
      else -0.75 * (x - 1) * (2 - x) * (2 - x)
    Array.tabulate(to) { i =>
      val center = (i + 0.5) * from / to - 0.5
      val first = Math.floor(center).toInt - 1
      Array.tabulate(4) { j =>
        val source = first + j
        Sample(Math.clamp(source, 0, from - 1) * stride, cubic(Math.abs(center - source)))
      }
    }

  def apply(image: Image, across: Int, down: Int, patch: Int, mean: IArray[Float], std: IArray[Float]): Array[Float] =
    if image.width == across * patch && image.height == down * patch then
      image.patchPixels(patch, Vector.tabulate(across * down)(i => Cell(i % across, i / across)), mean, std)
    else
      val cols = axis(image.width, across * patch, 3)
      val rows = axis(image.height, down * patch, image.width * 3)
      val out  = new Array[Float](scallama.Sizes.rgbSize(cols.length, rows.length))
      loop(rows.length) { y =>
        val vertical = rows(y)
        loop(cols.length) { x =>
          val horizontal = cols(x)
          val tile = y / patch * across + x / patch
          loop(3) { c =>
            val rgb = sumOf(4) { i =>
              val at = vertical(i).offset + c
              vertical(i).weight * sumOf(4) { j =>
                horizontal(j).weight * (image.rgb(at + horizontal(j).offset) & 255)
              }
            }
            val index = ((tile * 3 + c) * patch + y % patch) * patch + x % patch
            out(index) = ((rgb / 255 - mean(c)) / std(c)).toFloat
          }
        }
      }
      out
