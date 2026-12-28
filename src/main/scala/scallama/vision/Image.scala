package scallama.vision

import scallama.Sizes.rgbSize
import scallama.{loop, sumOf, MediaLimits, Preparation}
import java.io.ByteArrayInputStream
import javax.imageio.ImageIO
import javax.imageio.stream.MemoryCacheImageInputStream
import scala.annotation.tailrec
import scala.util.Using

/** An image as 8-bit red, green and blue, row after row. */
final case class Image(width: Int, height: Int, rgb: Array[Byte]):
  require(rgb.length == rgbSize(width, height), "pixel data does not match the size")

  /** This image at another size, resampled with a filter. When shrinking, the filter widens so
    * that detail is averaged, not skipped (the method of Pillow, which the models' own
    * preprocessing uses). Columns come first, then rows, each rounded to 8 bits.
    */
  def resized(toWidth: Int, toHeight: Int, filter: Image.Filter = Image.Filter.Bicubic): Image =
    if toWidth == width && toHeight == height then this
    else
      val wide = Image.resample(rgb, width, height, toWidth, horizontal = true, filter)
      Image(toWidth, toHeight, Image.resample(wide, toWidth, height, toHeight, horizontal = false, filter))

  /** The part of `width × height` pixels whose top left corner is at `left`, `top`. */
  def cropped(left: Int, top: Int, width: Int, height: Int): Image =
    val part = new Array[Byte](rgbSize(width, height))
    for line <- 0 until height do System.arraycopy(rgb, ((top + line) * this.width + left) * 3, part, line * width * 3, width * 3)
    Image(width, height, part)

  /** The pixels of square patches of side `patch`, in the form a patch embedding takes: for
    * the patch at each given grid cell, its channels one after the other, each channel row by
    * row, as values between 0 and 1, then shifted by `mean` and divided by `std`. A patch may
    * reach past the right or lower edge; a pixel there counts as `beyond`, on the scale of 0 to 255.
    */
  def patchPixels(patch: Int, cells: IndexedSeq[Cell], mean: IArray[Float], std: IArray[Float], beyond: Float = 0f): Array[Float] =
    val elems = rgbSize(patch, patch)
    val out   = new Array[Float](Math.multiplyExact(cells.length, elems))
    loop(cells.length) { i =>
      val Cell(column, row) = cells(i)
      loop(3) { c =>
        loop(patch) { y =>
          loop(patch) { x =>
            val (across, down) = (column * patch + x, row * patch + y)
            val value = (if across < width && down < height then (rgb((down * width + across) * 3 + c) & 0xff).toFloat else beyond) / 255f
            out(i * elems + (c * patch + y) * patch + x) = (value - mean(c)) / std(c)
          }
        }
      }
    }
    out

object Image:
  System.setProperty("java.awt.headless", "true")

  /** Shifting and dividing by half the channel range maps pixels from [0, 1] to [-1, 1]
    * when the file gives no mean or standard deviation.
    */
  private[vision] inline val HalfRange = 0.5f

  private val unreadable = "not an image in a supported format (PNG, JPEG, GIF, BMP)"

  /** What a JPEG header adds to the decoder's scratch: whether it keeps coefficients for
    * every source pixel, and how many colour components it has.
    */
  private final case class Jpeg(progressive: Boolean, components: Int)

  /** What a JPEG header says before its scan; other formats have no coefficients at source size. */
  private def jpeg(file: Array[Byte]): Option[Jpeg] =
    def byte(at: Int): Int = file(at) & 0xff
    if file.length < 2 || byte(0) != 0xff || byte(1) != 0xd8 then None
    else
      @tailrec def scan(at: Int, progressive: Boolean, components: Int): Jpeg =
        if at + 1 >= file.length || byte(at) != 0xff then
          if at + 1 >= file.length then Jpeg(progressive, components) else scan(at + 1, progressive, components)
        else
          val marker = byte(at + 1)
          if marker == 0x00 || marker == 0x01 || marker == 0xff || marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd7) then
            scan(if marker == 0xff then at + 1 else at + 2, progressive, components)
          else if marker == 0xda then
            // Separate scans need a full coefficient array even in a sequential JPEG.
            Jpeg(progressive || at + 4 >= file.length || byte(at + 4) != components, components)
          else if marker == 0xd9 then Jpeg(progressive, components)
          else if at + 3 >= file.length then Jpeg(progressive, components)
          else
            val length = (byte(at + 2) << 8) | byte(at + 3)
            val frame  = marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc
            val found  = if frame && at + 9 < file.length then (marker == 0xc2 || marker == 0xc6 || marker == 0xca || marker == 0xce, byte(at + 9)) else (progressive, components)
            scan(at + 2 + length, found._1, if found._2 > 0 then found._2 else components)
      Some(scan(2, progressive = false, components = 3))

  /** Reads the first frame's dimensions without decoding its pixels. */
  def dimensions(file: Array[Byte]): Either[String, Size] =
    Using(MemoryCacheImageInputStream(ByteArrayInputStream(file))) { input =>
      val reader = ImageIO.getImageReaders(input).next()
      try
        reader.setInput(input, true, true)
        require(Set("png", "jpeg", "gif", "bmp")(reader.getFormatName.toLowerCase(java.util.Locale.ROOT)))
        Size(reader.getWidth(0), reader.getHeight(0))
      finally reader.dispose()
    }.toOption.filter(size => size.width > 0 && size.height > 0).toRight(unreadable)

  /** Decodes a PNG, JPEG, GIF or BMP file, or says why it could not. Transparency is dropped.
    * If a source has more pixels than `budget`, it is read at a reduced sampling. So the budget
    * bounds the pixels held in memory, not the camera's pixels. A source larger than the
    * decoder's scratch bound is refused before any pixels are read.
    */
  def decode(file: Array[Byte], budget: Long = MediaLimits.ImagePixels): Either[String, Image] =
    plan(file, budget).flatMap(_.read(file))

  final class Plan private[Image](source: Size, step: Int):
    val size: Size = reduced(source, step)
    /** Sampling determines the raster, and the engine's fixed projector determines its resize and tile grid. */
    def key(file: Array[Byte]): String = s"${scallama.digest(file)}/sample-$step"

    def read(file: Array[Byte]): Either[String, Image] =
      val visits = if averaging(source, step) then source.area * step * step else source.area
      Preparation.work(Preparation.Work.Image, visits).flatMap(_ => decodePixels(file, source, step))

  def sampledDimensions(file: Array[Byte], budget: Long = MediaLimits.ImagePixels): Either[String, Size] =
    plan(file, budget).map(_.size)

  /** Reserves memory before any pixels are read. JPEG and PNG need scanline storage even at
    * reduced sampling. A multi-scan JPEG needs coefficients for the whole source. GIF and BMP
    * can use source-sized intermediate rasters. The source work ceiling is independent.
    */
  def plan(file: Array[Byte], budget: Long = MediaLimits.ImagePixels, model: Option[ImageInput] = None): Either[String, Plan] =
    dimensions(file).flatMap { source =>
      val frame = jpeg(file)
      val multi = frame.exists(_.progressive)
      val kind = if multi then "progressive or multi-scan JPEG" else "image"
      val scratch = if source.area > MediaLimits.ImageSourcePixels then Long.MaxValue else
        val lines = 32768L + source.width * (if frame.isDefined then 256L else 32L)
        val storage = frame match
          case Some(j) if multi => Math.ceilDiv(source.width, 32).toLong * Math.ceilDiv(source.height, 32) * 2048 * j.components
          case None if file.headOption.contains(0x89.toByte) => 0L // PNG scanlines
          case None => source.area * 8
          case _ => 0L
        lines + storage + file.length
      val claim = Preparation.current
      val room = claim.fold(384L << 20)(_.available)
      val pixels = claim.fold(budget)(p => budget.min(p.pixelRoom).min((room - scratch).max(0L) / Preparation.BytesPerPixel))
      def resize(size: Size): Long = model.fold(0L)(_.preparationBytes(size))
      for
        _ <- Either.cond(source.area <= MediaLimits.ImageSourcePixels, (), s"the $kind exceeds the limit of ${MediaLimits.ImageSourcePixels} source pixels")
        _ <- Either.cond(scratch <= room, (), s"the $kind decoder needs $scratch bytes of scratch, limit $room")
        first <- sampling(source, pixels)
        // A model can enlarge its input. Include its real target and horizontal pass when
        // choosing a smaller raster, because a fixed model minimum may itself be too large.
        steps = Iterator.iterate(first)(n => (2L * n).min(source.width.max(source.height)).toInt)
        best <- (if claim.isEmpty then Some(first) else
          steps.takeWhile(_ < source.width.max(source.height)).concat(Iterator.single(source.width.max(source.height))).find { n =>
            val size = reduced(source, n)
            size.area * Preparation.BytesPerPixel + resize(size) <= room - scratch
          }).toRight("image resize exceeds the request preparation budget")
        planned = Plan(source, best)
        _ <- claim.fold[Either[String, Unit]](Right(()))(_.charge(scratch + planned.size.area * Preparation.BytesPerPixel + resize(planned.size), picture = planned.size.area))
      yield planned
    }

  private def tooMany(size: Size, budget: Long): String =
    s"the image is ${size.width} x ${size.height} and could not be read within the limit of $budget decoded pixels"

  /** The smallest sampling step that brings `size` within `budget` pixels. */
  private def sampling(size: Size, budget: Long): Either[String, Int] =
    if budget < 1 then Left(tooMany(size, budget))
    else
      val bySide = Math.max(size.width.toDouble / budget, size.height.toDouble / budget)
      val byArea = Math.sqrt(size.area.toDouble / budget)
      val least  = Math.max(1, Math.ceil(Math.max(bySide, byArea)).toInt)
      Right(Iterator.iterate(least)(_ + 1).find(step => reduced(size, step).area <= budget).getOrElse(least))

  private def reduced(size: Size, step: Int): Size = Size(Math.ceilDiv(size.width, step), Math.ceilDiv(size.height, step))

  /** The most offsets at which a reduction is read to average its blocks. With more, the
    * separate reads would cost more than the alias they remove, and one point sample is taken.
    */
  private val AreaSteps = 4

  private def averaging(size: Size, step: Int): Boolean =
    step > 1 && step <= AreaSteps && size.area * step * step <= MediaLimits.ImageSourcePixels

  private def decodePixels(file: Array[Byte], size: Size, step: Int): Either[String, Image] =
    if step == 1 then decodeAt(file, step, 0, 0)
    else if averaging(size, step) then decodeAverage(file, size, step)
    else decodeAt(file, step, 0, 0)

  /** A reduction by `step` that averages every source block instead of point sampling. ImageIO
    * offers no block average, so each offset of the step is read on its own. Every read is held
    * to the budget that one point-sampled read would have taken.
    */
  private def decodeAverage(file: Array[Byte], size: Size, step: Int): Either[String, Image] =
    val width  = Math.ceilDiv(size.width, step)
    val height = Math.ceilDiv(size.height, step)
    val out    = new Array[Byte](rgbSize(width, height))
    val seen   = new Array[Byte](width * height)
    val offsets = for dx <- 0 until step.min(size.width); dy <- 0 until step.min(size.height) yield (dx, dy)
    offsets.foldLeft[Either[String, Unit]](Right(())) { (sofar, offset) =>
      val (dx, dy) = offset
      sofar.flatMap { _ =>
        decodeAt(file, step, dx, dy).map { sample =>
          loop(sample.height) { y =>
            loop(sample.width) { x =>
              val from  = (y * sample.width + x) * 3
              val to    = (y * width + x) * 3
              val block = y * width + x
              val count = (seen(block) & 0xff) + 1
              seen(block) = count.toByte
              loop(3) { channel =>
                val sum = (out(to + channel) & 0xff) * (count - 1) + (sample.rgb(from + channel) & 0xff)
                out(to + channel) = ((sum + count / 2) / count).toByte
              }
            }
          }
        }
      }
    }.map(_ => Image(width, height, out))

  private def decodeAt(file: Array[Byte], step: Int, offsetX: Int, offsetY: Int): Either[String, Image] =
    Using(MemoryCacheImageInputStream(ByteArrayInputStream(file))) { input =>
      val reader = ImageIO.getImageReaders(input).next()
      try
        reader.setInput(input, true, true)
        val param = reader.getDefaultReadParam()
        param.setSourceSubsampling(step, step, offsetX, offsetY)
        // The reader returns null for a format it does not know and throws on a broken file.
        Option(reader.read(0, param)).map { decoded =>
          val (w, h) = (decoded.getWidth, decoded.getHeight)
          val count  = rgbSize(w, h)
          val argb   = new Array[Int](w * h)
          decoded.getRGB(0, 0, w, h, argb, 0, w)
          // The bytes below the top byte are red, green and blue, in that order.
          Image(w, h, Array.tabulate(count)(i => (argb(i / 3) >> (16 - 8 * (i % 3))).toByte))
        }
      finally reader.dispose()
    }.toOption.flatten.toRight(unreadable)

  /** A resampling filter: its weight at a given distance, and the distance beyond which its weight is zero. */
  enum Filter(val support: Double):
    /** Keys' cubic convolution with a = -0.5. */
    case Bicubic extends Filter(2.0)
    case Bilinear extends Filter(1.0)
    case Lanczos extends Filter(3.0)

    def weight(distance: Double): Double =
      val x = Math.abs(distance)
      this match
        case Bilinear => if x < 1.0 then 1.0 - x else 0.0
        case Lanczos =>
          def sinc(t: Double) = if t == 0 then 1.0 else Math.sin(Math.PI * t) / (Math.PI * t)
          if x < 3 then sinc(x) * sinc(x / 3) else 0.0
        case Bicubic =>
          if x < 1.0 then (1.5 * x - 2.5) * x * x + 1.0
          else if x < 2.0 then (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
          else 0.0

  /** The input pixels that an output pixel is a weighted mean of. They start at `first`, and
    * their weights sum to one.
    */
  private final case class Taps(first: Int, weights: Array[Double])

  /** The taps of every output pixel when `from` pixels become `to`. A filter is as wide as its
    * support when enlarging, and proportionally wider when shrinking.
    */
  private def taps(from: Int, to: Int, filter: Filter): IndexedSeq[Taps] =
    val scale   = from.toDouble / to
    val stretch = Math.max(scale, 1.0)
    val support = filter.support * stretch
    (0 until to).map { o =>
      val center  = (o + 0.5) * scale
      val first   = Math.max(0, (center - support + 0.5).toInt)
      val until   = Math.min(from, (center + support + 0.5).toInt)
      val weights = Array.tabulate(until - first)(k => filter.weight((first + k - center + 0.5) / stretch))
      val total = weights.sum
      Taps(first, weights.map(_ / total))
    }

  /** Resamples one axis of `src` (`width × height`) to `to` pixels. */
  private def resample(src: Array[Byte], width: Int, height: Int, to: Int, horizontal: Boolean, filter: Filter): Array[Byte] =
    val (outW, outH) = if horizontal then (to, height) else (width, to)
    val out          = new Array[Byte](rgbSize(outW, outH))
    val all          = taps(if horizontal then width else height, to, filter)
    // A pixel is addressed by its position along the resampled axis and the line it is on.
    inline def at(lineWidth: Int, line: Int, along: Int, channel: Int): Int =
      (if horizontal then line * lineWidth + along else along * lineWidth + line) * 3 + channel
    loop(to) { o =>
      val Taps(first, weights) = all(o)
      loop(if horizontal then height else width) { line =>
        loop(3) { c =>
          val value = sumOf(weights.length)(k => weights(k) * (src(at(width, line, first + k, c)) & 0xff))
          out(at(outW, line, o, c)) = Math.clamp(Math.round(value), 0L, 255L).toByte
        }
      }
    }
    out
