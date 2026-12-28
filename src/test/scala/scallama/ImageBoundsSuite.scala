package scallama

import Fixtures.ok
import scallama.vision.{Image, Size}
import java.io.ByteArrayOutputStream
import javax.imageio.{IIOImage, ImageIO, ImageWriteParam}

/** What an image decoder may hold, and how a reduction is made. */
class ImageBoundsSuite extends munit.FunSuite:
  private def png(picture: java.awt.image.BufferedImage): Array[Byte] =
    val out = new ByteArrayOutputStream
    assert(ImageIO.write(picture, "png", out), "the PNG was not written")
    out.toByteArray

  private def progressive(picture: java.awt.image.BufferedImage): Array[Byte] =
    val writer = ImageIO.getImageWritersByFormatName("jpeg").next()
    val param  = writer.getDefaultWriteParam
    param.setProgressiveMode(ImageWriteParam.MODE_DEFAULT)
    val out    = new ByteArrayOutputStream
    val stream = ImageIO.createImageOutputStream(out)
    try
      writer.setOutput(stream)
      writer.write(null, IIOImage(picture, null, null), param)
    finally
      stream.close()
      writer.dispose()
    out.toByteArray

  /** The same JPEG with the dimensions in its frame header replaced. */
  private def resizedHeader(file: Array[Byte], width: Int, height: Int): Array[Byte] =
    val copy = file.clone
    val at   = copy.indices.find(i => (copy(i) & 0xff) == 0xff && (copy(i + 1) & 0xff) == 0xc2).getOrElse(fail("no progressive frame header"))
    copy(at + 5) = (height >> 8).toByte
    copy(at + 6) = height.toByte
    copy(at + 7) = (width >> 8).toByte
    copy(at + 8) = width.toByte
    copy

  test("the RGB length cannot wrap to zero"):
    intercept[ArithmeticException](Image(65536, 65536, Array.emptyByteArray))

  test("a reduction averages every source block instead of point sampling it") {
    val picture = new java.awt.image.BufferedImage(4, 4, java.awt.image.BufferedImage.TYPE_INT_RGB)
    for x <- 0 until 4; y <- 0 until 4 do picture.setRGB(x, y, if (x + y) % 2 == 0 then 0x000000 else 0xffffff)
    val file  = png(picture)
    val image = Image.decode(file, 4).ok
    assertEquals((image.width, image.height), (2, 2))
    // Every 2 by 2 block has two black and two white pixels; point sampling at (0, 0), (2, 0),
    // (0, 2) and (2, 2) would give black only.
    assert(image.rgb.forall(pixel => (pixel & 0xff) >= 127 && (pixel & 0xff) <= 128), image.rgb.map(_ & 0xff).toSeq)
  }

  test("a Gemma 4 image stays within a limit below the family's least number of cells") {
    for limit <- Seq(1, 8, 69); (width, height) <- Seq((30, 30), (640, 488), (4000, 300)) do
      val size = scallama.vision.Gemma4Vision.targetSize(width, height, cell = 48, minTokens = 70, maxTokens = limit)
      assert((size.width / 48) * (size.height / 48) <= limit, clues(limit, width, height, size))
  }

  test("the sampled size is the size the decoder returns") {
    val picture = new java.awt.image.BufferedImage(9, 7, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val file    = png(picture)
    val size    = Image.sampledDimensions(file, 16).ok
    val image   = Image.decode(file, 16).ok
    assertEquals(size, Size(image.width, image.height))
  }

  test("a progressive JPEG over the coefficient bound is refused from its header") {
    val picture = new java.awt.image.BufferedImage(8, 8, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val file    = resizedHeader(progressive(picture), 20000, 20000)
    assertEquals(Image.dimensions(file).ok, Size(20000, 20000))
    val refused = Image.decode(file)
    assert(refused.left.exists(_.contains("progressive")), refused)
  }

  test("decoder scratch and cumulative image and audio peaks share one allowance") {
    val picture = new java.awt.image.BufferedImage(32, 32, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val file = png(picture)
    val small = ServingLimits.resolve(64L << 20, Map.empty).copy(preparationBytes = 200000, pixels = 1600, samples = 2500)
    Preparation.during(small, 1000) {
      val first = Image.decode(file).ok
      val second = Image.decode(file).ok
      assertEquals(first.width, 32)
      assertEquals(second.width, 16)
      val room = Preparation.current.get
      assertEquals(room.pixelRoom, 320L)
      assert(room.available < small.preparationBytes - 1000 - 16 * (1024 + 256))
      assert(Preparation.reserveSound(2400).isRight)
      assertEquals(Preparation.soundLimit(10000), 100L)
    }
    val jpeg = progressive(picture)
    Preparation.during(small.copy(preparationBytes = 100000), 0) {
      val bigger = resizedHeader(jpeg, 512, 512)
      assert(Image.plan(bigger, 4).left.exists(_.contains("scratch")))
    }
  }
