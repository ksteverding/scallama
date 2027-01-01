package scallama.vision

import scala.util.Using
import scallama.{CardSuite, Fixtures, MadeUpGguf}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scallama.gguf.TensorInfo

/** The image encoder of Inkling 2, at sizes and on a small encoder whose answers were recorded
  * from the publisher's own classes (Transformers, `modeling_inkling2.py`) in double precision,
  * with the matrices that end a layer's branches multiplied by its gains and rounded to half precision, as
  * the engine holds them.
  */
class Inkling2VisionSuite extends CardSuite:
  // The first use of a card compiles its kernels.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val dim = 12

  private def open[A](limit: Int = 8)(check: ImageInput => A): A =
    MadeUpGguf.withFile(Inkling2VisionFixture.metadata(dim), Inkling2VisionFixture.tensors(dim)) { file =>
      check(ImageInput.open(file, limit, limit, 1).getOrElse(fail("the encoder is not known")))
    }

  /** Three by two input rows, the last of each line and column reaching over the picture's edge. */
  private val picture = made(11, 6)

  private def made(width: Int, height: Int): Image = Image(width, height, Array.tabulate(width * height * 3) { i =>
    val (x, y, c) = (i / 3 % width, i / 3 / width, i % 3)
    ((x * 7 + y * 13 + c * 50) % 256).toByte
  })

  private val expected = Seq(
    0.61072f, 0.18593f, -0.44549f, -0.58341f, -0.07274f, 0.51701f, 0.53460f, -0.03953f, -0.57251f, -0.46752f, 0.15521f, 0.60669f,
    0.60903f, -0.78802f, -1.30437f, -0.37562f, 0.96451f, 1.24023f, 0.13898f, -1.11845f, -1.14005f, 0.10020f, 1.22448f, 0.98630f,
    0.18442f, -0.67353f, -0.77966f, -0.02176f, 0.75624f, 0.69957f, -0.13452f, -0.82116f, -0.59957f, 0.28341f, 0.84932f, 0.47022f,
    0.66284f, 0.22226f, -0.46502f, -0.63714f, -0.10099f, 0.54555f, 0.58847f, -0.02008f, -0.60911f, -0.51944f, 0.14565f, 0.65008f,
    0.53446f, -0.02307f, -0.55577f, -0.47293f, 0.13531f, 0.59236f, 0.39310f, -0.24106f, -0.61111f, -0.30040f, 0.34130f, 0.60510f,
    0.60329f, -0.05370f, -0.65178f, -0.52803f, 0.18221f, 0.68927f, 0.43264f, -0.30263f, -0.70610f, -0.32291f, 0.41569f, 0.69381f,
  )

  private def agrees(backend: Backend, within: Float): Unit = open() { input =>
    val encoder = input.encoder(backend)
    // A second picture of another shape in between must leave nothing behind.
    val prepared = input.prepared(picture, "a")
    for image <- Seq(prepared, input.prepared(made(8, 12), "b"), prepared) do
      val rows = encoder.encode(image)
      assertEquals(rows.length, 6 * dim)
      if image == prepared then
        rows.toSeq.zip(expected).zipWithIndex.foreach { case ((row, value), i) => assertEqualsFloat(row, value, within, s"value $i") }
  }

  test("the encoder gives the publisher's rows on the processor")(Using.resource(CpuBackend())(agrees(_, 1e-4f)))

  test("the encoder gives the publisher's rows where its matrices are brought for each product") {
    var brought = 0
    val sharing = new CpuBackend():
      override private[scallama] def imageStage(total: Long, largest: Long, temporary: Boolean, buffers: Long): Option[TensorInfo => Weight] =
        Some { t =>
          brought += 1
          weight(t)
        }
    Using.resource(sharing)(agrees(_, 1e-4f))
    // Six matrices in each of two layers and two of the projector, for three pictures.
    assertEquals(brought, 3 * 14)
  }

  test("the encoder gives the publisher's rows on the card") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend())(agrees(_, 1e-2f))
  }

  test("a picture keeps its size in a grid of whole cells, and one with too many is made smaller") {
    open(limit = 6) { input =>
      // Width and height in pixels, columns and rows of 4 pixels, and the size the encoder is given.
      val chosen = Seq(
        (1, 1) -> ((1, 1), (1, 1)), (4, 4) -> ((1, 1), (4, 4)), (5, 4) -> ((2, 1), (5, 4)), (11, 6) -> ((3, 2), (11, 6)),
        (24, 3) -> ((6, 1), (24, 3)), (40, 40) -> ((2, 2), (8, 8)), (25, 4) -> ((6, 1), (24, 4)), (4000, 2) -> ((6, 1), (24, 4)))
      for ((w, h), ((columns, rows), (width, height))) <- chosen do
        val image = input.prepared(made(w, h), "a")
        assertEquals((image.columns, image.rows), (columns, rows), s"$w x $h")
        assertEquals((image.image.width, image.image.height), (width, height), s"$w x $h")
        assertEquals(input.targetSize(w, h), Size(columns * 4, rows * 4), s"$w x $h")
    }
  }
