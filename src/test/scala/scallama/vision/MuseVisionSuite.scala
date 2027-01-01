package scallama.vision

import scallama.{CardSuite, Fixtures, MadeUpGguf}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import scala.util.Using

/** The image encoder of Muse Glimmer 1.5, at sizes and on a small encoder whose answers were
  * recorded from the publisher's own classes (Transformers, pull request 52262) with the
  * matrices rounded to half precision, as the engine holds them.
  */
class MuseVisionSuite extends CardSuite:
  // The first use of a card compiles its kernels.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val dim = 12
  private val tensors = MuseVisionFixture.tensors(dim)
  private def metadata(kind: String = MuseVision.Kind) = MuseVisionFixture.metadata(dim, kind)

  private def open[A](kind: String = MuseVision.Kind, limit: Int = 8)(check: Option[ImageInput] => A): A =
    MadeUpGguf.withFile(metadata(kind), tensors)(file => check(ImageInput.open(file, limit, limit, 1)))

  /** Three by two input rows: six windows, some of them with positions beyond the table's edge. */
  private val picture = Image(12, 8, Array.tabulate(12 * 8 * 3) { i =>
    val (x, y, c) = (i / 3 % 12, i / 3 / 12, i % 3)
    ((x * 7 + y * 13 + c * 50) % 256).toByte
  })

  private val expected = Seq(
    0.61628f, -1.28380f, -0.50899f, 1.32667f, 0.39685f, -1.36017f, -0.28285f, 1.38377f, 0.16687f, -1.39774f, -0.04927f, 1.40222f,
    0.84874f, -1.13922f, -0.75348f, 1.20260f, 0.65184f, -1.25760f, -0.54647f, 1.30340f, 0.43725f, -1.34001f, -0.32439f, 1.36759f,
    0.85323f, -1.13065f, -0.75875f, 1.19423f, 0.65821f, -1.24966f, -0.55342f, 1.29614f, 0.44464f, -1.33343f, -0.33230f, 1.36174f,
    0.76586f, -1.19654f, -0.66592f, 1.25234f, 0.56045f, -1.29954f, -0.45146f, 1.33742f, 0.33920f, -1.36589f, -0.22420f, 1.38513f,
    -0.49411f, 1.31483f, 0.38420f, -1.34664f, -0.27138f, 1.36916f, 0.15641f, -1.38247f, -0.04021f, 1.38587f, -0.07659f, -1.37994f,
    -0.67581f, 1.25257f, 0.57090f, -1.29965f, -0.46282f, 1.33803f, 0.35037f, -1.36797f, -0.23520f, 1.38762f, 0.11793f, -1.39819f,
  )

  private def agrees(backend: Backend, within: Float): Unit = open() { input =>
    val encoder = input.get.encoder(backend)
    // A second picture of another shape in between must leave nothing behind.
    val prepared = PreparedImage(picture, 3, 2, "a")
    for image <- Seq(prepared, PreparedImage(Image(8, 12, picture.rgb), 2, 3, "b"), prepared) do
      val rows = encoder.encode(image)
      assertEquals(rows.length, 6 * dim)
      if image == prepared then
        rows.toSeq.zip(expected).zipWithIndex.foreach { case ((row, value), i) => assertEqualsFloat(row, value, within, s"value $i") }
  }

  test("the encoder gives the publisher's rows on the processor")(Using.resource(CpuBackend())(agrees(_, 2e-4f)))

  // Half precision is what the card computes in. Rounding the matrices to it alone moves a value
  // of the publisher's own encoder by 0.007 here.
  test("the encoder gives the publisher's rows on the card") {
    assume(Fixtures.hasCuda, "no CUDA device")
    Using.resource(CudaBackend())(agrees(_, 1e-2f))
  }

  test("a picture takes the grid of cells that the publisher's processor chooses") {
    // Width and height in pixels, then columns and rows of 28 pixels with 4,096 and 1,024 rows at most.
    val chosen = Seq(
      (100, 100) -> ((4, 4), (4, 4)), (1000, 1000) -> ((36, 36), (32, 32)), (3000, 3000) -> ((64, 64), (32, 32)),
      (640, 480) -> ((23, 17), (23, 17)), (1920, 1080) -> ((69, 39), (42, 24)), (1080, 1920) -> ((39, 69), (24, 42)),
      (10, 10) -> ((1, 1), (1, 1)), (3000, 10) -> ((108, 1), (108, 1)), (23, 37) -> ((1, 2), (1, 2)),
      (126, 84) -> ((5, 3), (5, 3)), (3000, 4000) -> ((55, 73), (27, 36)), (777, 333) -> ((28, 12), (28, 12)))
    for ((w, h), (many, few)) <- chosen; ((columns, rows), most) <- Seq(many -> 4096, few -> 1024) do
      assertEquals(MuseVision.targetSize(w, h, 28, most), Size(columns * 28, rows * 28), s"$w x $h in $most")
  }

  test("a strip whose length alone passes the limit is held to it") {
    assertEquals(MuseVision.targetSize(200000, 20, 28, 1024), Size(1024 * 28, 28))
    assertEquals(MuseVision.targetSize(20, 200000, 28, 1024), Size(28, 1024 * 28))
  }

  test("windows hold every patch once, row by row, and are smaller at the far edges") {
    val windows = MuseVision.windows(5, 3, 2)
    assertEquals(windows.map(_.length), Seq(4, 4, 2, 2, 2, 1))
    assertEquals(windows.head, Seq(Cell(0, 0), Cell(1, 0), Cell(0, 1), Cell(1, 1)))
    assertEquals(windows.flatten.toSet.size, 15)
  }

  test("an encoder of release 1.0 is not read as one of 1.5") {
    open(kind = "muse-glimmer")(input => assertEquals(input, None))
    MadeUpGguf.withFile(metadata("muse-glimmer"), tensors) { file =>
      val parts = scallama.UnknownParts.of("muse", Some(file), sees = false, hears = false, speaks = false)
      assertEquals(parts.images, Some("muse-glimmer"))
      assert(parts.noImages.exists(_.contains("muse-glimmer")), parts.noImages.toString)
      val _ = intercept[IllegalArgumentException](MuseVision(file))
    }
  }

  test("a projector wider inside than what it reads is refused, for its products share a buffer") {
    val wide = tensors.map {
      case t if t.name.startsWith("mm.") =>
        val dims = t.name match
          case "mm.0.weight" => Seq(80, 64)
          case "mm.1.weight" => Seq(80, 80)
          case _             => Seq(dim, 80)
        MadeUpGguf.Tensor(t.name, dims, f32 = Seq.fill(dims.product)(0.1f))
      case t => t
    }
    MadeUpGguf.withFile(metadata(), wide) { file =>
      Using.resource(CpuBackend()) { backend =>
        val refused = intercept[IllegalArgumentException](ImageInput.open(file, 8, 8, 1).get.encoder(backend))
        assert(refused.getMessage.contains("80 values wide"), refused.getMessage)
      }
    }
  }
