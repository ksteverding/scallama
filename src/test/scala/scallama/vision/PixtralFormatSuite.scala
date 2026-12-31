package scallama.vision

import java.lang.foreign.{Arena, ValueLayout}
import scala.util.Using
import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.{CpuBackend, KvCacheType, StartProgress}
import scallama.gguf.{GgmlType, Recode}
import scallama.model.Architecture

class PixtralFormatSuite extends munit.FunSuite:
  import PixtralFixture.*

  private val fields = metadata.toMap.updated("clip.vision.embedding_length", Meta.Num(32))

  private def widened(t: Tensor): Tensor =
    val merger = t.name == "mm.patch_merger.weight"
    val dims = if merger then Seq(32, 128) else t.dims.map(d => if d == 16 then 32 else d)
    t.copy(dims = dims, f32 = Vector.tabulate(dims.product)(i => t.f32(i % t.f32.size)))

  private def convert(t: Tensor, tpe: GgmlType): Tensor = tpe match
    case GgmlType.F32 => t
    case GgmlType.BF16 | GgmlType.F16 =>
      val bytes = new Array[Byte](t.f32.length * 2)
      t.f32.zipWithIndex.foreach { (value, i) =>
        val bits = if tpe == GgmlType.F16 then java.lang.Float.floatToFloat16(value) else (java.lang.Float.floatToRawIntBits(value) >>> 16).toShort
        bytes(i * 2) = bits.toByte
        bytes(i * 2 + 1) = (bits >>> 8).toByte
      }
      t.copy(tpe = tpe, f32 = Nil, raw = bytes.toSeq)
    case GgmlType.Q8_0 =>
      val bytes = Using.resource(Arena.ofConfined()) { arena =>
        val data = arena.allocate(GgmlType.Q8_0.byteSize(t.f32.length), 64)
        Recode.eightBit(t.f32.toArray, 1f, data)
        data.toArray(ValueLayout.JAVA_BYTE).toSeq
      }
      t.copy(tpe = tpe, f32 = Nil, raw = bytes)
    case other => fail(s"unexpected format $other")

  private def tensorsOf(tpe: GgmlType): Seq[Tensor] =
    val base = tensors.map(widened)
    if tpe == GgmlType.Q8_0 then base.map(t => if t.dims.length == 2 then convert(t, tpe) else t)
    else base.map(t => if t.dims.length >= 2 then convert(t, tpe) else t)

  private def rows(tpe: GgmlType): Vector[Array[Float]] =
    MadeUpGguf.withFile(fields.toSeq, tensorsOf(tpe)) { file =>
      val vision = PixtralVision(file)
      Using.resource(CpuBackend()) { backend =>
        val encoder = vision.encoder(backend)
        images.map(image => encoder.encode(vision.prepared(image, "x")))
      }
    }

  private def difference(actual: Array[Float], reference: Array[Float]): Float =
    assertEquals(actual.length, reference.length)
    assert(actual.forall(_.isFinite))
    actual.indices.iterator.map(i => Math.abs(actual(i) - reference(i))).max

  test("a projector stored in BF16, F16 or Q8_0 gives the F32 rows within its rounding") {
    val reference = rows(GgmlType.F32)
    for tpe <- Seq(GgmlType.BF16, GgmlType.F16, GgmlType.Q8_0) do
      val actual = rows(tpe)
      assertEquals(actual.length, reference.length)
      val errors = actual.indices.map(i => difference(actual(i), reference(i)))
      val tolerance = tpe match
        case GgmlType.BF16 => 1e-1f
        case GgmlType.F16  => 2e-2f
        case _             => 1e-1f
      assert(errors.max <= tolerance, s"$tpe maximum absolute difference ${errors.max}")
  }

  test("mapped processor products read the stored formats too") {
    val reference = rows(GgmlType.F32)
    for tpe <- Seq(GgmlType.BF16, GgmlType.F16, GgmlType.Q8_0) do
      MadeUpGguf.withFile(fields.toSeq, tensorsOf(tpe)) { file =>
        val vision = PixtralVision(file)
        Using.resource(CpuBackend.forModel(Architecture.NemoChonk, file, KvCacheType.Native, StartProgress.Silent)) { backend =>
          val encoder = vision.encoder(backend)
          for (image, expected) <- images.zip(reference) do
            val actual = encoder.encode(vision.prepared(image, "x"))
            assert(difference(actual, expected) <= 1e-1f, tpe.toString)
        }
      }
  }

  test("a file without the resize keys takes its output width from the projector tensors") {
    val settings = fields -- Set("clip.vision.preproc_image_size", "clip.vision.image_resize_algo", "clip.vision.projection_dim")
    MadeUpGguf.withFile((settings.toSeq :+ ("clip.vision.projection_dim" -> Meta.Num(9216))), tensorsOf(GgmlType.F32)) { file =>
      val vision = PixtralVision(file)
      assertEquals((vision.dim, vision.width, vision.maxTokens), (32, 32, 9))
      assertEquals(vision.targetSize(8, 8), Size(8, 8))
    }
  }

  test("an unknown parameter, a wrong shape and a storage type without a product are refused") {
    def refuses(name: String, metadata: Seq[(String, Meta)], weights: Seq[Tensor]): Unit =
      MadeUpGguf.withFile(metadata, weights) { file =>
        val error = intercept[RuntimeException](PixtralVision(file))
        assert(error.getMessage.contains(name), error.getMessage)
      }
    refuses("clip.vision.unknown", fields.toSeq :+ ("clip.vision.unknown" -> Meta.Num(1)), tensorsOf(GgmlType.F32))
    val shape = "mm.1.weight"
    refuses(shape, fields.toSeq, tensorsOf(GgmlType.F32).map(t => if t.name == shape then t.copy(dims = Seq(32, 64), f32 = Vector.fill(32 * 64)(0f)) else t))
    val matrix = "mm.2.weight"
    refuses(matrix, fields.toSeq, tensorsOf(GgmlType.F32).map(t => if t.name == matrix then t.copy(tpe = GgmlType.Q4_0, f32 = Nil, raw = Seq.fill(GgmlType.Q4_0.byteSize(t.dims.product.toLong).toInt)(0.toByte)) else t))
    val gain = "v.pre_ln.weight"
    refuses(gain, fields.toSeq, tensorsOf(GgmlType.F32).map(t => if t.name == gain then convert(t, GgmlType.F16) else t))
  }
