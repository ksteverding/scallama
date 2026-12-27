package scallama.vision

import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.gguf.GgufFile

/** A two-block Pixtral projector for the tiny NemoChonk decoder. The reference stores the
  * weights, input pixels and answers together so the GGUF can be made at test time.
  */
private[scallama] object PixtralFixture:
  val metadata: Seq[(String, Meta)] = Seq(
    "general.architecture" -> Meta.Str("clip"),
    "general.type" -> Meta.Str("mmproj"),
    "clip.has_vision_encoder" -> Meta.Bool(true),
    "clip.projector_type" -> Meta.Str("pixtral"),
    "clip.rope.freq_base" -> Meta.Real(10000f),
    "clip.use_silu" -> Meta.Bool(true),
    "clip.vision.projection_dim" -> Meta.Num(32),
    "clip.vision.image_size" -> Meta.Num(12),
    "clip.vision.preproc_image_size" -> Meta.Num(12),
    "clip.vision.image_resize_algo" -> Meta.Str("bicubic_opencv"),
    "clip.vision.image_mean" -> Meta.Floats(Seq(0.48145466f, 0.4578275f, 0.40821073f)),
    "clip.vision.image_std" -> Meta.Floats(Seq(0.26862954f, 0.26130258f, 0.27577711f)),
    "clip.vision.patch_size" -> Meta.Num(2),
    "clip.vision.spatial_merge_size" -> Meta.Num(2),
    "clip.vision.embedding_length" -> Meta.Num(16),
    "clip.vision.feed_forward_length" -> Meta.Num(32),
    "clip.vision.block_count" -> Meta.Num(2),
    "clip.vision.attention.head_count" -> Meta.Num(2),
    "clip.vision.attention.layer_norm_epsilon" -> Meta.Real(1e-5f),
  )

  private lazy val data = ujson.read(Using.resource(getClass.getResourceAsStream("/nemochonk/vision.json"))(_.readAllBytes()))
  private def ints(values: ujson.Value) = values.arr.iterator.map(_.num.toInt).toVector
  private def floats(values: ujson.Value) = values.arr.iterator.map(_.num.toFloat).toArray

  lazy val tensors: Seq[Tensor] = data("weights").obj.iterator.map { (name, weight) =>
    Tensor(name, ints(weight("shape")), f32 = floats(weight("values")).toIndexedSeq)
  }.toVector

  lazy val images: Vector[Image] = data("images").arr.iterator.map { image =>
    Image(image("width").num.toInt, image("height").num.toInt, ints(image("rgb")).map(_.toByte).toArray)
  }.toVector

  def expected(image: Int, stage: String): Array[Float] = floats(data("images")(image)(stage))

  final case class Example(name: String, parts: Vector[Int], ids: Vector[Int], logits: Array[Float])
  lazy val prompts: Vector[Example] = data("prompts").arr.iterator.map { p =>
    Example(p("name").str, ints(p("parts")), ints(p("ids")), floats(p("logits")))
  }.toVector

  def withDecoder[A](run: GgufFile => A): A =
    val path = Files.createTempFile(Path.of("target"), "nemochonk", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, path, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)
