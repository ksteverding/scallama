package scallama.vision

import scala.util.Using
import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.model.Architecture
import scallama.tokenizer.Tokenizer

/** The encoder inside the Mistral 3 files of the Ollama store: the made-up projector's weights under the store's names. */
class PixtralInsideSuite extends munit.FunSuite:
  import PixtralFixture.*

  private val Family = Architecture.Mistral3.id
  private val names = Seq("v.patch_embd" -> "v.patch_conv", "v.pre_ln" -> "v.encoder_norm", "mm.input_norm" -> "mm.norm",
    "mm.patch_merger" -> "mm.patch_merger.merging_layer", "mm.1" -> "mm.linear_1", "mm.2" -> "mm.linear_2",
    ".ln1" -> ".attn_norm", ".ln2" -> ".ffn_norm", ".attn_out" -> ".attn_output")

  private def number(key: String) = metadata.toMap.apply(key).asInstanceOf[Meta.Num]
  private val settings = Seq("image_size", "patch_size", "embedding_length", "feed_forward_length", "block_count", "attention.head_count")
    .map(key => s"$Family.vision.$key" -> number(s"clip.vision.$key")) ++ Seq(
      s"$Family.vision.rope.freq_base" -> Meta.Real(10000f), s"$Family.spatial_merge_size" -> number("clip.vision.spatial_merge_size"))

  /** The rows of a matrix from pairs that are neighbours to pairs across the halves of a head. */
  private def apart(t: Tensor): Tensor =
    val heads = number("clip.vision.attention.head_count").value
    val width = t.dims.last
    val pairs = t.dims.head / heads / 2
    val rows = for head <- 0 until heads; half <- 0 until 2; pair <- 0 until pairs yield head * 2 * pairs + 2 * pair + half
    t.copy(f32 = rows.flatMap(row => t.f32.slice(row * width, (row + 1) * width)))

  private val stored = tensors.filterNot(_.name == PixtralVision.Break).map { t =>
    val own = if t.name.contains("attn_q") || t.name.contains("attn_k") then apart(t) else t
    own.copy(name = names.foldLeft(t.name) { case (name, (from, to)) => name.replace(from + ".weight", to + ".weight") })
  }
  private val separator = tensors.find(_.name == PixtralVision.Break).get.f32
  private val embeddings = Tensor("token_embd.weight", Seq(3, separator.size), f32 = Seq.fill(separator.size)(7f) ++ separator ++ Seq.fill(separator.size)(9f))
  private val words = "tokenizer.ggml.tokens" -> Meta.Strings(Seq("[IMG]", PixtralVision.BreakToken, "[IMG_END]"))
  private val header = Seq("general.architecture" -> Meta.Str(Family), words) ++ settings

  test("an encoder inside a model file gives the rows of the same encoder in a projector file") {
    MadeUpGguf.withFile(header, embeddings +: stored) { file =>
      val vision = ImageInput.open(file, 64, 64, 1).get.asInstanceOf[PixtralVision]
      Using.resource(CpuBackend()) { backend =>
        val encoder = vision.encoder(backend)
        val apart = MadeUpGguf.withFile(metadata, tensors) { own =>
          val projector = PixtralVision(own)
          images.map(image => projector.encoder(backend).encode(projector.prepared(image, "x")))
        }
        for (image, want) <- images.zip(apart) do
          val got = encoder.encode(vision.prepared(image, "x"))
          assertEquals(got.length, want.length)
          for i <- got.indices do assertEqualsFloat(got(i), want(i), 1e-5f, clues(i))
      }
    }
  }

  test("another family's file, and one without the row break's token, are not taken for one") {
    MadeUpGguf.withFile(header.updated(0, "general.architecture" -> Meta.Str("llama")), embeddings +: stored) { file =>
      assertEquals(PixtralInside.of(file, "llama", 64), None)
    }
    MadeUpGguf.withFile(header.filterNot(_ == words) :+ (words._1 -> Meta.Strings(Seq("a", "b", "c"))), embeddings +: stored) { file =>
      val refusal = intercept[IllegalArgumentException](PixtralInside.of(file, Family, 64))
      assert(refusal.getMessage.contains("[IMG_BREAK]"), refusal.getMessage)
    }
  }

  test("a Mistral 3 vocabulary splits numbers as Tekken does, whatever its file calls it") {
    def tokens(architecture: String, pre: String) =
      val vocabulary = Seq("general.architecture" -> Meta.Str(architecture), "tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.pre" -> Meta.Str(pre),
        "tokenizer.ggml.tokens" -> Meta.Strings(Seq("1", "2", "12")), "tokenizer.ggml.token_type" -> Meta.Ints(Seq(1, 1, 1)),
        "tokenizer.ggml.merges" -> Meta.Strings(Seq("1 2")), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
        "tokenizer.ggml.bos_token_id" -> Meta.Num(0))
      MadeUpGguf.withFile(vocabulary, Nil)(file => Tokenizer.fromGguf(file).encode("121").toSeq)
    assertEquals(tokens("llama", "default"), Seq(2, 0))
    for pre <- Seq("default", "llama-bpe", "tekken") do assertEquals(tokens(Family, pre), tokens("llama", "tekken"), pre)
    assertNotEquals(tokens(Family, "default"), Seq(2, 0))
  }
