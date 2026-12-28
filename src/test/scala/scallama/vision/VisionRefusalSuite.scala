package scallama.vision

import scallama.{MadeUpGguf, Prompt, PromptEncoder, Rejection, VisionSuite}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.vision.Gemma4TowerFixture.withGemma4Tower
import scallama.tokenizer.{ChatTemplate, Media, Message, Role, Tokenizer}

import scala.util.{Failure, Success, Try, Using}

/** Projector loading and encoding on the CPU with synthetic GGUF files. */
class VisionRefusalSuite extends munit.FunSuite:
  test("a patch kernel that is not four-dimensional is refused by name"):
    MadeUpGguf.withFile(Nil, Seq(Tensor("v.patch_embd.weight", Seq(4, 3, 2)))) { file =>
      val cpu = CpuBackend()
      try
        val thrown = intercept[IllegalArgumentException] {
          VisionTransformer(cpu, file, width = 4, heads = 2, layers = 0, eps = 1e-6f, maxCells = 1)
        }
        assert(thrown.getMessage.contains("v.patch_embd.weight"), thrown.getMessage)
      finally cpu.close()
    }

  test("a patch kernel of rank two with the same bytes is read as flattened patches"):
    val block = Seq(
      Tensor("v.blk.0.attn_qkv.weight", Seq(12, 4)), Tensor("v.blk.0.attn_qkv.bias", Seq(12)),
      Tensor("v.blk.0.attn_out.weight", Seq(4, 4)), Tensor("v.blk.0.attn_out.bias", Seq(4)),
      Tensor("v.blk.0.ln1.weight", Seq(4)), Tensor("v.blk.0.ln1.bias", Seq(4)),
      Tensor("v.blk.0.ln2.weight", Seq(4)), Tensor("v.blk.0.ln2.bias", Seq(4)),
      Tensor("v.blk.0.ffn_up.weight", Seq(8, 4)), Tensor("v.blk.0.ffn_up.bias", Seq(8)),
      Tensor("v.blk.0.ffn_down.weight", Seq(4, 4)), Tensor("v.blk.0.ffn_down.bias", Seq(4)),
    )
    val tensors = Seq(Tensor("v.patch_embd.weight", Seq(4, 12)), Tensor("v.patch_embd.bias", Seq(4))) ++ block
    MadeUpGguf.withFile(Nil, tensors) { file =>
      val cpu = CpuBackend()
      try
        val transformer = VisionTransformer(cpu, file, width = 4, heads = 2, layers = 1, eps = 1e-6f, maxCells = 1)
        assertEquals(transformer.patchElems, 12)
      finally cpu.close()
    }

  test("a Gemma 4 tower whose pixels are normalized again is refused by name"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma4v"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(3),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
      "clip.vision.projection_dim" -> Meta.Num(4),
      "clip.vision.image_mean" -> Meta.Floats(Seq(0.5f, 0.5f, 0.5f)),
      "clip.vision.image_std" -> Meta.Floats(Seq(0.5f, 0.5f, 0.5f)),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Gemma4Tower(_))
    }
    assert(thrown.getMessage.contains("image_mean") || thrown.getMessage.contains("image_std"), thrown.getMessage)

  test("an LFM2 tile that is not whole merged rows is refused by name"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("d1omni_v"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
      "clip.vision.preproc_tile_size" -> Meta.Num(500),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Seq(Tensor("mm.2.weight", Seq(4, 8))))(Lfm2Vision(_))
    }
    assert(thrown.getMessage.contains("preproc_tile_size"), thrown.getMessage)

  test("an LFM2 tile size is not checked when tiling cannot happen"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("d1omni_v"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
      "clip.vision.preproc_tile_size" -> Meta.Num(513),
      "clip.vision.preproc_max_tiles" -> Meta.Num(1),
    )
    MadeUpGguf.withFile(metadata, Seq(Tensor("mm.2.weight", Seq(4, 8)))) { file =>
      val vision = Lfm2Vision(file)
      assertEquals(vision.grid(Size(4096, 4096)), None)
    }

  test("a Gemma 3 projector with a zero patch or scale is refused by its key"):
    def refused(patch: Int, scale: Int, key: String): Unit =
      val metadata = Seq(
        "clip.vision.projector_type" -> Meta.Str("gemma3"),
        "clip.vision.patch_size" -> Meta.Num(patch),
        "clip.vision.image_size" -> Meta.Num(4),
        "clip.vision.projector.scale_factor" -> Meta.Num(scale),
        "clip.vision.embedding_length" -> Meta.Num(8),
        "clip.vision.attention.head_count" -> Meta.Num(2),
        "clip.vision.block_count" -> Meta.Num(0),
      )
      val thrown = intercept[IllegalArgumentException] {
        MadeUpGguf.withFile(metadata, Nil)(Gemma3Vision(_))
      }
      assert(thrown.getMessage.contains(key), thrown.getMessage)
    refused(0, 2, "clip.vision.patch_size")
    refused(2, 0, "clip.vision.projector.scale_factor")

  test("a Gemma 3 projector whose patches leave no pooled group is refused by its key"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma3"),
      "clip.vision.patch_size" -> Meta.Num(3),
      "clip.vision.image_size" -> Meta.Num(4),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(0),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Gemma3Vision(_))
    }
    assert(thrown.getMessage.contains("image_size"), thrown.getMessage)

  test("a Gemma 3 image smaller than one patch is refused by its key"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma3"),
      "clip.vision.patch_size" -> Meta.Num(3),
      "clip.vision.image_size" -> Meta.Num(2),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(0),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Gemma3Vision(_))
    }
    assert(thrown.getMessage.contains("image_size"), thrown.getMessage)

  test("a Gemma 3 image whose last patch and pool group are partial is read with the border cropped"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma3"),
      "clip.vision.patch_size" -> Meta.Num(3),
      "clip.vision.image_size" -> Meta.Num(10),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(4),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
    )
    // A patch 3 by 3 pixels, four channels, and one block of the tower; nine patches, of which
    // the last column and row are partial and only the first group of four becomes an input row.
    val tensors = Seq(
      Tensor("v.patch_embd.weight", Seq(4, 27)), Tensor("v.patch_embd.bias", Seq(4)),
      Tensor("v.blk.0.attn_qkv.weight", Seq(12, 4)), Tensor("v.blk.0.attn_qkv.bias", Seq(12)),
      Tensor("v.blk.0.attn_out.weight", Seq(4, 4)), Tensor("v.blk.0.attn_out.bias", Seq(4)),
      Tensor("v.blk.0.ln1.weight", Seq(4)), Tensor("v.blk.0.ln1.bias", Seq(4)),
      Tensor("v.blk.0.ln2.weight", Seq(4)), Tensor("v.blk.0.ln2.bias", Seq(4)),
      Tensor("v.blk.0.ffn_up.weight", Seq(8, 4)), Tensor("v.blk.0.ffn_up.bias", Seq(8)),
      Tensor("v.blk.0.ffn_down.weight", Seq(4, 4)), Tensor("v.blk.0.ffn_down.bias", Seq(4)),
      Tensor("v.position_embd.weight", Seq(9, 4)),
      Tensor("v.post_ln.weight", Seq(4)), Tensor("v.post_ln.bias", Seq(4)),
      Tensor("mm.soft_emb_norm.weight", Seq(4)),
      Tensor("mm.input_projection.weight", Seq(4, 2)),
    )
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val vision = Gemma3Vision(file)
      assertEquals((vision.across, vision.groups), (3, 1))
      assertEquals(vision.targetSize(7, 11), Size(10, 10))
      val cpu = CpuBackend()
      try
        val prepared = vision.prepared(Image(10, 10, Array.fill(10 * 10 * 3)(0x40.toByte)), "made-up")
        assertEquals((prepared.columns, prepared.rows), (1, 1))
        assertEquals(vision.encoder(cpu).encode(prepared).length, 2)
      finally cpu.close()
    }

  test("an Idefics3 projector with a zero or overflowing tile is refused by its key"):
    def refused(patch: Int, merge: Int): Unit =
      val metadata = Seq(
        "clip.vision.projector_type" -> Meta.Str("idefics3"),
        "clip.vision.image_size" -> Meta.Num(4),
        "clip.vision.patch_size" -> Meta.Num(patch),
        "clip.vision.projector.scale_factor" -> Meta.Num(merge),
        "clip.vision.embedding_length" -> Meta.Num(8),
        "clip.vision.attention.head_count" -> Meta.Num(2),
        "clip.vision.block_count" -> Meta.Num(0),
        "clip.vision.attention.layer_norm_epsilon" -> Meta.Real(1e-6f),
      )
      val thrown = intercept[IllegalArgumentException] {
        MadeUpGguf.withFile(metadata, Nil)(Idefics3Vision(_))
      }
      assert(thrown.getMessage.contains("clip.vision.projector.scale_factor"), thrown.getMessage)
    refused(4, 0)
    refused(Int.MaxValue, 2)

  test("a video cell can cover more pixels than an Int holds"):
    assertEquals(Qwen3Vision.frameSize(2, Size(1, 1), 65536, 1), Some(Size(65536, 65536)))

  test("the patch buffer must fit all rows of a Gemma image"):
    val meta = Seq("clip.vision.projector_type" -> Meta.Str("gemma4uv"), "clip.vision.patch_size" -> Meta.Num(1024),
      "clip.vision.projection_dim" -> Meta.Num(4))
    MadeUpGguf.withFile(meta, Nil)(file => intercept[ArithmeticException](Gemma4Vision(file)))

  test("an LFM3 projector with a zero or overflowing tile is refused by its key"):
    def refused(patch: Int, merge: Int, key: String): Unit =
      val metadata = Seq(
        "clip.vision.projector_type" -> Meta.Str("lfm3vl"),
        "clip.vision.patch_size" -> Meta.Num(patch),
        "clip.vision.spatial_merge_size" -> Meta.Num(merge),
        "clip.vision.embedding_length" -> Meta.Num(8),
        "clip.vision.attention.head_count" -> Meta.Num(2),
        "clip.vision.block_count" -> Meta.Num(1),
        "clip.vision.projection_dim" -> Meta.Num(4),
        "clip.vision.image_min_pixels" -> Meta.Num(8),
        "clip.vision.image_max_pixels" -> Meta.Num(64),
      )
      val thrown = intercept[IllegalArgumentException] {
        MadeUpGguf.withFile(metadata, Nil)(Lfm3Vision(_))
      }
      assert(thrown.getMessage.contains(key), thrown.getMessage)
    refused(0, 2, "clip.vision.patch_size")
    refused(16, 0, "clip.vision.spatial_merge_size")
    refused(Int.MaxValue, 2, "clip.vision.spatial_merge_size")
    refused(32768, 2, "clip.vision.spatial_merge_size")

  test("a Qwen3-VL projector with a zero merge size is refused by its key"):
    val metadata = Seq(
      "clip.projector_type" -> Meta.Str("qwen3vl_merger"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.spatial_merge_size" -> Meta.Num(0),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(0),
      "clip.vision.projection_dim" -> Meta.Num(4),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Qwen3Vision(_))
    }
    assert(thrown.getMessage.contains("spatial_merge_size"), thrown.getMessage)

  test("a Gemma 4 tower with a zero merge factor is refused by its key"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma4v"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(0),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(0),
      "clip.vision.projection_dim" -> Meta.Num(4),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Gemma4Tower(_))
    }
    assert(thrown.getMessage.contains("scale_factor"), thrown.getMessage)

  test("a unified Gemma 4 projector with a zero scale factor is refused by its key"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("gemma4uv"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(0),
      "clip.vision.projection_dim" -> Meta.Num(4),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Nil)(Gemma4Vision(_))
    }
    assert(thrown.getMessage.contains("scale_factor"), thrown.getMessage)

  test("an LFM2 projector with a zero patch size is refused by its key"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("d1omni_v"),
      "clip.vision.patch_size" -> Meta.Num(0),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
    )
    val thrown = intercept[IllegalArgumentException] {
      MadeUpGguf.withFile(metadata, Seq(Tensor("mm.2.weight", Seq(4, 8))))(Lfm2Vision(_))
    }
    assert(thrown.getMessage.contains("patch_size"), thrown.getMessage)

  private def gemmaMetadata(side: Int, layers: Int): Seq[(String, Meta)] = Seq(
    "clip.vision.projector_type" -> Meta.Str("gemma3"),
    "clip.vision.patch_size" -> Meta.Num(2),
    "clip.vision.image_size" -> Meta.Num(side),
    "clip.vision.projector.scale_factor" -> Meta.Num(1),
    "clip.vision.embedding_length" -> Meta.Num(4),
    "clip.vision.attention.head_count" -> Meta.Num(2),
    "clip.vision.block_count" -> Meta.Num(layers),
  )

  test("a Gemma 3 image too large for one source is refused cleanly"):
    val markers = Seq("<eos>", "<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>")
    val letters = "usermodel\u010a".distinct.map(_.toString).toSeq // GPT-2 spells the newline byte as Ċ.
    val metadata = gemmaMetadata(side = 130, layers = 1) ++ Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(markers ++ letters),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(markers.size)(3) ++ Seq.fill(letters.size)(1)),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      Try(ImageInput.open(file, wholeLimit = 8192, orderedLimit = 2048, orderedFloor = 256)) match
        case Failure(_: IllegalArgumentException) => ()
        case Failure(error) => throw error
        case Success(vision) =>
          val encoder = PromptEncoder("Gemma 3", Tokenizer.fromGguf(file), Some(ChatTemplate.Gemma3), vision, None,
            stableHistory = false, videoRoom = 0, contextSize = 8192)
          assert(encoder.supportsImages)
          val image = Media.Image(VisionSuite.disc(8, 0xffffff, 0))
          val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark, media = Seq(image))))
          val encoded = encoder.encode(prompt)
          assert(encoded.left.exists {
            case Rejection.InvalidInput(_) | Rejection.PassOverflow(_, _) => true
            case _ => false
          }, encoded)
    }

  test("LFM2 refuses invalid tile geometry when tiling is enabled"):
    val base = Seq(
      "clip.vision.projector_type" -> Meta.Str("d1omni_v"),
      "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.projector.scale_factor" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(8),
      "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1),
    )
    val invalid = Seq((-512, 2, 10), (0, 2, 10), (512, 5, 4))
    val accepted = invalid.filter { (tile, minimum, maximum) =>
      val metadata = base ++ Seq(
        "clip.vision.preproc_tile_size" -> Meta.Num(tile),
        "clip.vision.preproc_min_tiles" -> Meta.Num(minimum),
        "clip.vision.preproc_max_tiles" -> Meta.Num(maximum),
      )
      MadeUpGguf.withFile(metadata, Seq(Tensor("mm.2.weight", Seq(4, 8)))) { file =>
        Try(Lfm2Vision(file)) match
          case Failure(_: IllegalArgumentException) => false
          case Failure(error) => throw error
          case Success(_) => true
      }
    }
    assert(accepted.isEmpty, accepted)

  test("a zero-block Gemma 3 tower is refused cleanly or encodes its patch"):
    val tensors = Seq(
      Tensor("v.patch_embd.weight", Seq(4, 12)), Tensor("v.patch_embd.bias", Seq(4)),
      Tensor("v.position_embd.weight", Seq(1, 4)),
      Tensor("v.post_ln.weight", Seq(4)), Tensor("v.post_ln.bias", Seq(4)),
      Tensor("mm.soft_emb_norm.weight", Seq(4)), Tensor("mm.input_projection.weight", Seq(4, 2)),
    )
    MadeUpGguf.withFile(gemmaMetadata(side = 2, layers = 0), tensors) { file =>
      Using.resource(CpuBackend()) { cpu =>
        Try {
          val vision = ImageInput.open(file, wholeLimit = 1024, orderedLimit = 2048, orderedFloor = 256)
            .getOrElse(fail("the Gemma 3 projector was not recognized"))
          (vision, vision.encoder(cpu))
        } match
          case Failure(_: IllegalArgumentException) => ()
          case Failure(error) => throw error
          case Success((vision, encoder)) =>
            val prepared = vision.prepared(Image(2, 2, new Array[Byte](12)), "made-up")
            assertEquals(encoder.encode(prepared).length, 2)
      }
    }

  test("a Gemma 4 tower with zero attention heads is refused at load"):
    Using.resource(CpuBackend()) { cpu =>
      intercept[IllegalArgumentException] {
        withGemma4Tower(heads = 0)(_.encoder(cpu))
      }
    }

  test("Gemma 4 standardizes pooled patches before normalizing and projecting"):
    val standardization = Seq(
      Tensor("v.std_bias", Seq(4), f32 = Seq(1f, 2f, 0f, 0f)),
      Tensor("v.std_scale", Seq(4), f32 = Seq(2f, 0.5f, 1f, 1f)),
    )
    withGemma4Tower(heads = 1, extra = standardization) { vision =>
      Using.resource(CpuBackend()) { cpu =>
        val image = PreparedImage(Image(1, 1, Array[Byte](0, 0, 0)), 1, 1, "patch")
        val projected = vision.encoder(cpu).encode(image)
        // Pooling gives [2, 4, 0, 0]. Bias and scale turn it into [2, 1, 0, 0].
        val rms = Math.sqrt(1.25 + 1e-6)
        assertEqualsDouble(projected(0).toDouble, 2 / rms, 1e-5)
        assertEqualsDouble(projected(1).toDouble, 1 / rms, 1e-5)
      }
    }

  test("a one-kernel LFM3 projector does not silently drop a video frame, and a two-kernel one reads both"):
    val metadata = Seq(
      "clip.vision.projector_type" -> Meta.Str("lfm3vl"),
      "clip.vision.patch_size" -> Meta.Num(1),
      "clip.vision.spatial_merge_size" -> Meta.Num(2),
      "clip.vision.embedding_length" -> Meta.Num(4),
      "clip.vision.attention.head_count" -> Meta.Num(1),
      "clip.vision.attention.head_count_kv" -> Meta.Num(1),
      "clip.vision.block_count" -> Meta.Num(1),
      "clip.vision.projection_dim" -> Meta.Num(1),
      "clip.vision.image_min_pixels" -> Meta.Num(4),
      "clip.vision.image_max_pixels" -> Meta.Num(4),
    )
    val block = Seq("attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_gate", "ffn_down")
      .map(name => Tensor(s"v.blk.0.$name.weight", Seq(4, 4))) ++
      Seq("attn_q_norm", "attn_k_norm", "ln1", "ln2").map(name => Tensor(s"v.blk.0.$name.weight", Seq(4)))
    val tensors = Seq(
      Tensor("v.patch_embd.weight", Seq(4, 3, 1, 1), f32 = 1f +: Seq.fill(11)(0f)),
      Tensor("v.embedding_norm.weight", Seq(4), f32 = Seq.fill(4)(1f)),
      Tensor("mm.input_norm.weight", Seq(4), f32 = Seq.fill(4)(1f)), Tensor("mm.input_norm.bias", Seq(4)),
      Tensor("mm.0.weight", Seq(1, 16), f32 = 1f +: Seq.fill(15)(0f)), Tensor("mm.0.bias", Seq(1)),
      Tensor("mm.2.weight", Seq(1, 1), f32 = Seq(1f)), Tensor("mm.2.bias", Seq(1)),
    )
    val black = Image(2, 2, Array.fill[Byte](12)(0))
    val white = Image(2, 2, Array.fill[Byte](12)(-1))
    // One kernel: frames are read one by one, and a second frame given all the same is refused.
    MadeUpGguf.withFile(metadata, block ++ tensors) { file =>
      val vision = ImageInput.open(file, wholeLimit = 1, orderedLimit = 1, orderedFloor = 1).get
      Using.resource(CpuBackend()) { cpu =>
        val encoder = vision.encoder(cpu)
        assertNotEquals(encoder.encode(vision.prepared(black, "black")).toSeq,
          encoder.encode(vision.prepared(white, "white")).toSeq)
        assertEquals(vision.video, VideoReading.Stills)
        val refused = intercept[IllegalArgumentException](encoder.encode(vision.paired(black, Some(white), "different")))
        assert(refused.getMessage.contains("v.patch_embd.weight.1"), refused.getMessage)
      }
    }
    // Two kernels: frames are read in pairs, and the second frame of a pair counts.
    val second = Tensor("v.patch_embd.weight.1", Seq(4, 3, 1, 1), f32 = 1f +: Seq.fill(11)(0f))
    MadeUpGguf.withFile(metadata, block ++ tensors :+ second) { file =>
      val vision = ImageInput.open(file, wholeLimit = 1, orderedLimit = 1, orderedFloor = 1).get
      Using.resource(CpuBackend()) { cpu =>
        val encoder = vision.encoder(cpu)
        assert(vision.video.isInstanceOf[VideoReading.Pairs], vision.video)
        assertNotEquals(encoder.encode(vision.paired(black, Some(white), "different")).toSeq,
          encoder.encode(vision.paired(black, Some(black), "repeated")).toSeq)
      }
    }
