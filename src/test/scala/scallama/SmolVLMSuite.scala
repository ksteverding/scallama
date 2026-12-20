package scallama

import scallama.Fixtures.ok
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{Input, Reading}
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, Media, Message, Role, Tokenizer}
import scallama.tokenizer.templates.SmolVLM
import scallama.vision.{Idefics3Vision, Image, Size}
import java.nio.file.{Files, Path}
import scala.concurrent.duration.Duration
import scala.util.Using

object SmolVLMSuite:
  private val models = Path.of(sys.env.getOrElse("XDG_CACHE_HOME", s"${sys.props("user.home")}/.cache"), "scallama", "models")
  def textWeights(size: String): Path = models.resolve(s"SmolVLM-${size}-Instruct-Q8_0.gguf")
  def projectorWeights(size: String): Path = models.resolve(s"mmproj-SmolVLM-${size}-Instruct-f16.gguf")

class SmolVLMSuite extends munit.FunSuite:
  import SmolVLMSuite.{projectorWeights, textWeights}
  override val munitTimeout = Duration(5, "min")

  private val model = textWeights("256M")
  private val projector = projectorWeights("256M")
  private val question = "What colour is the disc? Answer with one word."

  private def imagePrompt(bytes: Array[Byte], text: String): Prompt.Chat =
    Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + text, media = Seq(Media.Image(bytes)))))

  private def prompt(colour: Int): Prompt.Chat = imagePrompt(VisionSuite.disc(400, colour, 0xffffff), question)

  test("the native chat template preserves turn contents and distinguishes image-first turns") {
    val mark = Message.MediaMark
    val turns = Seq(Message(Role.System, "Be concise."), Message(Role.User, mark + question),
      Message(Role.Assistant, " Red"), Message(Role.User, s"Compare $mark and $mark."))
    assertEquals(SmolVLM.render(turns, false),
      s"<|im_start|>System: Be concise.<end_of_utterance>\nUser:$mark$question<end_of_utterance>\n" +
        s"Assistant:  Red<end_of_utterance>\nUser: Compare $mark and $mark.<end_of_utterance>\nAssistant:")
  }

  test("a video is refused for stills-only SmolVLM before an image is decoded or the text is tokenized") {
    // A made-up SmolVLM: its tiles, its image marker and byte tokens, and nothing to run.
    val words = Seq("<fake_token_around_image>") ++ (0 until 256).map(i => f"<0x$i%02X>")
    val metadata = Seq(
      "clip.vision.projector_type" -> MadeUpGguf.Meta.Str(Idefics3Vision.Kind),
      "clip.vision.image_size" -> MadeUpGguf.Meta.Num(4),
      "clip.vision.patch_size" -> MadeUpGguf.Meta.Num(2),
      "clip.vision.projector.scale_factor" -> MadeUpGguf.Meta.Num(2),
      "clip.vision.embedding_length" -> MadeUpGguf.Meta.Num(8),
      "clip.vision.attention.head_count" -> MadeUpGguf.Meta.Num(2),
      "clip.vision.block_count" -> MadeUpGguf.Meta.Num(0),
      "clip.vision.attention.layer_norm_epsilon" -> MadeUpGguf.Meta.Real(1e-6f),
      "tokenizer.ggml.model" -> MadeUpGguf.Meta.Str("gpt2"),
      "tokenizer.ggml.eos_token_id" -> MadeUpGguf.Meta.Num(0),
      "tokenizer.ggml.tokens" -> MadeUpGguf.Meta.Strings(words),
      "tokenizer.ggml.token_type" -> MadeUpGguf.Meta.Ints(3 +: Seq.fill(256)(6)),
    )
    MadeUpGguf.withFile(metadata, Nil) { file =>
      def encode(context: Int, media: Media*) =
        val encoder = PromptEncoder("smolvlm", Tokenizer.fromGguf(file), Some(SmolVLM), Some(Idefics3Vision(file)), None, false, 512, context)
        assert(encoder.supportsImages)
        encoder.encode(Prompt.Chat(Seq(Message(Role.User, Message.MediaMark * media.size + question, media = media))))
      val stills = Some(Rejection.Unsupported("smolvlm accepts still images only; video is unsupported"))
      // The header of this image can be planned, but its pixels cannot be decoded: a decode
      // before the refusal would be refused as invalid input instead.
      assertEquals(encode(8192, Media.Image(hugePngHeader(8, 8)), Media.Video(Array.emptyByteArray)).left.toOption, stills)
      // A context that the tokenized text overflows: a count before the refusal would say so.
      assertEquals(encode(1, Media.Video(Array.emptyByteArray)).left.toOption, stills)
    }
  }

  test("native token IDs around two distinct 64-row image chunks") {
    assume(Files.isRegularFile(model) && Files.isRegularFile(projector), "needs cached SmolVLM and its projector")
    Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (lm, mm) =>
      val tokenizer = Tokenizer.fromGguf(lm)
      val format = ChatTemplate.select("llama", tokenizer.specialToken(_).isDefined, lm.get[String]("tokenizer.chat_template"))
      assertEquals(format, Some(SmolVLM))
      val prompts = PromptEncoder(model.toString, tokenizer, format, Some(Idefics3Vision(mm)), None, false, 512)
      val result = prompts.encode(prompt(0xe00000)).ok
      val sources = result.sources.map(_._1)
      assertEquals(sources.distinct.size, 2)
      assert(sources.forall(_.reading == Reading.InOrder))
      val chunks = sources.map(s => (0 until 64).map(i => Input.row(s, i)))
      // ggml-org's libmtmd at 8ca5a80, with the GGUF template rendered on typed content.
      val before = Seq(1, 11126, 42, 49189, 49153)
      val middle = Seq(1116, 49189, 49152)
      val after  = Seq(49189, 1780, 7302, 314, 260, 937, 47, 19842, 351, 582, 2229, 30, 49279, 198, 9519, 9531, 42)
      val expected = before.map(Input.token) ++ chunks.head ++ middle.map(Input.token) ++ chunks.last ++ after.map(Input.token)
      assertEquals(result.inputs.toSeq, expected)
      assertEquals(result.inputs.length, 153)
      // llama-mtmd-cli passes a text marker in its user turn, so the template emits a space.
      assertEquals(tokenizer.encode("<|im_start|>User: ").toSeq, Seq(1, 11126, 42, 216))
    }
  }

  test("the two letterboxed tiles and the overview match independent projector embeddings") {
    assume(Files.isRegularFile(projector), "needs cached SmolVLM projector")
    val pixels = Image(900, 400, Array.tabulate(900 * 400 * 3) { i =>
      val x = i / 3 % 900
      val y = i / 3 / 900
      (if y >= 80 && y < 120 then 255 else if x < 450 && i % 3 == 0 then 255 else if x >= 450 && i % 3 == 2 then 200 else 0).toByte
    })
    Using.resources(GgufFile.open(projector), CpuBackend()) { (file, cpu) =>
      val vision = Idefics3Vision(file)
      val views = vision.views(pixels, "wide")
      assertEquals(views.map(_._1), Seq("<fake_token_around_image><row_1_col_1>", "<fake_token_around_image><row_1_col_2>", "\n\n<fake_token_around_image><global-img>"))
      // Samples across the 64 x 576 float32 outputs from libmtmd, one matrix per chunk.
      val indices = Seq(0 -> 3, 1 -> 246, 7 -> 37, 21 -> 55, 27 -> 575, 48 -> 295, 63 -> 4, 63 -> 505)
      val native = Seq(
        Seq(-1.39284, -1.98703, -2.01697, 6.17917, -3.41497, 5.27775, -2.40415, -5.42589),
        Seq(-1.96057, -1.05190, -1.84105, 5.18129, -3.26469, 1.90353, -1.73420, -5.68247),
        Seq(-1.42448, -1.81476, -1.13454, 4.07081, -4.34148, 4.42753, -0.78720, -4.30491))
      val encoder = vision.encoder(cpu)
      for ((_, view), expected) <- views.zip(native) do
        val values = encoder.encode(view)
        assertEquals(values.length, 64 * 576)
        for ((row, channel), value) <- indices.zip(expected) do
          assertEqualsDouble(values(row * 576 + channel).toDouble, value, 0.05)
    }
  }

  /** A PNG header whose dimensions are larger than its one pixel of data. */
  private def hugePngHeader(width: Int, height: Int): Array[Byte] =
    val picture = new java.awt.image.BufferedImage(1, 1, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val out     = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    val file = out.toByteArray.clone()
    def put(at: Int, value: Int) =
      file(at) = (value >> 24).toByte
      file(at + 1) = (value >> 16).toByte
      file(at + 2) = (value >> 8).toByte
      file(at + 3) = value.toByte
    put(16, width)
    put(20, height)
    val crc = new java.util.zip.CRC32
    crc.update(file, 12, 17)
    put(29, crc.getValue.toInt)
    file

  test("tile and overview identities follow the sampled photo") {
    assume(Files.isRegularFile(model) && Files.isRegularFile(projector), "needs cached SmolVLM and its projector")
    Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (lm, mm) =>
      val encoder = PromptEncoder("SmolVLM", Tokenizer.fromGguf(lm), Some(SmolVLM), Some(Idefics3Vision(mm)), None, false, 512)
      val photo = VisionSuite.disc(400, 0xff4400, 0xffffff)
      def prepare(n: Int, pixels: Long) = Preparation.during(ServingLimits.resolve(3L << 30, Map.empty).copy(pixels = pixels), 0) {
        val turn = Message(Role.User, Message.MediaMark * n + question, media = Seq.fill(n)(Media.Image(photo)))
        encoder.encode(Prompt.Chat(Seq(turn))).ok.sources.map(_._1)
      }
      val full = prepare(1, 160000)
      val small = prepare(1, 40000)
      assert(full.intersect(small).isEmpty)
      assertEquals(prepare(2, 200000), full ++ small)
    }
  }

  test("the context check counts sampled tiles, not the source header's tiles") {
    assume(Files.isRegularFile(model) && Files.isRegularFile(projector), "needs cached SmolVLM and its projector")
    Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (lm, mm) =>
      val tokenizer = Tokenizer.fromGguf(lm)
      val vision    = Idefics3Vision(mm)
      val file      = hugePngHeader(8001, 8000)
      // 64 sampled tiles and the overview fit; the source header's 256 tiles do not.
      val encoder = PromptEncoder(model.toString, tokenizer, Some(SmolVLM), Some(vision), None, false, 0, 4700)
      val turn    = Message(Role.User, Message.MediaMark + question, media = Seq(Media.Image(file)))
      val result  = encoder.encode(Prompt.Chat(Seq(turn)))
      assert(result.left.exists { case Rejection.InvalidInput(_) => true; case _ => false }, result)
    }
  }

  test("seven tiles match libmtmd and image prompts are checked from headers before allocating tiles") {
    assume(Files.isRegularFile(model) && Files.isRegularFile(projector), "needs cached SmolVLM and its projector")
    val picture = new java.awt.image.BufferedImage(3328, 256, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val out = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    val png = out.toByteArray
    // Enough to read the dimensions, but no compressed pixels to decode.
    val header = png.take(33)
    assert(Image.decode(header).isLeft)
    Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (lm, mm) =>
      val tokenizer = Tokenizer.fromGguf(lm)
      val vision = Idefics3Vision(mm)
      def encode(room: Int, files: Array[Byte]*) =
        val encoder = PromptEncoder(model.toString, tokenizer, Some(SmolVLM), Some(vision), None, false, 0, room)
        val turn = Message(Role.User, Message.MediaMark * files.size + question, media = files.map(Media.Image(_)))
        encoder.encode(Prompt.Chat(Seq(turn)))

      assertEquals(encode(556, header).left.toOption, Some(Rejection.ImageContextOverflow(557, 556)))
      assertEquals(encode(900, header, header).left.toOption, Some(Rejection.ImageContextOverflow(1024, 900)))
      val accepted = encode(557, png).ok
      val prefixes = Seq(
        Seq(1, 11126, 42, 49189, 49153), Seq(49189, 49154), Seq(49189, 49155), Seq(49189, 49156),
        Seq(49189, 49157), Seq(49189, 49158), Seq(49189, 44, 720, 79, 33, 79, 2283, 79, 39, 46),
        Seq(1116, 49189, 49152))
      val suffix = Seq(49189, 1780, 7302, 314, 260, 937, 47, 19842, 351, 582, 2229, 30, 49279, 198, 9519, 9531, 42)
      assertEquals(accepted.sources.size, prefixes.size)
      val expected = prefixes.zip(accepted.sources).flatMap { (ids, source) =>
        ids.map(Input.token) ++ (0 until 64).map(row => Input.row(source._1, row))
      } ++ suffix.map(Input.token)
      assertEquals(accepted.inputs.toSeq, expected)
      assertEquals(accepted.inputs.length, 557)
    }
  }

  test("a complete 12288 x 1024 panorama fills the context exactly, and one position less refuses it from the header") {
    assume(Files.isRegularFile(model) && Files.isRegularFile(projector), "needs cached SmolVLM and its projector")
    val (width, height) = (12288, 1024)
    val picture = new java.awt.image.BufferedImage(width, height, java.awt.image.BufferedImage.TYPE_INT_RGB)
    val paint = picture.createGraphics()
    // A colour of its own for each 512-pixel column, so that every tile is decoded pixels.
    for column <- 0 until width / 512 do
      paint.setColor(java.awt.Color(column * 10, 255 - column * 10, (column * 37) % 256))
      paint.fillRect(column * 512, 0, 512, height)
    paint.dispose()
    val out = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    val png = out.toByteArray
    val header = png.take(33)
    Using.resources(GgufFile.open(model), GgufFile.open(projector)) { (lm, mm) =>
      val tokenizer = Tokenizer.fromGguf(lm)
      val vision = Idefics3Vision(mm)
      // 24 by 2 tiles: past the seventh column the coordinates are ordinary text, not named markers.
      assertEquals(vision.grid(Size(width, height)), Size(24, 2))
      def encode(room: Int, file: Array[Byte]) =
        val encoder = PromptEncoder(model.toString, tokenizer, Some(SmolVLM), Some(vision), None, false, 0, room)
        encoder.encode(Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Image(file))))))
      val whole = encode(8192, png).ok
      val needed = whole.inputs.length
      assertEquals(whole.sources.size, 24 * 2 + 1)
      assertEquals(whole.inputs.count(!_.isToken), (24 * 2 + 1) * 64)
      // At exactly the positions it takes, the complete panorama is encoded to the same inputs.
      val exact = encode(needed, png).ok
      assertEquals(exact.inputs.length, needed)
      assertEquals(exact.inputs.toSeq.filter(_.isToken), whole.inputs.toSeq.filter(_.isToken))
      // One position less is refused, and the header alone is refused the same: the count
      // from the header is the count of the decoded tiles and their markers.
      assertEquals(encode(needed - 1, png).left.toOption, Some(Rejection.ImageContextOverflow(needed, needed - 1)))
      assertEquals(encode(needed - 1, header).left.toOption, Some(Rejection.ImageContextOverflow(needed, needed - 1)))
      // At the boundary the header passes the check and only then fails to decode.
      assert(encode(needed, header).left.exists { case Rejection.InvalidInput(_) => true; case _ => false })
    }
  }

  for (size, red, blue) <- Seq(("256M", "Red", "Blue"), ("500M", "Red.", "Blue.")) do
    val lm = textWeights(size)
    val mm = projectorWeights(size)

    def withModel(device: => Device)(check: Engine => Unit): Unit =
      assume(Files.isRegularFile(lm) && Files.isRegularFile(mm), s"needs cached SmolVLM-$size and its F16 projector")
      val options = EngineOptions(device = device, projector = Some(mm.toString), contextSize = 512)
      Using.resource(Engine.load(lm.toString, options))(check)

    test(s"the cached $size model distinguishes a red disc from a blue disc on CPU") {
      withModel(Device.Cpu) { engine =>
        assert(engine.supportsImages)
        val bytes = Array.emptyByteArray
        val video = Message(Role.User, Message.MediaMark, media = Seq(Media.Video(bytes)))
        val error = Rejection.Unsupported(s"$lm accepts still images only; video is unsupported")
        assertEquals(engine.complete(CompletionRequest(Prompt.Chat(Seq(video))))().left.toOption, Some(error))
        assertEquals(engine.watch(bytes, "What happens?")().left.toOption, Some(error))
        for (colour, expected) <- Seq(0xe00000 -> red, 0x0000e0 -> blue) do
          val result = engine.complete(CompletionRequest(prompt(colour), SamplingParams.Greedy, maxTokens = 8))().ok
          assertEquals(result.text.trim, expected)
          assertEquals(result.promptTokens, 153)
      }
    }

    test(s"SmolVLM-$size reads both fields when the cities on a rail ticket are swapped") {
      withModel(if Fixtures.hasCuda then Device.Cuda else Device.Cpu) { engine =>
        for (ticket, from, to) <- Seq(("a", "PARIS", "ROME"), ("b", "ROME", "PARIS")) do
          val image = Using.resource(getClass.getResourceAsStream(s"/smolvlm/ticket-$ticket.png"))(_.readAllBytes())
          for (field, city) <- Seq("TO" -> to, "FROM" -> from) do
            val text = s"What city is printed in the $field field? Answer with just the city name."
            val result = engine.complete(CompletionRequest(imagePrompt(image, text), SamplingParams.Greedy, maxTokens = 16))().ok
            assertEquals(result.text.trim.toUpperCase(java.util.Locale.ROOT), city, s"ticket $ticket, $field")
            assertEquals(result.promptTokens, 224) // Two 64-row tiles, a 64-row overview and 32 text tokens.
      }
    }
