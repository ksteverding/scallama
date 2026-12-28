package scallama

import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import scallama.Fixtures.ok
import scallama.model.{Input, Reading}
import scallama.tokenizer.{ChatTemplate, Media, Message, Role, Tokenizer, ToolCall}
import scallama.vision.{Image, PixtralFixture, PixtralVision}

private[scallama] object NemoPictureSuite:
  // Keep the IDs of the picture controls. The tiny decoder checks use 29 and 31 around a picture.
  private val controls = Seq("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<unused11>", "[IMG_BREAK]", "[IMG_END]",
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[ARGS]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    "<start_of_image>", "<end_of_image>")
  private val marks = controls ++ (controls.size until 29).map(i => s"<unused$i>")
  private val letters = """abzĠ"f{ri_g}nse:oth"""
  private val words = (letters + ('!' to '~').mkString + "\u010a").distinct.map(_.toString)

  def metadata(count: Int, without: Option[String] = None): Seq[(String, MadeUpGguf.Meta)] =
    import MadeUpGguf.Meta.*
    Seq(
      "tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.pre" -> Str("tekken-num3"),
      "tokenizer.ggml.tokens" -> Strings((marks ++ words).take(count)),
      "tokenizer.ggml.token_type" -> Ints((marks.map(m => if without.contains(m) then 1 else 3) ++ words.map(_ => 1)).take(count)),
      "tokenizer.ggml.merges" -> Strings(Nil),
      "tokenizer.ggml.bos_token_id" -> Num(1), "tokenizer.ggml.eos_token_id" -> Num(2),
      "tokenizer.ggml.add_bos_token" -> Bool(true),
    )

  private def vocabulary(without: Option[String]): Tokenizer =
    MadeUpGguf.withFile(metadata(Int.MaxValue, without), Nil)(Tokenizer.fromGguf)

  lazy val tokenizer: Tokenizer = vocabulary(None)

  private def prompts(input: PixtralVision, room: Int = Int.MaxValue): PromptEncoder =
    PromptEncoder("nemo", tokenizer, Some(ChatTemplate.NemoChonk()), Some(input), None, false, 0, contextSize = room)

  def withVision[A](f: (PromptEncoder, PixtralVision) => A): A =
    MadeUpGguf.withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
      val input = PixtralVision(file)
      f(prompts(input), input)
    }

  def withPrompts[A](f: PromptEncoder => A): A = withVision((encoder, _) => f(encoder))

  def picture(columns: Int, rows: Int): Array[Byte] =
    png(Image(4 * columns, 4 * rows, Array.tabulate(48 * columns * rows)(_.toByte)))

  def png(image: Image): Array[Byte] =
    val bitmap = BufferedImage(image.width, image.height, BufferedImage.TYPE_INT_RGB)
    for y <- 0 until image.height; x <- 0 until image.width do
      val start = (y * image.width + x) * 3
      def channel(i: Int) = image.rgb(start + i) & 255
      bitmap.setRGB(x, y, channel(0) << 16 | channel(1) << 8 | channel(2))
    val out = ByteArrayOutputStream()
    require(javax.imageio.ImageIO.write(bitmap, "png", out))
    out.toByteArray

class NemoPictureSuite extends munit.FunSuite:
  import NemoPictureSuite.*

  private val mark = Message.MediaMark
  private val settings = """<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"""
  private def tokens(text: String) = Input.tokens(tokenizer.encode(text)).toVector
  private def show(prompt: Encoded) =
    prompt.inputs.map(_.fold(id => tokenizer.decode(Seq(id)))((_, row) => s"[$row]")).mkString

  test("the first cell follows the text directly, breaks are source rows and only the end is a token"):
    withPrompts { encoder =>
      assert(encoder.supportsImages)
      assertEquals(encoder.mediaTokens, Set(10, 12, 13))
      val shown = Message(Role.User, "before" + mark, media = Seq(Media.Image(picture(3, 2))))
      val prompt = encoder.encode(Prompt.Chat(Seq(shown))).ok
      assertEquals(prompt.sources.size, 1)
      val (id, source) = prompt.sources.head
      assertEquals(id.reading, Reading.InOrder)
      source match
        case Prepared.Picture(image, columns) =>
          assertEquals((image.columns, image.rows, image.tokens), (3, 2, 7))
          assertEquals(columns, 0)
        case _ => fail("expected an image")
      val expected = tokens(settings + "[INST]before") ++ Vector.tabulate(7)(Input.row(id, _)) ++ Seq(Input.token(13), Input.token(4))
      assertEquals(prompt.inputs.toVector, expected)
    }

  test("the headers alone give the context cost including every row break and image end"):
    withVision { (_, input) =>
      val first = picture(3, 2)
      val last = picture(1, 3)
      def request(bytes: Array[Byte]) =
        Prompt.Chat(Seq(Message(Role.User, mark + mark, media = Seq(Media.Image(first), Media.Image(bytes)))))
      val needed = tokens(settings + "[INST][/INST]").size + 8 + 6
      assertEquals(prompts(input, needed).encode(request(last)).ok.inputs.length, needed)
      // The PNG up through IHDR has its dimensions but no pixels to read.
      val tooLong = prompts(input, needed - 1).encode(request(last.take(33)))
      assertEquals(tooLong, Left(Rejection.ContextOverflow(needed, needed - 1)))
    }

  test("a picture beyond the grid is made smaller, and one beyond the decoder's limit is refused from its header"):
    withPrompts { encoder =>
      def ask(bytes: Array[Byte]) = encoder.encode(Prompt.Chat(Seq(Message(Role.User, mark, media = Seq(Media.Image(bytes))))))
      // 48 x 24 pixels go to 12 x 6 and up to 12 x 8: three columns by two rows and a break.
      assertEquals(ask(picture(12, 6)).ok.inputs.count(!_.isToken), 7)
      val header = picture(1, 1)
      java.nio.ByteBuffer.wrap(header).putInt(16, 60000).putInt(20, 60000): Unit
      assert(ask(header).left.exists(r => r.message.contains("source pixels")))
    }

  test("pictures interrupt the blank lines between consecutive user messages"):
    withPrompts { encoder =>
      def user(text: String, widths: Int*) = Message(Role.User, text, media = widths.map(w => Media.Image(picture(w, 1))))
      val messages = Seq(user("a"), user(""), user("b"), user(mark + "c", 1), user("d" + mark + mark, 2, 3), user("e"))
      val prompt = encoder.encode(Prompt.Chat(messages)).ok
      assertEquals(show(prompt), settings + "[INST]a\n\nb[0][IMG_END]c\n\nd[0][1][IMG_END][0][1][2][IMG_END]e[/INST]")
    }

  test("each tool result keeps its pictures in call order, followed by unmatched results in arrival order"):
    withPrompts { encoder =>
      def call(id: String) = Message(Role.Assistant, "", Seq(ToolCall(id, ujson.Obj(), Some(id))))
      def result(id: String, width: Int) = Message(Role.Tool, id + mark + "!", media = Seq(Media.Image(picture(width, 1))), toolCallId = Some(id))
      val messages = Seq(call("a"), call("b"), result("x", 2), result("b", 3), result("a", 1), result("y", 1))
      val prompt = encoder.encode(Prompt.Chat(messages)).ok
      assertEquals(show(prompt), "<s>[TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}</s>" +
        "[TOOL_RESULTS]a[0][IMG_END]![/TOOL_RESULTS][TOOL_RESULTS]b[0][1][2][IMG_END]![/TOOL_RESULTS]" +
        "[TOOL_RESULTS]x[0][1][IMG_END]![/TOOL_RESULTS][TOOL_RESULTS]y[0][IMG_END]![/TOOL_RESULTS]")
    }

  test("the image controls must be special and the projector must match the format"):
    withVision { (_, input) =>
      def supported(template: ChatTemplate, tokens: Tokenizer) =
        PromptEncoder("nemo", tokens, Some(template), Some(input), None, false, 0).supportsImages
      for control <- Seq("[IMG]", "[IMG_BREAK]", "[IMG_END]") do
        assert(!supported(ChatTemplate.NemoChonk(), vocabulary(Some(control))), control)
      assert(!supported(ChatTemplate.Gemma3, tokenizer))
    }

  test("only users and tools can supply pictures, with one place per picture in that message"):
    withPrompts { encoder =>
      val invalid = Media.Image(Array.emptyByteArray)
      for role <- Seq(Role.System, Role.Developer, Role.Assistant) do
        val error = encoder.encode(Prompt.Chat(Seq(Message(role, mark, media = Seq(invalid)))))
        assert(error.left.exists(_.message.contains("user and of tools only")), role)
      val mismatched = Seq(Message(Role.User, mark + mark, media = Seq(invalid)), Message(Role.User, "", media = Seq(invalid)))
      assert(encoder.encode(Prompt.Chat(mismatched)).left.exists(_.message.contains("one place")))
      val video = Message(Role.User, mark, media = Seq(Media.Video(Array.emptyByteArray)))
      assert(encoder.encode(Prompt.Chat(Seq(video))).left.exists(_.message.contains("still images only")))
    }

  test("tool choice, effort, media type and message role are checked in that order before decoding an image"):
    import scallama.tokenizer.{ReasoningEffort, ToolChoice}
    withPrompts { encoder =>
      def messages(media: Media) = Seq(Message(Role.Assistant, mark, media = Seq(media)))
      val video = messages(Media.Video(Array.emptyByteArray))
      val effort = Some(ReasoningEffort.XHigh)
      assertEquals(encoder.encode(Prompt.Chat(video, choice = ToolChoice.Required, reasoningEffort = effort)),
        Left(Rejection.InvalidInput("a required or named tool call needs an offered tool")))
      assertEquals(encoder.encode(Prompt.Chat(video, reasoningEffort = effort)),
        Left(Rejection.Unsupported("NemoChonk's reasoning effort must be low, high or max (got 'xhigh')")))
      assertEquals(encoder.encode(Prompt.Chat(video)), Left(Rejection.Unsupported("nemo accepts still images only; video is unsupported")))
      val roleError = Rejection.InvalidInput("NemoChonk takes images in messages of the user and of tools only")
      assertEquals(encoder.encode(Prompt.Chat(messages(Media.Image(Array.emptyByteArray)))), Left(roleError))
      val limits = ServingLimits.resolve(64L << 20, Map.empty)
      Preparation.during(limits, upload = 0) {
        val request = Preparation.current.get
        assertEquals(encoder.encode(Prompt.Chat(messages(Media.Image(picture(1, 1))))), Left(roleError))
        assertEquals(request.available, limits.requestPreparation)
        assertEquals(request.pixelRoom, limits.pixels)
        assert(request.work(Preparation.Work.Image, limits.imageSourcePixels).isRight)
      }
    }
