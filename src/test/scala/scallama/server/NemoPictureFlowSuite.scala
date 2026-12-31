package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import java.util.Base64
import scallama.{NemoPictureSuite, PromptEncoder, StrictToolFormat, UnknownParts}
import scallama.Fixtures.ok
import scallama.tokenizer.ChatTemplate

class NemoPictureFlowSuite extends munit.FunSuite:
  import NemoPictureSuite.{picture, tokenizer, withPrompts}

  private val template = ChatTemplate.NemoChonk()
  private def parser(encoder: PromptEncoder) =
    RequestParser("nemo", encoder.supportsTools, encoder.supportsImages, encoder.supportsAudio,
      toolFormat = StrictToolFormat.from(template), noVideo = encoder.noVideo,
      thinksUnasked = template.thinksUnasked, defaultEffort = template.defaultEffort)

  private def message(role: String, content: ujson.Value) = ujson.Obj("role" -> role, "content" -> content)
  private def text(words: String) = ujson.Obj("type" -> "text", "text" -> words)
  private def body(items: ujson.Value*) = ujson.Obj("messages" -> ujson.Arr.from(items)).render().getBytes(UTF_8)

  test("Chat, Messages and Responses keep pictures with the user and with each result in call order"):
    withPrompts { encoder =>
      val reader = parser(encoder)
      val caps = AgentHistory.Capabilities(encoder.supportsImages, commentary = false)
      // Distinct widths identify which file reached each position after the two results changed places.
      def data(width: Int) = Base64.getEncoder.encodeToString(picture(width, 1))
      def url(width: Int) = "data:image/png;base64," + data(width)
      def user(image: ujson.Obj) = message("user", ujson.Arr(text("See [IMG]"), image, text("?")))
      def result(id: String, image: ujson.Obj) =
        if id == "a" then ujson.Arr(text("A[IMG_BREAK]"), image) else ujson.Arr(image, text("B[IMG_END]"))

      def photo(width: Int) = ujson.Obj("type" -> "image_url", "image_url" -> ujson.Obj("url" -> url(width)))
      def call(id: String) = ujson.Obj("id" -> id, "function" -> ujson.Obj("name" -> id, "arguments" -> "{}"))
      def tool(id: String, width: Int) = ujson.Obj("role" -> "tool", "tool_call_id" -> id, "content" -> result(id, photo(width)))
      val assistant = ujson.Obj("role" -> "assistant", "tool_calls" -> ujson.Arr(call("a"), call("b")))
      val chat = body(user(photo(1)), assistant, tool("b", 3), tool("a", 2))

      def image(width: Int) = ujson.Obj("type" -> "image", "source" -> ujson.Obj("type" -> "base64", "media_type" -> "image/png", "data" -> data(width)))
      def use(id: String) = ujson.Obj("type" -> "tool_use", "id" -> id, "name" -> id, "input" -> ujson.Obj())
      def block(id: String, width: Int) = ujson.Obj("type" -> "tool_result", "tool_use_id" -> id, "content" -> result(id, image(width)))
      val messages = body(user(image(1)), message("assistant", ujson.Arr(use("a"), use("b"))), message("user", ujson.Arr(block("b", 3), block("a", 2))))

      def input(width: Int) = ujson.Obj("type" -> "input_image", "image_url" -> url(width))
      def function(id: String) = ujson.Obj("type" -> "function_call", "call_id" -> id, "name" -> id, "arguments" -> "{}")
      def output(id: String, width: Int) = ujson.Obj("type" -> "function_call_output", "call_id" -> id, "output" -> result(id, input(width)))
      val responses = ujson.Obj("input" -> ujson.Arr(user(input(1)), function("a"), function("b"), output("b", 3), output("a", 2)))

      val histories = Seq(reader.parse(chat, chat = true).ok, MessagesRequest.parse(messages, reader, caps).ok.parsed,
        ResponsesRequest.parse(responses.render().getBytes(UTF_8), reader, caps).ok.parsed)
      for parsed <- histories do
        val encoded = encoder.encode(parsed.request.prompt).ok
        val shown = encoded.inputs.map(_.fold(id => tokenizer.decode(Array(id)))((_, row) => s"[$row]")).mkString
        assert(shown.endsWith("[INST]See [IMG][0][IMG_END]?[/INST][TOOL_CALLS]a[ARGS]{}[TOOL_CALLS]b[ARGS]{}</s>" +
          "[TOOL_RESULTS]A[IMG_BREAK][0][1][IMG_END][/TOOL_RESULTS][TOOL_RESULTS][0][1][2][IMG_END]B[IMG_END][/TOOL_RESULTS]"), shown)
        val markers = encoded.inputs.flatMap(_.fold(id => Option.when(Set(10, 12, 13)(id))(id))((_, _) => None))
        assertEquals(markers.toSeq, Seq(13, 13, 13))
    }

  test("text-only Chat refuses a user or tool image before decoding the upload"):
    val reader = parser(PromptEncoder("nemo", tokenizer, Some(template), None, None, false, 0))
    val part = ujson.Obj("type" -> "image_url", "image_url" -> "data:image/png;base64,?")
    for role <- Seq("user", "tool") do
      val refused = reader.parse(body(message(role, ujson.Arr(text("See"), part))), chat = true)
      assertEquals(refused.left.toOption, Some(HttpError.invalid("messages[0].content[1]: nemo cannot be given images or video")))

  test("without the projector file a Chat image is refused with the option that names it"):
    val parts = UnknownParts("nemo", missing = true)
    val encoder = PromptEncoder("nemo", tokenizer, Some(template), None, None, false, 0, unknown = parts)
    val reader = RequestParser("nemo", encoder.supportsTools, encoder.supportsImages, encoder.supportsAudio, unknown = parts)
    val part = ujson.Obj("type" -> "image_url", "image_url" -> "data:image/png;base64,?")
    val refused = reader.parse(body(message("user", ujson.Arr(part))), chat = true)
    assertEquals(refused.left.toOption, Some(HttpError.invalid("messages[0].content[0]: nemo cannot be given images: " +
      "its image encoder is a separate file that was not loaded. Name it with --projector FILE.")))

  test("a Pixtral projector enables pictures but a video is still refused before decoding"):
    withPrompts { encoder =>
      val video = ujson.Obj("type" -> "input_video", "input_video" -> ujson.Obj("data" -> "?"))
      val refused = parser(encoder).parse(body(message("user", ujson.Arr(video))), chat = true)
      val error = refused.left.toOption.getOrElse(fail("accepted a video"))
      assertEquals(error.status, 400)
      assert(error.message.startsWith("messages[0].content[0]: ") && error.message.contains("still images only"), error.message)
    }

  test("Chat rejects pictures in reasoning_content instead of dropping the attachment"):
    withPrompts { encoder =>
      val data = Base64.getEncoder.encodeToString(picture(1, 1))
      val image = ujson.Obj("type" -> "image_url", "image_url" -> ("data:image/png;base64," + data))
      val thought = ujson.Obj("role" -> "assistant", "content" -> "a", "reasoning_content" -> ujson.Arr(image))
      val refused = parser(encoder).parse(body(message("user", "b"), thought), chat = true)
      assert(refused.left.exists(_.message.contains("messages[1].reasoning_content[0]")))
    }
