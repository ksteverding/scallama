package scallama.tokenizer

import scallama.{MadeUpGguf, Prompt, PromptEncoder, Rejection}

class NormalizedToolNameSuite extends munit.FunSuite:
  import MadeUpGguf.Meta.*

  private val composed = "é"
  private val decomposed = "e\u0301"
  private def tool(name: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))
  private val named: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Hi")),
    tools = Seq(tool(decomposed), tool(composed)), choice = ToolChoice.Function(decomposed))

  private def encoder(nfc: Option[Boolean] = None): PromptEncoder =
    val markers = Seq("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<tool_call>", "</tool_call>", "<think>", "</think>")
    // GPT-2 spellings of the bytes for space, newline, é and the combining acute accent.
    val letters = (('!' to '~') ++ Seq('Ġ', 'Ċ', 'Ã', '©', 'Ì', 'ģ')).map(_.toString)
    val fields = Seq(
      "general.architecture" -> Str("qwen4exp"),
      "tokenizer.chat_template" -> Str(PublishedTemplates.flashNext),
      "tokenizer.ggml.model" -> Str("gpt2"),
      "tokenizer.ggml.pre" -> Str("qwen35"),
      "tokenizer.ggml.tokens" -> Strings(markers ++ letters),
      "tokenizer.ggml.token_type" -> Ints(Seq.fill(markers.size)(4) ++ Seq.fill(letters.size)(1)),
      "tokenizer.ggml.eos_token_id" -> Num(2),
    ) ++ nfc.map(value => "tokenizer.ggml.normalizer.nfc" -> Bool(value))
    MadeUpGguf.withFile(fields, Nil) { file =>
      val tok = Tokenizer.fromGguf(file)
      val format = ChatTemplate.select(file[String]("general.architecture"), tok.specialToken(_).isDefined, file.get[String]("tokenizer.chat_template"))
      PromptEncoder("Flash Next", tok, format, None, None, false, 0)
    }

  // Only the closing tags come from the answer. The reader gets the name from the encoded opening.
  private def readName(enc: PromptEncoder, chat: Prompt.Chat, expected: String): Unit =
    val reader = enc.reader(chat).automatic
    val pieces = reader.feed("</function>\n</tool_call>") ++ reader.finish()
    assertEquals(pieces.collect { case ResponseEvent.CallStart(name) => name }, Seq(expected))
    assertEquals(pieces.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true))

  private def refused(enc: PromptEncoder, chat: Prompt.Chat): Unit =
    enc.encode(chat) match
      case Left(Rejection.InvalidInput(reason)) => assert(reason.contains("NFC"), reason)
      case _ => fail(s"expected an NFC refusal for ${chat.choice}")

  test("Flash Next refuses a forced opening that the reader would take for another offered function"):
    val enc = encoder()
    if enc.encode(named).isRight then readName(enc, named, decomposed)
    for think <- Seq(false, true) do refused(enc, named.copy(thinking = think))

  test("Flash Next refuses ambiguous names when the model chooses the function"):
    val enc = encoder(Some(true))
    for choice <- Seq(ToolChoice.Auto, ToolChoice.Required) do refused(enc, named.copy(choice = choice))

  test("the tag itself must survive NFC, including the equals sign before a name"):
    val slash = "\u0338lookup"
    assert(java.text.Normalizer.isNormalized(slash, java.text.Normalizer.Form.NFC))
    val enc = encoder()
    refused(enc, named.copy(tools = Seq(tool(slash)), choice = ToolChoice.Function(slash)))
    refused(enc, named.copy(tools = Seq(tool(composed))))
    refused(enc, named.copy(tools = Seq(ujson.Obj("name" -> decomposed)), choice = ToolChoice.Required))

  test("top-level XML argument names stay exact, including names in history"):
    val enc = encoder()
    val schema = ujson.Obj("properties" -> ujson.Obj(decomposed -> ujson.Obj("type" -> "string")))
    val fn = ujson.Obj("name" -> "lookup", "parameters" -> schema)
    refused(enc, named.copy(tools = Seq(fn), choice = ToolChoice.Auto))
    val reference = ujson.Obj("$ref" -> "#/defs/lookup", "defs" -> ujson.Obj("lookup" -> schema))
    refused(enc, named.copy(tools = Seq(ujson.Obj("name" -> "lookup", "parameters" -> reference)), choice = ToolChoice.Auto))
    def history(call: ToolCall): Prompt.Chat =
      val answer = Message(Role.Assistant, "", toolCalls = Seq(call))
      Prompt.Chat(named.messages ++ Seq(answer, Message(Role.Tool, "done")))
    refused(enc, history(ToolCall(decomposed, ujson.Obj())))
    refused(enc, history(ToolCall("lookup", ujson.Obj(decomposed -> "ok"))))
    assert(enc.encode(history(ToolCall(composed, ujson.Obj("text" -> decomposed)))).isRight)

  test("NFC accepts prose in the description and disabled functions"):
    val fn = ujson.Obj("name" -> "lookup", "description" -> decomposed)
    val enc = encoder()
    assert(enc.encode(named.copy(tools = Seq(fn), choice = ToolChoice.Auto)).isRight)
    assert(enc.encode(named.copy(choice = ToolChoice.Never)).isRight)

  test("a composed name survives the Flash Next opening"):
    val enc = encoder()
    val chat = named.copy(tools = Seq(tool(composed)), choice = ToolChoice.Function(composed))
    for think <- Seq(false, true) do assert(enc.encode(chat.copy(thinking = think)).isRight)
    readName(enc, chat, composed)

  test("with NFC disabled the two names remain distinct"):
    val enc = encoder(Some(false))
    assert(enc.encode(named).isRight)
    readName(enc, named, decomposed)
