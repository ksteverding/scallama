package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scallama.*
import scallama.MadeUpGguf.Meta
import scallama.sampling.{GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{PromptText, SampledText, Tokenizer}
import scallama.tokenizer.templates.Inkling2
import scallama.vision.{ImageInput, Inkling2VisionFixture}
import Inkling2.{EndMessage, EndTurn, InvokeJson, Model, Text, Thinking}

/** Turns of Inkling 2 from the request through the sampler to what a client gets, with a vocabulary of single characters. */
class Inkling2FlowSuite extends munit.FunSuite:
  import Fixtures.ok

  private val template = Inkling2()
  private val tokenizer: Tokenizer =
    val specials = (Inkling2.frameTokens ++ Seq(Inkling2.User, Inkling2.System, Inkling2.Tool, Inkling2.Xml, Inkling2.Picture)).distinct
    val words = (33 to 126).map(_.toChar.toString) ++ Seq("Ġ", "Ċ") ++ specials
    MadeUpGguf.withFile(Seq(
      "tokenizer.ggml.model" -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Meta.Strings(words),
      "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(words.size - specials.size)(1) ++ specials.map(_ => 3)),
      "tokenizer.ggml.pre" -> Meta.Str("inkling2"),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(words.indexOf(EndTurn)),
    ), Nil)(Tokenizer.fromGguf)
  private val encoder = PromptEncoder("inkling", tokenizer, Some(template), None, None, false, 0)
  private val vocab = GrammarVocabulary(tokenizer, encoder.stopTokens)
  private val format = StrictToolFormat.from(template)
  private val constraints = RequestConstraints(encoder, Some(template), format, vocab)
  private val parser = RequestParser("inkling", true, false, false, toolFormat = format, reasonsBeforeCall = encoder.reasonsBeforeCall,
    thinksUnasked = template.thinksUnasked, defaultEffort = template.defaultEffort)

  private def function(name: String, field: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name,
    "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj(field -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr(field))))
  private val tools = ujson.Arr(function("weather", "city"), function("clock", "zone"))
  private val named = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))

  private def parsed(fields: (String, ujson.Value)*) =
    val body = ujson.Obj.from(Seq[(String, ujson.Value)]("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "Look"))) ++ fields)
    parser.parse(body.render().getBytes(UTF_8), chat = true)
  private def ask(fields: (String, ujson.Value)*): CompletionRequest = parsed(("tools" -> tools) +: fields*).ok.request

  /** The prompt of `request` as the model reads it. */
  private def prompt(request: CompletionRequest): String =
    val encoded = encoder.encode(request.prompt, autoTools = request.automaticNativeTools, json = request.jsonAnswer).ok
    tokenizer.decode(encoded.inputs.map(_.fold(identity)((_, _) => fail("a row of media in a prompt of text"))))

  private def call(name: String, field: String, value: String) = s"""$Model$name$InvokeJson{"name":"$name","args":{"$field":"$value"}}$EndMessage"""

  /** What the engine returns when the model wants to write `text` and to end its turn, and may. A sampler that is
    * closed ends the turn, as in the engine: it is not asked for what would follow.
    */
  private def written(request: CompletionRequest, text: String): CompletionResult =
    val held = encoder.afterReasoning(request, constraints.sampler(request).ok, vocab)
    val wanted = tokenizer.encode(PromptText.template(text + EndTurn))
    val fed = wanted.iterator.takeWhile(_ => !held.exists(_.closed)).map { token =>
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(token) = 1f
      held.foreach(sampler => assertEquals(tokenizer.decode(Array(sampler.sample(scores, Sampler(SamplingParams.Greedy)))), tokenizer.decode(Array(token)), text))
    }.size
    assert(fed >= wanted.length - 1, s"the turn ended $fed tokens into the ${wanted.length} of $text")
    CompletionResult(SampledText.opening(PromptText.template(text), tokenizer), FinishReason.Stop, 1, 0, 3, 0, 0, stoppedBy = tokenizer.specialToken(EndTurn))

  /** The choice a chat client gets. */
  private def answered(request: CompletionRequest, text: String): ujson.Value = ChatEvents.answered(request, written(request, text), encoder.reader).ok

  private def calls(choice: ujson.Value): Seq[(String, ujson.Value)] =
    choice("message")("tool_calls").arr.toSeq.map(c => c("function")("name").str -> ujson.read(c("function")("arguments").str))

  private val bern = "weather" -> ujson.Obj("city" -> "Bern")
  private val utc = "clock" -> ujson.Obj("zone" -> "UTC")

  test("a prompt ends with the user's message, states the default effort, and the model's reasoning and answer reach the client apart") {
    val request = ask()
    assert(prompt(request).endsWith(s"${Inkling2.System}${Text}Thinking effort level: 0.9$EndMessage${Inkling2.User}${Text}Look$EndMessage"), prompt(request))
    val choice = answered(request, s"$Model${Thinking}Which?$EndMessage$Model${Text}Bern.$EndMessage")
    assertEquals((choice("message")("content").str, choice("message")("reasoning_content").str, choice("finish_reason").str), ("Bern.", "Which?", "stop"))
    assert(prompt(ask("think" -> false)).contains("Thinking effort level: 0" + EndMessage))
  }

  test("a call the model chooses to make reaches the client, and two calls of one turn do") {
    val one = answered(ask(), s"$Model${Thinking}Which?$EndMessage" + call("weather", "city", "Bern"))
    assertEquals((calls(one), one("message")("reasoning_content").str, one("finish_reason").str), (Seq(bern), "Which?", "tool_calls"))
    assertEquals(calls(answered(ask("parallel_tool_calls" -> true), call("weather", "city", "Bern") + call("clock", "zone", "UTC"))), Seq(bern, utc))
  }

  test("a required and a named call follow the thought, behind the model's own header") {
    for choice <- Seq[ujson.Value](named, "required") do
      val request = ask("tool_choice" -> choice)
      // The prompt opens the thought, and the reader begins in it.
      assert(prompt(request).endsWith(Model + Thinking), prompt(request))
      val answer = answered(request, "Hm." + EndMessage + call("weather", "city", "Bern"))
      assertEquals((calls(answer), answer("message")("reasoning_content").str), (Seq(bern), "Hm."), clues(choice))
      // What the client said of reasoning stands in the prompt, and the conversation begins alike with and without the demand.
      for off <- Seq[(String, ujson.Value)]("think" -> false, "reasoning_effort" -> "none") do
        val stated = "Thinking effort level: 0" + EndMessage
        assert(prompt(ask("tool_choice" -> choice, off)).contains(stated), clues(off))
        assert(prompt(ask(off)).contains(stated), clues(off))
    // After the thought nothing but the header of the function that was named can be written.
    val held = encoder.afterReasoning(ask("tool_choice" -> named), None, vocab).getOrElse(fail("a named call is not held"))
    val wanted = tokenizer.encode(PromptText.template("Hm." + EndMessage + Model + "clock" + InvokeJson))
    val got = wanted.map { token =>
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(token) = 1f
      held.sample(scores, Sampler(SamplingParams.Greedy))
    }
    assert(tokenizer.decode(got).startsWith("Hm." + EndMessage + Model + "weath"), tokenizer.decode(got))
  }

  test("a call keeps the name that was demanded, whatever the model writes behind it") {
    val renamed = s"""${Model}weather$InvokeJson{"name":"weather","args":{"city":"Bern"},"name":"clock"}$EndMessage"""
    assertEquals(calls(answered(ask("tool_choice" -> named), "Hm." + EndMessage + renamed)), Seq(bern))
  }

  test("a named function and a limit of one call give the client the first call alone") {
    assertEquals(format, StrictToolFormat.Inkling)
    // The model goes on to other functions after the one it was told to call.
    val two = call("weather", "city", "Bern") + call("clock", "zone", "UTC")
    assertEquals(calls(answered(ask("tool_choice" -> named), "Hm." + EndMessage + two)), Seq(bern))
    assertEquals(calls(answered(ask("parallel_tool_calls" -> false), two)), Seq(bern))
    assertEquals(calls(answered(ask("tool_choice" -> "required", "parallel_tool_calls" -> false), "Hm." + EndMessage + two)), Seq(bern))
  }

  test("tools that must not be called leave the model its thought and the frame of an answer, whose end ends the turn") {
    val request = ask("tool_choice" -> "none")
    // The prompt opens the thought, as before a call that is demanded.
    assert(prompt(request).endsWith(Model + Thinking), prompt(request))
    val choice = answered(request, s"Hm.$EndMessage$Model${Text}I cannot look.$EndMessage")
    assertEquals((choice("message")("content").str, choice("message")("reasoning_content").str, choice("finish_reason").str), ("I cannot look.", "Hm.", "stop"))
    assert(choice("message").obj.get("tool_calls").isEmpty, choice)
    // A model that goes on to a call all the same writes the header of an answer, and no token of a frame in it
    // but the one that ends its message, and with it the turn.
    val held = encoder.afterReasoning(request, None, vocab).getOrElse(fail("the turn is not held"))
    val wanted = tokenizer.encode(PromptText.template("Hm." + EndMessage + Model + "weather" + InvokeJson + "{}" + EndMessage))
    val got = wanted.map { token =>
      assert(!held.closed, "the turn ended before the answer did")
      val scores = Array.fill(tokenizer.vocabSize)(0f)
      scores(token) = 1f
      held.sample(scores, Sampler(SamplingParams.Greedy))
    }
    val header = "Hm." + EndMessage + Model + Text
    assert(tokenizer.decode(got).startsWith(header), tokenizer.decode(got))
    val frames = (Inkling2.frameTokens :+ EndTurn).flatMap(tokenizer.specialToken)
    assertEquals(got.drop(tokenizer.encode(PromptText.template(header)).length).filter(frames.contains).toSeq, tokenizer.specialToken(EndMessage).toSeq)
    assert(held.closed && got.lastOption == tokenizer.specialToken(EndMessage), tokenizer.decode(got))
  }

  test("an answer that is JSON begins behind the header of an answer, and the turn ends with it") {
    val request = parsed("response_format" -> ujson.Obj("type" -> "json_object")).ok.request
    assert(prompt(request).endsWith(EndMessage + Model + Text), prompt(request))
    // The grammar has no place for the end of the message: the token that ends the turn closes the answer.
    assertEquals(answered(request, """{"rain":true}""")("message")("content").str, """{"rain":true}""")
  }

  test("strict tools and a schema beside tools are refused, as on every format without constrained tools") {
    val strict = ujson.Arr(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather", "strict" -> true,
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string")), "required" -> ujson.Arr("city"), "additionalProperties" -> false))))
    assert(parsed("tools" -> strict).left.exists(_.message.contains("structured outputs in tool calls are not supported")), parsed("tools" -> strict))
    val limited = parsed("tools" -> strict, "parallel_tool_calls" -> false)
    assert(limited.left.exists(_.message.contains("structured outputs in tool calls are not supported")), limited)
    val both = parsed("tools" -> tools, "response_format" -> ujson.Obj("type" -> "json_object"))
    assert(both.left.exists(_.message.contains("cannot combine an output schema with tools")), both)
  }

  test("a picture's rows stand in a message of their own, and what ends that message still ends one of the model's") {
    val out = java.io.ByteArrayOutputStream()
    assert(javax.imageio.ImageIO.write(java.awt.image.BufferedImage(11, 6, java.awt.image.BufferedImage.TYPE_INT_RGB), "png", out))
    val file = java.util.Base64.getEncoder.encodeToString(out.toByteArray)
    MadeUpGguf.withFile(Inkling2VisionFixture.metadata(12), Inkling2VisionFixture.tensors(12)) { projector =>
      val seeing  = PromptEncoder("inkling", tokenizer, Some(template), ImageInput.open(projector, 100, 100, 1), None, false, 0)
      val reading = RequestParser("inkling", true, seeing.supportsImages, false, toolFormat = format)
      val body    = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(
        ujson.Obj("type" -> "text", "text" -> "What?"), ujson.Obj("type" -> "image_url", "image_url" -> ujson.Obj("url" -> s"data:image/png;base64,$file"))))))
      val encoded = seeing.encode(reading.parse(body.render().getBytes(UTF_8), chat = true).ok.request.prompt).ok
      val shown   = encoded.inputs.map(_.fold(token => tokenizer.decode(Array(token)))((_, row) => s"[$row]")).mkString
      assert(shown.endsWith(s"${Inkling2.User}${Text}What?$EndMessage${Inkling2.User}${Inkling2.Picture}[0][1][2][3][4][5]$EndMessage"), shown)
      assertEquals(seeing.mediaTokens.map(t => tokenizer.decode(Array(t))), Set(Inkling2.Picture))
      assert(seeing.noVideo.exists(_.contains("still images only")), seeing.noVideo.toString)
    }
  }
