package scallama.server

import scallama.{CompletionRequest, Prompt}
import scallama.sampling.{CoderToolGrammar, GemmaToolGrammar, JsonGrammar, SamplingParams}
import scallama.tokenizer.{HistoryJson, Message, Role, ToolCall, ToolChoice}

class IdenticalCallSuite extends munit.FunSuite:
  private def call(name: String, arguments: String) = ToolCall(name, ujson.read(arguments))
  private def assistant(calls: ToolCall*) = Message(Role.Assistant, "", calls.toSeq)
  private def user(text: String) = Message(Role.User, text)
  private val result = Message(Role.Tool, "Found.")
  private val offer = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))

  test("a call with no tool result after it does not count: two answered turns are needed for a loop") {
    val again = call("lookup", """{"city":"Paris"}""")
    val pending: Prompt.Chat = Prompt.Chat(Seq(user("Go"), assistant(again), result, assistant(again)), tools = Seq(offer))
    assertEquals(IdenticalCall.looping(pending), Nil)
    val answered: Prompt.Chat = Prompt.Chat(Seq(user("Go"), assistant(again), result, assistant(again), result), tools = Seq(offer))
    assertEquals(IdenticalCall.looping(answered), Seq(again))
  }

  test("with no user message two identical answered turns are a loop") {
    val done = call("lookup", "{}")
    val chat: Prompt.Chat = Prompt.Chat(Seq(assistant(done), result, assistant(done), result), tools = Seq(offer))
    assertEquals(IdenticalCall.looping(chat), Seq(done))
  }

  test("same name and same arguments in another key order and spacing is a repeat") {
    val done = IdenticalCall.Guard(Seq(call("lookup", """{"city":"Paris","n":2}""")), Nil)
    assert(IdenticalCall.isRepeat(done, "lookup", """{ "n" : 2 , "city" : "Paris" }"""))
  }

  test("other arguments, another name and text that is not JSON are not repeats") {
    val done = IdenticalCall.Guard(Seq(call("lookup", """{"city":"Paris"}""")), Nil)
    assert(!IdenticalCall.isRepeat(done, "lookup", """{"city":"Rome"}"""))
    assert(!IdenticalCall.isRepeat(done, "other", """{"city":"Paris"}"""))
    assert(!IdenticalCall.isRepeat(done, "lookup", """{"city":"""))
    assert(!IdenticalCall.isRepeat(done, "lookup", "not json"))
    assert(!IdenticalCall.isRepeat(IdenticalCall.Guard(Nil, Nil), "lookup", """{"city":"Paris"}"""))
  }

  test("onlyRepeats needs a non-empty group in which every call repeats") {
    val done = IdenticalCall.Guard(Seq(call("lookup", """{"city":"Paris"}""")), Nil)
    assert(IdenticalCall.onlyRepeats(done, Seq("lookup" -> """{ "city" : "Paris" }""")))
    assert(!IdenticalCall.onlyRepeats(done, Seq("lookup" -> """{"city":"Paris"}""", "lookup" -> """{"city":"Rome"}""")))
    assert(!IdenticalCall.onlyRepeats(done, Nil))
  }

  test("withoutTools clears the tools, the three grammars and parallel calls, keeping messages and sampling") {
    val messages = Seq(user("Look it up."), assistant(call("lookup", "{}")), result)
    val chat: Prompt.Chat = Prompt.Chat(messages, tools = Seq(offer))
    val sampling = SamplingParams(temperature = 0.1f, topK = 3)
    val parameters = ujson.Obj("type" -> "object", "properties" -> ujson.Obj())
    val request = CompletionRequest(
      prompt = chat,
      sampling = sampling,
      autoTools = Map("lookup" -> JsonGrammar.anyObject),
      coderTools = Map("lookup" -> CoderToolGrammar.loose(parameters)),
      gemmaTools = Map("lookup" -> GemmaToolGrammar.loose(parameters)),
      parallelToolCalls = true,
    )
    val without = IdenticalCall.withoutTools(request)
    assertEquals(without.prompt, chat.copy(tools = Nil))
    assertEquals(without.sampling, sampling)
    assertEquals(without.autoTools, Map.empty)
    assertEquals(without.coderTools, Map.empty)
    assertEquals(without.gemmaTools, Map.empty)
    assert(!without.parallelToolCalls)

    val raw = Prompt.Raw("plain text")
    assertEquals(IdenticalCall.withoutTools(request.copy(prompt = raw)).prompt, raw)
  }

  test("guarded holds only answered calls of an automatic unconstrained chat with tools") {
    val done = call("lookup", "{}")
    val chat: Prompt.Chat = Prompt.Chat(Seq(user("Look it up."), assistant(done), result, assistant(done), result), tools = Seq(offer))
    val request = CompletionRequest(chat)
    assertEquals(IdenticalCall.guarded(request), Some(IdenticalCall.Guard(Seq(done), Seq(offer))))
    assertEquals(IdenticalCall.guarded(request.copy(prompt = chat.copy(choice = ToolChoice.Required))), None)
    assertEquals(IdenticalCall.guarded(request.copy(prompt = chat.copy(tools = Nil))), None)
    assertEquals(IdenticalCall.guarded(request.copy(strictTool = Some("lookup"))), None)
    assertEquals(IdenticalCall.guarded(request.copy(grammar = Some(JsonGrammar.anyObject))), None)
    assertEquals(IdenticalCall.guarded(request.copy(prompt = Prompt.Raw("plain text"))), None)
  }

  // An agent checks the same thing again after other steps, or once more right away (a
  // status while it waits): only a call made in both of the last two turns, back to back,
  // is a loop, so the next identical one would be the third in a row.
  test("a call answered once, or again after other steps, is not guarded") {
    val status = call("lookup", """{"city":"Paris"}""")
    val other  = call("lookup", """{"city":"Rome"}""")
    def guard(messages: Message*) = IdenticalCall.guarded(CompletionRequest(Prompt.Chat(user("Go") +: messages, tools = Seq(offer))))
    assertEquals(guard(assistant(status), result), None)
    assertEquals(guard(assistant(status), result, assistant(other), result, assistant(status), result), None)
    assertEquals(guard(assistant(status), result, assistant(other), result), None)
    assertEquals(guard(assistant(status), result, assistant(status), result).map(_.done), Some(Seq(status)))
    assertEquals(guard(assistant(other), result, assistant(status), result, assistant(status), result).map(_.done), Some(Seq(status)))
    // Of a group, only the calls that the turn before made as well.
    assertEquals(guard(assistant(status), result, assistant(status, other), result, result).map(_.done), Some(Seq(status)))
    // A user message starts a new round.
    assertEquals(guard(assistant(status), result, user("Again"), assistant(status), result), None)
  }

  // Codex waits for a running command with the same call each time.
  test("the same call with another result is a poll and not a loop") {
    val poll = call("lookup", """{"session":1,"chars":""}""")
    def guard(results: Message*) = IdenticalCall.guarded(CompletionRequest(Prompt.Chat(
      user("Run it") +: results.flatMap(result => Seq(assistant(poll), result)), tools = Seq(offer)))).map(_.done)
    def said(text: String) = Message(Role.Tool, text)
    assertEquals(guard(said("20 of 90"), said("40 of 90")), None)
    assertEquals(guard(said("20 of 90"), said("40 of 90"), said("60 of 90")), None)
    assertEquals(guard(said("20 of 90"), said("40 of 90"), said("40 of 90")), Some(Seq(poll)))
    // Of a group, only the calls whose own result is the same.
    val other = call("lookup", """{"session":2}""")
    val turns = Seq(assistant(poll, other), said("same"), said("one"), assistant(poll, other), said("same"), said("two"))
    assertEquals(IdenticalCall.looping(Prompt.Chat(user("Run it") +: turns, tools = Seq(offer))), Seq(poll))
  }

  test("offering tools in a first turn does not guard anything") {
    val chat: Prompt.Chat = Prompt.Chat(Seq(user("Look it up.")), tools = Seq(offer))
    assertEquals(IdenticalCall.guarded(CompletionRequest(chat)), None)
  }

  test("junk keys copied from the tool schema are not new arguments") {
    val schema = ujson.Obj("type" -> "function", "function" -> ujson.Obj(
      "name" -> "lookup",
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string"))),
    ))
    val guard = IdenticalCall.Guard(Seq(call("lookup", """{"city":"Paris"}""")), Seq(schema))
    assert(IdenticalCall.isRepeat(guard, "lookup", """{"city":"Paris","type":"string"}"""))
    assert(IdenticalCall.isRepeat(guard, "lookup", """{"type":"object","properties":{},"city":"Paris"}"""))
    assert(!IdenticalCall.isRepeat(guard, "lookup", """{"city":"Lyon","type":"string"}"""))
    assert(IdenticalCall.onlyRepeats(guard, Seq("lookup" -> """{"city":"Paris","type":"string"}""")))
  }

  test("a tool without properties, or not offered, compares the arguments unchanged") {
    val done = Seq(call("lookup", """{"city":"Paris"}"""))
    val bare = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup"))
    assert(!IdenticalCall.isRepeat(IdenticalCall.Guard(done, Seq(bare)), "lookup", """{"city":"Paris","type":"string"}"""))
    val other = IdenticalCall.Guard(done, Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "other"))))
    assert(!IdenticalCall.isRepeat(other, "lookup", """{"city":"Paris","type":"string"}"""))
    assert(IdenticalCall.isRepeat(other, "lookup", """{"city":"Paris"}"""))
  }

  test("large integers beyond 2^53 stay distinct, while 5 and 5.0 are still equal") {
    val done = IdenticalCall.Guard(Seq(call("lookup", """{"id":9007199254740992}""")), Nil)
    assert(!IdenticalCall.isRepeat(done, "lookup", """{"id":9007199254740993}"""))
    assert(IdenticalCall.isRepeat(IdenticalCall.Guard(Seq(call("lookup", """{"id":5}""")), Nil), "lookup", """{"id":5.0}"""))
  }

  test("stored HistoryJson large integers are compared by their digits") {
    val done = IdenticalCall.Guard(Seq(ToolCall("lookup", HistoryJson("""{"id":9007199254740993}"""))), Nil)
    assert(IdenticalCall.isRepeat(done, "lookup", """{"id":9007199254740993}"""))
    assert(!IdenticalCall.isRepeat(done, "lookup", """{"id":9007199254740992}"""))
  }
