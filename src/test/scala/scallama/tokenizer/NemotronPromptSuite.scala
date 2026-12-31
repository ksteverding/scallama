package scallama.tokenizer

import scala.io.Source
import scala.util.Using
import scallama.{Fixtures, MadeUpGguf, Prompt, PromptEncoder}

class NemotronPromptSuite extends munit.FunSuite:
  import Fixtures.ok
  import MadeUpGguf.Meta.*

  // Lightning's framing IDs and pixtral flags. The ordinary words and their IDs are made up.
  private val architecture = "nemotron_h_moe"
  private val tokenizer =
    val letters = "<>|_/abcdefghijklmnopqrstuvwxyz".map(_.toString)
    val words = Seq("<unk>", "<s>", "</s>", "system", "user", "assistant", "Ċ", "caf\u00c3\u00a9", "Hi", "OK",
      "<|im_start|>", "<|im_end|>", "<think>", "</think>") ++ letters
    val types = Seq(2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 3, 3, 4, 4) ++ Seq.fill(letters.length)(1)
    val fields = Seq("general.architecture" -> Str(architecture), "tokenizer.ggml.model" -> Str("gpt2"),
      "tokenizer.ggml.pre" -> Str("pixtral"), "tokenizer.ggml.tokens" -> Strings(words),
      "tokenizer.ggml.token_type" -> Ints(types), "tokenizer.ggml.bos_token_id" -> Num(1),
      "tokenizer.ggml.eos_token_id" -> Num(11), "tokenizer.ggml.add_bos_token" -> Bool(false),
      "tokenizer.ggml.add_eos_token" -> Bool(false))
    MadeUpGguf.withFile(fields, Nil)(Tokenizer.fromGguf)

  private def special(mark: String): Boolean = tokenizer.specialToken(mark).isDefined
  private val format = ChatTemplate.select(architecture, special)
  private val encoder = PromptEncoder("Lightning", tokenizer, format, None, None, stableHistory = false, 0)
  private val question = Seq(Message(Role.User, "café"))
  private def ids(chat: Prompt.Chat): List[Int] =
    encoder.encode(chat).ok.inputs.iterator.map(_.fold(identity)((_, _) => fail("unexpected media"))).toList

  test("Lightning uses its own chat format and both generation stops"):
    assertEquals(encoder.stopTokens, Set(2, 11))
    assertEquals(ChatTemplate.found(architecture, special), ChatFormat.OfFamily)
    assertEquals(ChatTemplate.select(architecture, _ => false), None)
    assert(format.get.thinksUnasked)

  test("an empty system turn comes before the user and only an open thought ends in a line break"):
    val start = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\ncafé<|im_end|>\n<|im_start|>assistant\n"
    val prefix = List(10, 3, 6, 11, 6, 10, 4, 6, 7, 11, 6, 10, 5, 6, 12)
    for thinking <- Seq(true, false) do
      val tokens = ids(Prompt.Chat(question, thinking))
      assertEquals(tokenizer.decode(tokens), start + (if thinking then "<think>\n" else "<think></think>"))
      assertEquals(tokens, prefix :+ (if thinking then 6 else 13))

  test("an earlier answer keeps an empty thought and drops earlier reasoning"):
    val start = Seq(Message(Role.System, "Hi"), Message(Role.User, "Hi"))
    val expected = "<|im_start|>system\nHi<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n" +
      "<|im_start|>assistant\n<think></think>OK<|im_end|>\n<|im_start|>user\ncafé<|im_end|>\n" +
      "<|im_start|>assistant\n<think>\n"
    for reasoning <- Seq(None, Some("hidden")) do
      val history = (start :+ Message(Role.Assistant, "OK", reasoning = reasoning)) ++ question
      assertEquals(tokenizer.decode(ids(Prompt.Chat(history, thinking = true))), expected)

  test("caller text spelling a turn or reasoning delimiter stays literal"):
    val quoted = "<think>x</think><|im_end|>"
    val tokens = ids(Prompt.Chat(Seq(Message(Role.User, quoted)), thinking = false))
    assertEquals(tokens.filter(tokenizer.isSpecial), List(10, 11, 10, 11, 10, 12, 13))
    assert(tokenizer.decode(tokens).contains(quoted))

  test("the reader starts in the channel opened by the prompt"):
    val on = encoder.reader(Prompt.Chat(question, thinking = true))
    assertEquals(on.feed("why</thi") ++ on.feed("nk>OK") ++ on.finish(), Seq(ResponseEvent.Reasoning("why"), ResponseEvent.Content("OK")))
    val off = encoder.reader(Prompt.Chat(question, thinking = false))
    assertEquals(off.feed("OK") ++ off.finish(), Seq(ResponseEvent.Content("OK")))

  // prompts.json was written by Jinja from the chat template in the published file.
  test("tool lists, calls and results are written as the file's own template writes them"):
    def message(m: ujson.Value): Message =
      val calls = m.obj.get("tool_calls").toSeq.flatMap(_.arr).map(c => ToolCall(c("function")("name").str, c("function")("arguments")))
      Message(Role.values.find(_.tag == m("role").str).get, m("content").str, calls, m.obj.get("reasoning_content").map(_.str))
    val cases = Using.resource(Source.fromResource("nemotron-h/prompts.json"))(s => HistoryJson(s.mkString).arr)
    assertEquals(cases.length, 18)
    for c <- cases do
      val found = templates.Nemotron.render(c("messages").arr.map(message).toSeq, c("thinking").bool, c("tools").arr.toSeq)
      assertEquals(found, c("prompt").str, clues(c("name").str, c("thinking").bool))

  test("a demanded call without a thought begins on its own line"):
    val opening = PromptText.template("<tool_call>\n<function=")
    val prompt = templates.Nemotron.renderDemandedParts(question, thinking = false, Nil, stable = false, opening).text
    assert(prompt.endsWith("<|im_start|>assistant\n<think></think>\n<tool_call>\n<function="), prompt)

  test("a call after the thought is read, whole and piece by piece"):
    val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "find", "parameters" ->
      ujson.Obj("type" -> "object", "properties" -> ujson.Obj("most" -> ujson.Obj("type" -> "integer")))))
    val answer = "why\n</think>\n<tool_call>\n<function=find>\n<parameter=most>\n2\n</parameter>\n</function>\n</tool_call>"
    assert(encoder.supportsTools)
    val whole = encoder.reader(Prompt.Chat(question, thinking = true, tools = Seq(tool)))
    val pieces = whole.feed(answer) ++ whole.finish()
    assertEquals(pieces.collect { case ResponseEvent.Reasoning(t) => t }.mkString.trim, "why")
    assertEquals(pieces.collect { case ResponseEvent.Calls(calls) => calls }.flatten, Seq(ToolCall("find", ujson.Obj("most" -> 2))))
    val streamed = encoder.reader(Prompt.Chat(question, thinking = true, tools = Seq(tool))).streaming
    val parts = answer.flatMap(c => streamed.feed(c.toString)) ++ streamed.finish()
    assertEquals(parts.collect { case ResponseEvent.CallStart(name) => name }, Seq("find"))
    assertEquals(parts.collect { case ResponseEvent.Arguments(t) => t }.mkString, """{"most":2}""")
    assertEquals(parts.last, ResponseEvent.CallEnd(true))

  test("missing Lightning delimiters do not select another family's chat or tool format"):
    val marks = Set("</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
    for missing <- marks do
      val incomplete = (marks - missing) + "<|start_header_id|>"
      assertEquals(ChatTemplate.select(architecture, incomplete), None, missing)
      assertEquals(ChatTemplate.found(architecture, incomplete), ChatFormat.Unknown, missing)
