package scallama.tokenizer

import scallama.Fixtures.ok
import scallama.decision.{Alternative, Decider, DecisionRequest, Question, QuestionKind}
import scallama.model.DecisionHead
import templates.{Glm4, Mistral, Nemotron, Qwen3Coder, Qwen4}

/** The arguments of an earlier call, as the chat template in each family's own files writes
  * them. The expected texts are what those templates give in Jinja. An integer stays an
  * integer, and any other number has Python's spelling. The decision models read the numbers
  * of a request's state and question in the same way.
  */
class NumberSpellingSuite extends munit.FunSuite:
  import ChatTemplate.*

  private val tool = ujson.read("""{"type": "function", "function": {"name": "move", "description": "Moves.",
    "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}}}""")
  private val turns = Seq(
    Message(Role.User, "Go."),
    Message(Role.Assistant, "", Seq(ToolCall("move", HistoryJson("""{"x": 10.0, "n": 3, "e": 1e-7, "list": [1.0, 2], "o": {"y": 2.0}}""")))),
    Message(Role.Tool, "done"),
  )

  private val fields = Seq("x" -> "10.0", "n" -> "3", "e" -> "1e-07", "list" -> "[1.0, 2]", "o" -> """{"y": 2.0}""")
  private val json = """{"x": 10.0, "n": 3, "e": 1e-07, "list": [1.0, 2], "o": {"y": 2.0}}"""
  private val tagged = fields.map((name, value) => s"<arg_key>$name</arg_key><arg_value>$value</arg_value>").mkString("<tool_call>move", "", "</tool_call>")
  private val xml = fields.map((name, value) => s"<parameter=$name>\n$value\n</parameter>\n").mkString("<function=move>\n", "", "</function>")

  for (family, template, expected) <- Seq[(String, ChatTemplate, String)](
    ("Qwen3", Qwen3, s"""{"name": "move", "arguments": $json}"""),
    ("Qwen3.5", Qwen35, xml),
    ("Qwen4", Qwen4(), xml),
    ("Qwen3 Coder", Qwen3Coder(""), xml),
    ("Qwen3 Coder in GGUF files", Qwen3Coder("macro render_item_list("), xml.replace("""{"y": 2.0}""", "{'y': 2.0}")),
    ("LFM2.5", Lfm2Moe, fields.map((name, value) => s"$name=$value").mkString("[move(", ", ", ")]")),
    ("Granite 4", Granite4, xml),
    ("Nemotron 3", Nemotron, xml),
    ("Llama 3", Llama3, s"""{"name": "move", "parameters": $json}"""),
    ("Gemma 4", Gemma4, "call:move{e:1e-07,list:[1.0,2],n:3,o:{y:2.0},x:10.0}"),
    ("Muse Glimmer", MuseGlimmer(), fields.map((name, value) => s"""<atem:parameter name="$name">$value</atem:parameter>\n""").mkString),
    ("Flint", Flint, tagged),
    ("GLM-4.7-Flash", Glm4, tagged),
    ("Mistral", Mistral(Mistral.Generation.V7), s"[TOOL_CALLS]move[ARGS]$json"),
    ("NemoChonk", NemoChonk(), s"[TOOL_CALLS]move[ARGS]$json"),
  ) do
    test(s"$family writes the numbers of an earlier call as the publisher's template does") {
      val prompt = template.render(turns, thinking = false, Seq(tool))
      assert(prompt.contains(expected), prompt)
    }

  private val limit = Question("q", QuestionKind.Choice, HistoryJson("""{"limit": 10.0}"""), Seq(Alternative("a", ujson.Null), Alternative("b", ujson.Null)))
  private val request = DecisionRequest(HistoryJson("""{"price": 10.0, "n": 3, "rate": 1e-7}"""), Seq(limit))

  for (model, expected) <- Seq(
    "kev:0.8b-q8_0" -> "price: 10.0\nn: 3\nrate: 1e-07",
    "tev1:0.8b" -> """{"state": {"price": 10.0, "n": 3, "rate": 1e-07}, "question": "{\"limit\":10.0}""",
    "nimble:9b" -> """{"context": "{\"price\": 10.0, \"n\": 3, \"rate\": 1e-07}""",
    "d3:2b" -> "State:\n{\"price\": 10.0, \"n\": 3, \"rate\": 1e-07}",
    "d1:3b" -> "{\n  \"price\": 10.0,\n  \"n\": 3,\n  \"rate\": 1e-07\n}",
    "clef-flash:9b" -> """{"n":3,"price":10.0,"rate":1e-07}""",
  ) do
    test(s"$model reads the numbers of a request as the template in its file writes them") {
      val file = PromptParityCases.path(model)
      assume(file.nonEmpty, s"$model is unavailable")
      val tokenizer = PromptParityCases.tokenizer(file.get)
      val ask = Decider(DecisionHead(OtherPromptParity.decisions(model), Map.empty), tokenizer).ask(request, limit).ok
      val prompt = tokenizer.decode(ask.tokens)
      assert(prompt.contains(expected), prompt)
    }
