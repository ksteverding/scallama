package scallama.tokenizer

/** The Reasoning files write their thoughts as [THINK]...[/THINK], as the publisher's
  * target/publisher/Ministral-3-14B-Reasoning-2512.jinja shows; the Instruct templates
  * beside it have no such marker.
  */
object MistralReasoningSuite:
  private[scallama] val source = MistralToolSuite.source + "{{- '[THINK]' ~ reasoning ~ '[/THINK]' }}"

class MistralReasoningSuite extends munit.FunSuite:
  import MistralReasoningSuite.*
  import ResponseEvent.*

  private val tokenizer = scallama.server.MistralNamedSuite.tokenizer
  private val tools = Seq(ujson.Obj("name" -> "weather"))

  private def select(own: String) = ChatTemplate.select("mistral3", tokenizer.specialToken(_).isDefined, Some(own)).get
  private val reasoning = select(source)
  private val instruct = select(MistralToolSuite.source)

  private def combined(pieces: Seq[ResponseEvent]): Seq[ResponseEvent] =
    pieces.foldLeft(Vector.empty[ResponseEvent]) { (out, piece) =>
      (out.lastOption, piece) match
        case (Some(Content(a)), Content(b))     => out.init :+ Content(a + b)
        case (Some(Reasoning(a)), Reasoning(b)) => out.init :+ Reasoning(a + b)
        case (Some(Arguments(a)), Arguments(b)) => out.init :+ Arguments(a + b)
        case _ => out :+ piece
    }

  private def sampled(text: String): SampledText = SampledText.opening(PromptText.template(text), tokenizer)

  test("only a file whose own template writes [THINK] selects the reasoning markers"):
    assertEquals(reasoning.reasoningMarkers, Markers("[THINK]", "[/THINK]"))
    assert(reasoning.thinksUnasked)
    assertEquals(instruct.reasoningMarkers, Markers("<think>", "</think>"))
    assert(!instruct.thinksUnasked)

  test("the system text of a Reasoning file is written where the conversation has none and may think"):
    // Without it Ministral 3 3B Reasoning answers with no thought at all (27 December 2026).
    val asks = """{%- set default_system_message = '# HOW\n\nIt\'s so:[THINK]Your thoughts[/THINK]Here.' %}"""
    val dated = """{%- set default_system_message = 'Today is ' + today %}"""
    val own = select(asks + source)
    val hi = Seq(Message(Role.User, "Hi"))
    val written = "[SYSTEM_PROMPT]# HOW\n\nIt's so:[THINK]Your thoughts[/THINK]Here.[/SYSTEM_PROMPT][INST]Hi[/INST]"
    assertEquals(own.render(hi, thinking = true), written)
    // The markers in it are the template's, so they are control tokens and not letters.
    assertEquals(tokenizer.encode(own.renderParts(hi, true, Nil, false)).count(Set(34, 35)), 2)
    assertEquals(own.render(hi, thinking = false), "[INST]Hi[/INST]")
    assertEquals(own.render(Message(Role.System, "Be brief.") +: hi, thinking = true), "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]")
    // A developer message is a system message to these files, as in the publisher's template.
    assertEquals(own.render(Message(Role.Developer, "Be brief.") +: hi, thinking = true), "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]")
    assertEquals(select(dated + source).render(hi, thinking = true), "[INST]Hi[/INST]")

  test("history renders earlier thoughts as the publisher's Reasoning template writes them"):
    // Publisher's Ministral-3-14B-Reasoning-2512.jinja:
    // [SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST][THINK]Think[/THINK]Answer</s>[INST]Again[/INST]
    val messages = Seq(
      Message(Role.System, "Be brief."),
      Message(Role.User, "Hi"),
      Message(Role.Assistant, "Answer", reasoning = Some("Think")),
      Message(Role.User, "Again"),
    )
    assertEquals(reasoning.render(messages, thinking = true),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST][THINK]Think[/THINK]Answer</s>[INST]Again[/INST]")
    // The Instruct template beside it keeps its present behaviour and ignores the field.
    assertEquals(instruct.render(messages, thinking = true),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]Answer</s>[INST]Again[/INST]")

  test("a thought in history stays before a call and its result as the publisher writes them"):
    // Publisher's Ministral-3-14B-Reasoning-2512.jinja with no tools declared:
    // [SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Weather?[/INST][THINK]Need weather[/THINK][TOOL_CALLS]weather[ARGS]{"city": "Bern"}</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][INST]Thanks[/INST]
    val call = ToolCall("weather", ujson.Obj("city" -> "Bern"))
    val messages = Seq(
      Message(Role.System, "Be brief."),
      Message(Role.User, "Weather?"),
      Message(Role.Assistant, "", Seq(call), Some("Need weather")),
      Message(Role.Tool, "Sunny"),
      Message(Role.User, "Thanks"),
    )
    assertEquals(reasoning.render(messages, thinking = true),
      """[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Weather?[/INST][THINK]Need weather[/THINK][TOOL_CALLS]weather[ARGS]{"city": "Bern"}</s>[TOOL_RESULTS]Sunny[/TOOL_RESULTS][INST]Thanks[/INST]""")

  test("consecutive assistant messages with thoughts match the publisher's grouping"):
    // Publisher's Ministral-3-14B-Reasoning-2512.jinja:
    // [SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST][THINK]T1[/THINK]A[THINK]T2[/THINK]B</s>[INST]Next[/INST]
    val both = Seq(
      Message(Role.System, "Be brief."),
      Message(Role.User, "Hi"),
      Message(Role.Assistant, "A", reasoning = Some("T1")),
      Message(Role.Assistant, "B", reasoning = Some("T2")),
      Message(Role.User, "Next"),
    )
    assertEquals(reasoning.render(both, thinking = true),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST][THINK]T1[/THINK]A[THINK]T2[/THINK]B</s>[INST]Next[/INST]")
    // And with a thought only on the first or only on the second message.
    assertEquals(reasoning.render(both.updated(3, Message(Role.Assistant, "B")), thinking = true),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST][THINK]T1[/THINK]A\n\nB</s>[INST]Next[/INST]")
    assertEquals(reasoning.render(both.updated(2, Message(Role.Assistant, "A")), thinking = true),
      "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]A[THINK]T2[/THINK]B</s>[INST]Next[/INST]")

  test("whole and streamed answers separate reasoning from the answer"):
    val thought = "I could call [TOOL_CALLS]weather[ARGS]{} but no"
    val answer = "Let me check."
    val call = "[TOOL_CALLS]weather[ARGS]{}"
    val wire = "[THINK]" + thought + "[/THINK]" + answer + call
    val expected = Seq(Reasoning(thought), Content(answer), CallStart("weather"), Arguments("{}"), CallEnd(true))
    val whole = ResponseReader(reasoning, true, tools, controls = Map(9 -> "[TOOL_CALLS]"))
    val found = whole.feed(sampled(wire)) ++ whole.finish()
    assertEquals(found.collect { case Reasoning(s) => s }.mkString, thought)
    assertEquals(found.collect { case Content(s) => s }.mkString, answer)
    assertEquals(found.collect { case Calls(calls) => calls }.flatten, Seq(ToolCall("weather", ujson.Obj())))
    val input = sampled(wire)
    for at <- 0 to input.text.length do
      val reader = ResponseReader(reasoning, true, tools, controls = Map(9 -> "[TOOL_CALLS]")).streaming
      val pieces = reader.feed(input.slice(0, at)) ++ reader.feed(input.slice(at, input.text.length)) ++ reader.finish()
      assertEquals(combined(pieces), expected, at)

  test("an Instruct template keeps [THINK] as ordinary answer text"):
    val reader = ResponseReader(instruct, false, tools, controls = Map(9 -> "[TOOL_CALLS]"))
    assertEquals(reader.feed(sampled("[THINK]Think[/THINK]Answer")) ++ reader.finish(),
      Seq(Content("[THINK]Think[/THINK]Answer")))
