package scallama.sampling

import scallama.tokenizer.{ChatTemplate, MistralForms}
import java.nio.charset.StandardCharsets.UTF_8

class MistralFormatsGrammarSuite extends munit.FunSuite:
  private val opening = "[TOOL_CALLS]"
  private object Vocab extends GrammarVocabulary:
    private val marks = Vector(opening, "[CALL_ID]", "[ARGS]", "</s>")
    val vocabSize = 256 + marks.size
    val stops = Set(vocabSize - 1)
    def isSpecial(id: Int) = id >= 256
    def specialToken(text: String) = Option(marks.indexOf(text)).filter(_ >= 0).map(256 + _)
    def bytes(id: Int) = if isSpecial(id) then marks(id - 256).getBytes(UTF_8) else Array(id.toByte)
    def encode(text: String): List[Int] =
      if text.isEmpty then Nil
      else marks.find(text.startsWith) match
        case Some(m) => specialToken(m).get :: encode(text.drop(m.length))
        case None    => text.head.toInt :: encode(text.tail)

  private def schema(kind: String) =
    val spec = ujson.read(s"""{"type":"object","properties":{"x":{"type":"$kind"}},"required":["x"]}""")
    JsonGrammar.compile(spec).fold(fail(_), identity)

  private val tools = Map("f" -> schema("string"), "ff" -> schema("integer"))
  private val answer = schema("boolean")
  private val greedy = Sampler(SamplingParams.Greedy)
  private val eos = Vocab.stops.head
  private val open = Vocab.specialToken(opening).get

  private def takes(s: ConstrainedSampler, id: Int): Boolean =
    val logits = Array.fill(Vocab.vocabSize)(-50f)
    logits(id) = 50f
    s.sample(logits, greedy) == id

  private def accepts(s: ConstrainedSampler, text: String): Boolean = Vocab.encode(text).forall(takes(s, _))

  private case class Form(label: String, template: ChatTemplate, list: Boolean):
    def entry(name: String, args: String, id: String = "AbC123xyz"): String =
      if list then s"""{"name": "$name", "arguments": $args, "id": "$id"}"""
      else s"$name[CALL_ID]$id[ARGS]$args"
    def wire(entries: String*): String =
      if list then entries.mkString(opening + "[", ", ", "]") else entries.mkString(opening, "\n" + opening, "")

  private val forms = Seq(
    Form("Small 3.2", ChatTemplate.select("mistral3", _ => true, Some(MistralForms.id)).get, list = false),
    Form("Small 3.1", ChatTemplate.select("mistral3", _ => true, Some(MistralForms.list)).get, list = true),
    Form("NeMo", ChatTemplate.select("llama", tag => MistralForms.nemo.contains(tag), Some(MistralForms.nemo)).get, list = true))

  for form <- forms do
    val first = form.entry("f", """{"x":"ok"}""")
    val second = form.entry("ff", """{"x":7}""", "987654321")
    val one = form.wire(first)
    val two = form.wire(first, second)
    def fresh(structured: Boolean = false, multiple: Boolean = false) =
      if structured then ConstrainedSampler.answerOrCall(Vocab, form.template, answer, tools, Map.empty, Map.empty,
        thinking = false, inThought = false, multiple = multiple).getOrElse(fail("no answer or call grammar"))
      else ConstrainedSampler.automatic(Vocab, form.template, tools, thinking = false, multiple = multiple)
        .getOrElse(fail("no automatic call grammar"))

    test(s"${form.label} keeps ordinary text separate from a sampled strict call") {
      val text = fresh()
      assert(opening.forall(c => takes(text, c.toInt)) && accepts(text, " is text") && takes(text, eos))
      val reply = fresh(structured = true)
      assert(accepts(reply, """{"x":true}""") && reply.closed)
      assert(!accepts(fresh(structured = true), """{"x":"ok"}"""))
      for structured <- Seq(false, true) do
        val held = fresh(structured)
        assert(accepts(held, one) && held.closed && takes(held, eos), one)
        assert(!accepts(fresh(structured), two), two)
        val partial = fresh(structured)
        assert(accepts(partial, one.init) && !takes(partial, eos))
    }

    test(s"${form.label} binds each strict name to its schema and requires nine alphanumeric ID characters") {
      val bad = Seq(form.entry("other", """{"x":"ok"}"""), form.entry("ff", """{"x":"ok"}"""), form.entry("f", """{"x":1}"""),
        form.entry("f", "{}")) ++ Seq("AbC123xy", "AbC123xyzz", "AbC12-xyz").map(form.entry("f", """{"x":"ok"}""", _))
      for structured <- Seq(false, true); entry <- bad do
        assert(!accepts(fresh(structured), form.wire(entry)), entry)
        assert(!accepts(fresh(structured, multiple = true), form.wire(first, entry)), entry)
    }

    test(s"${form.label} starts a required call behind the prefilled opener and honors the named choice") {
      def required(choices: Map[String, JsonGrammar]) =
        ConstrainedSampler.automatic(Vocab, form.template, choices, thinking = false, required = true)
          .getOrElse(fail("no required call grammar"))
      val named = tools - "ff"
      val single = required(named)
      assert(accepts(single, one.stripPrefix(opening)) && single.closed)
      assert(!accepts(required(named), form.wire(second).stripPrefix(opening)))
      assert(accepts(required(tools), form.wire(second).stripPrefix(opening)))
      assert(!takes(required(tools), eos))
      assert(!takes(required(tools), open))
    }

    test(s"${form.label} continues a prefilled name with the rest of its native call") {
      def named(schema: JsonGrammar) =
        ConstrainedSampler.automatic(Vocab, form.template, Map("f" -> schema), thinking = false, required = true, forced = Some("f"))
          .getOrElse(fail("no named call grammar"))
      val prefix = form.template.toolSyntax.get.opening(Some("f"))
      assertEquals(prefix, opening + (if form.list then """[{"name": "f", "arguments": """ else "f[CALL_ID]000000000[ARGS]"))
      if !form.list then
        val parts = form.template.toolSyntax.get.openingParts(Some("f")).parts
        val zeros = "0" * scallama.tokenizer.templates.Mistral.CallIdLength
        assertEquals(parts.last, scallama.tokenizer.PromptPart.Template(s"[CALL_ID]$zeros[ARGS]"))
      def rest(wire: String) = if form.list then wire.stripPrefix(prefix) else wire.drop(wire.indexOf("[ARGS]") + "[ARGS]".length)
      val strict = named(tools("f"))
      assert(accepts(strict, rest(one)) && strict.closed)
      val other = rest(form.wire(form.entry("f", """{"x":7}""")))
      assert(!accepts(named(tools("f")), other))
      val ordinary = named(JsonGrammar.anyObject)
      assert(accepts(ordinary, other) && ordinary.closed)
      assert(!takes(named(JsonGrammar.anyObject), eos))
    }

    test(s"${form.label} allows parallel calls only at the native boundary") {
      for structured <- Seq(false, true) do
        val pair = fresh(structured, multiple = true)
        assert(accepts(pair, two) && takes(pair, eos), two)
        assertEquals(pair.closed, form.list)
        val after = fresh(structured, multiple = true)
        assert(accepts(after, one))
        assertEquals(takes(after, open), !form.list)
        if form.list then
          val spaced = opening + " [ \n " + first.replace(":", " : ") + " \t ]"
          assert(accepts(fresh(structured), spaced))
          for bad <- Seq("[]", "[" + first + ",]", "[" + first.replace("\"id\"", "\"extra\"") + "]") do
            assert(!accepts(fresh(structured, multiple = true), opening + bad), bad)
        else
          val held = fresh(structured, multiple = true)
          assert(accepts(held, one) && !takes(held, '['.toInt))
    }
