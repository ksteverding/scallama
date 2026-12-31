package scallama.sampling

import scallama.tokenizer.{ResponseEvent, ResponseReader, SampledText, SpecialToken}
import scallama.tokenizer.templates.Mistral
import java.nio.charset.StandardCharsets.UTF_8

class MistralStrictSuite extends munit.FunSuite:
  private val template = Mistral(Mistral.Generation.V7)
  private val schema = ujson.read("""{"type":"object","properties":{"x":{"type":"string"}},"required":["x"]}""")
  private val tools = Map("f" -> JsonGrammar.compile(schema).fold(fail(_), identity))
  private val offered = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "f", "strict" -> true, "parameters" -> schema)))
  private val greedy = Sampler(SamplingParams.Greedy)

  // Every ASCII byte is a token, including the characters that spell a control.
  private object Vocab extends GrammarVocabulary:
    val controls = Map(128 -> "[TOOL_CALLS]", 129 -> "[ARGS]", 130 -> "</s>")
    val vocabSize = 128 + controls.size
    val stops = Set(130)
    def bytes(id: Int) = if isSpecial(id) then controls(id).getBytes(UTF_8) else Array(id.toByte)
    def isSpecial(id: Int) = controls.contains(id)
    def specialToken(text: String) = controls.find(_._2 == text).map(_._1)

  private def ordinary(text: String): Seq[Int] = text.map(_.toInt)
  private val open = Vocab.specialToken("[TOOL_CALLS]").get
  private val eos = Vocab.stops.head
  private val header = Seq(open, 'f'.toInt, Vocab.specialToken("[ARGS]").get)
  private val args = """{"x":"ok"}"""
  private val call = header ++ ordinary(args)

  private def automatic(multiple: Boolean = false) =
    ConstrainedSampler.automatic(Vocab, template, tools, thinking = false, multiple = multiple).get

  private def takes(s: ConstrainedSampler, id: Int): Boolean =
    val logits = Array.fill(Vocab.vocabSize)(-50f)
    logits(id) = 50f
    s.sample(logits, greedy) == id

  private def read(ids: Seq[Int], multiple: Boolean = false): Seq[ResponseEvent] =
    val plain = ResponseReader(template, false, offered, controls = Vocab.controls)
    val reader = if multiple then plain.parallel else plain.automatic
    ids.flatMap { id =>
      val text = String(Vocab.bytes(id), UTF_8)
      val specials = Option.when(Vocab.isSpecial(id))(SpecialToken(id, 0, text.length)).toVector
      reader.feed(SampledText(text, specials))
    } ++ reader.finish()

  test("a sampled call inside an ordinary imitation still needs its own required argument") {
    val prose = """[TOOL_CALLS]f[ARGS]{"x":""""
    val prefix = ordinary(prose) ++ header ++ ordinary("{")
    val s = automatic()
    val accepted = (prefix ++ ordinary("}\"}")).takeWhile(takes(s, _))
    val pieces = read(accepted)
    assertEquals(accepted.size, prefix.size, clues(s.closed, pieces))
    assertEquals(pieces.collect { case ResponseEvent.Content(text) => text }.mkString, prose)
    assertEquals(pieces.collect { case ResponseEvent.CallStart(name) => name }, Seq("f"))
    assertEquals(pieces.collect { case ResponseEvent.Arguments(text) => text }.mkString, "{")
    assertEquals(pieces.last, ResponseEvent.CallEnd(false))
  }

  test("an ordinary second opener cannot turn a constrained parallel call into prose") {
    val prefix = call ++ ordinary("\n")
    val ids = prefix ++ ordinary("[TOOL_CALLS]") ++ call.tail
    val s = automatic(multiple = true)
    val accepted = ids.takeWhile(takes(s, _))
    assertEquals(accepted.size, prefix.size, clues(read(accepted, multiple = true)))
    val pieces = read(ids, multiple = true)
    assertEquals(pieces.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true, false))
  }

  test("automatic calls reject a number and an early stop where a string is required") {
    for before <- Seq(Seq.empty[Int], call); id <- Seq('7'.toInt, eos) do
      val s = automatic(multiple = true)
      assert((before ++ header ++ ordinary("""{"x":""")).forall(takes(s, _)))
      assert(!takes(s, id), clues(before, id))
  }

  test("a single call closes before a second opener and admits EOS") {
    val s = automatic()
    assert(call.forall(takes(s, _)) && s.closed)
    assert(!takes(s, open))
    val done = automatic()
    assert(call.forall(takes(done, _)) && takes(done, eos))
    val pieces = read(call)
    assertEquals(pieces.collect { case ResponseEvent.Arguments(text) => text }.mkString, args)
    assertEquals(pieces.last, ResponseEvent.CallEnd(true))
  }

  test("a sampled second opener starts another strict call and EOS ends the pair") {
    val ids = call ++ ordinary("\n") ++ call
    val s = automatic(multiple = true)
    assert(ids.forall(takes(s, _)) && !s.closed && takes(s, eos))
    val pieces = read(ids, multiple = true)
    assertEquals(pieces.collect { case ResponseEvent.CallStart(name) => name }, Seq("f", "f"))
    assertEquals(pieces.collect { case ResponseEvent.Arguments(text) => text }.mkString, args + args)
    assertEquals(pieces.collect { case ResponseEvent.CallEnd(valid) => valid }, Seq(true, true))
  }
