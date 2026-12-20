package scallama.sampling

import scallama.tokenizer.ChatTemplate
import java.nio.charset.StandardCharsets.UTF_8

class HeldToolNameSuite extends munit.FunSuite:
  private def bytes(s: String) = s.getBytes(UTF_8)
  private def step(state: OutputState, parts: String*) =
    parts.foldLeft(Option(state))((at, part) => at.flatMap(_.step(bytes(part))))

  test("a name that was not offered cannot be produced") {
    val coderTools = Map("weather" -> CoderToolGrammar.loose(ujson.Obj()), "time" -> CoderToolGrammar.loose(ujson.Obj()))
    val coderState = CoderToolGrammar.start(coderTools, None, required = true)
    for name <- Seq("weather", "time") do assert(step(coderState, name, ">\n").isDefined, name)
    for name <- Seq("wether", "weatherx", "unknown") do assertEquals(step(coderState, name, ">\n"), None, name)

    val qwenTools = Map("weather" -> JsonGrammar.anyObject, "time" -> JsonGrammar.anyObject)
    val qwenState = AutoToolGrammar(ChatTemplate.Qwen3, qwenTools, thinking = false, required = true)
      .getOrElse(fail("Qwen3 holds a required name"))
    for name <- Seq("weather", "time") do assert(step(qwenState, name, "\"").isDefined, s"qwen $name")
    for name <- Seq("wether", "weatherx", "unknown") do assertEquals(step(qwenState, name, "\""), None, s"qwen $name")

    val gemmaTools = Map("weather" -> GemmaToolGrammar.loose(ujson.Obj()), "time" -> GemmaToolGrammar.loose(ujson.Obj()))
    val gemmaState = GemmaToolGrammar.required(gemmaTools)
    for name <- Seq("weather", "time") do assert(step(gemmaState, name, "{").isDefined, name)
    for name <- Seq("wether", "weatherx", "other") do assertEquals(step(gemmaState, name, "{"), None, name)
  }

  test("Harmony analysis and arguments cannot switch to a final frame") {
    val words = Vector("thought", "<|end|>", "<|return|>", "<|end|>", "<|start|>", "final", "function", "<|call|>")
    val vocab = new GrammarVocabulary:
      def vocabSize = words.size
      val stops = Set(2, 7)
      def bytes(id: Int) = words(id).getBytes(UTF_8)
      def isSpecial(id: Int) = Set(1, 2, 4, 7)(id)
      def specialToken(text: String) = words.indices.find(i => isSpecial(i) && words(i) == text)
    val arguments = ConstrainedSampler.harmonyArguments(Set(1, 2, 4))
    val call = ConstrainedSampler.afterThought(vocab, "<|end|>", true, Seq(Array(4, 6)), Some(arguments))
    val greedy = Sampler(SamplingParams.Greedy)
    def choose(want: Int, otherwise: Int) =
      val scores = Array.fill(words.size)(0f)
      scores(otherwise) = 1f
      scores(want) = 2f
      call.sample(scores, greedy)
    assertEquals(choose(2, 0), 0)
    assertEquals(choose(3, 0), 3) // ordinary bytes spelling the end remain reasoning
    assertEquals(choose(4, 0), 0)
    assertEquals(choose(1, 0), 1)
    assertEquals(choose(5, 0), 4)
    assertEquals(choose(5, 0), 6)
    assertEquals(choose(4, 0), 0)
    assertEquals(choose(2, 7), 7)
  }
