package scallama

import scallama.Fixtures.ok
import scallama.model.ModelStore
import scallama.gguf.GgufFile
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, Message, ResponseEvent, ReasoningEffort, Role}
import scala.util.Using

/** Run explicitly with Test / runMain. Each record has sampled IDs taken from the sampler,
  * including channel controls. Decoding text and tokenizing it again can lose BPE boundaries.
  */
object GptOssComparison:
  def cases: Seq[(String, Prompt, Int)] =
    val chat = Prompt.Chat(Seq(Message(Role.System, "Answer briefly."), Message(Role.User, "What is 2 + 2? Reply with one number.")),
      reasoningEffort = Some(ReasoningEffort.Low))
    val lookup = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "lookup", "description" -> "Look up a city.",
      "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj("city" -> ujson.Obj("type" -> "string", "description" -> "City name.")))))
    val tool = Prompt.Chat(Seq(Message(Role.User, "Call lookup with city Bern.")), tools = Seq(lookup), reasoningEffort = Some(ReasoningEffort.Low))
    Seq(("capital", Prompt.Raw("The capital of France is"), 4),
      ("code", Prompt.Raw("def café(x):\n    return x + 42"), 4), ("arithmetic", chat, 48), ("tool", tool, 48))

  def main(args: Array[String]): Unit =
    val model = args.headOption.getOrElse("gpt-oss:20b")
    val device = Device.parse(sys.env.getOrElse("SCALLAMA_TEST_BACKEND", "cpu")).ok
    Using.resource(Engine.load(model, EngineOptions(device = device, contextSize = 256))) { engine =>
      val template = Using.resource(GgufFile.open(ModelStore.resolve(model).ok)) { file =>
        ChatTemplate.select(file[String]("general.architecture"), engine.tokenizer.specialToken(_).isDefined, ModelStore.chatTemplate(model, file))
      }
      val encoder = PromptEncoder(model, engine.tokenizer, template, None, None, false, 0)
      def tokenIds(p: Prompt) = encoder.encode(p).ok.inputs.map(_.fold(identity)((_, _) => throw AssertionError("unexpected media")))
      for (name, prompt, limit) <- cases if args.length < 2 || args.tail.contains(name) do
        val ids = tokenIds(prompt)
        val result = engine.complete(CompletionRequest(prompt, SamplingParams.Greedy, limit, logProbs = Some(3)))().ok
        require(ids.length == result.promptTokens)
        val sampled = result.logProbs.map(_.token)
        val data = ujson.Obj("model" -> model, "case" -> name, "prompt" -> engine.tokenizer.decode(ids), "prompt_ids" -> ujson.Arr.from(ids),
          "generated_ids" -> ujson.Arr.from(sampled),
          "token_bytes" -> ujson.Arr.from(result.logProbs.map(t => java.util.HexFormat.of().formatHex(t.bytes))),
          "top" -> ujson.Arr.from(result.logProbs.map(t => ujson.Arr.from(t.top.map(a => ujson.Arr(a.token, a.logProb))))), "text" -> result.text, "finish" -> result.finish.tag)
        result.stoppedBy.foreach(id => data("stop_id") = id)
        prompt match
          case c: Prompt.Chat =>
            val reader = engine.reader(c)
            val pieces = reader.replay(result)
            data("reasoning") = pieces.collect { case ResponseEvent.Reasoning(s) => s }.mkString
            data("answer") = pieces.collect { case ResponseEvent.Content(s) => s }.mkString
            data("calls") = ujson.Arr.from(pieces.collect { case ResponseEvent.Calls(calls) => calls }.flatten.map(c =>
              ujson.Obj("name" -> c.name, "arguments" -> c.arguments)))
          case _ => ()
        println(data.render())
    }
