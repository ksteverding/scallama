package scallama.tokenizer

import scala.util.Using
import scallama.{Fixtures, Prompt, PromptEncoder}
import scallama.gguf.GgufFile
import scallama.model.ModelConfig

/** Mistral's instruct models against Mistral's own tokenizer library: the token ids of a
  * conversation are those `mistral-common` 1.13.1 gives with the tokenizer of the model's
  * generation (`src/test/resources/mistral/reference.json`, written by
  * `tools/measure/mistral_reference.py`). The generations differ in what the tags are (text or
  * control tokens), where a system text goes, and who writes the spaces.
  */
class MistralReferenceSuite extends munit.FunSuite:
  import Fixtures.ok

  private lazy val reference = ujson.read(Using.resource(getClass.getResourceAsStream("/mistral/reference.json"))(_.readAllBytes()))

  // "prefill" is the library's last assistant message to be continued (prefix = True).
  private def role(tag: String): Role = tag match
    case "system"                => Role.System
    case "assistant" | "prefill" => Role.Assistant
    case _                       => Role.User

  private def history(entry: ujson.Value): Seq[Message] = entry("messages").arr.toSeq.map(m => Message(role(m(0).str), m(1).str))

  // A model here, the generation of its tokenizer, and whether the file has the vocabulary the
  // reference was written with (so that the ids themselves can be compared).
  for (model, generation) <- Seq("mistral:7b-instruct-v0.2-q4_K_M" -> "v1", "mistral:7b" -> "v3", "mistral-nemo" -> "v3-tekken") do
    test(s"$model writes a conversation as Mistral's tokenizer of generation $generation does"):
      val file = PromptParityCases.path(model)
      assume(file.nonEmpty, s"$model is unavailable")
      val (tok, template) = Using.resource(GgufFile.open(file.get)) { gguf =>
        val tok = Tokenizer.fromGguf(gguf)
        (tok, ChatTemplate.select(ModelConfig.fromGguf(gguf).architecture.id, tok.specialToken(_).isDefined, gguf.get[String]("tokenizer.chat_template")))
      }
      assert(template.isDefined, s"no chat format found for $model")
      val encoder = PromptEncoder(model, tok, template, None, None, false, 0)
      val wrong = for
        (name, entry) <- reference(generation).obj.toSeq
        if entry.obj.contains("ids")
        ids     = encoder.encode(Prompt.Chat(history(entry))).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row"))).toList
        wanted  = entry("ids").arr.toSeq.map(_.num.toInt).toList
        if ids != wanted
      yield
        val at = ids.zip(wanted).indexWhere(_ != _) match
          case -1 => Math.min(ids.length, wanted.length)
          case i  => i
        s"$name: differs at token $at of ${wanted.length}: ${tok.decode(ids.slice(at, at + 6))} | wanted ${tok.decode(wanted.slice(at, at + 6))}\n    reference: ${entry("text").str}"
      assert(wrong.isEmpty, wrong.mkString(s"\n${wrong.length} of ${reference(generation).obj.size} conversations differ:\n", "\n", "\n"))

  // No model of the generation with a system block is here: its text is held to the library's
  // (the tokenizer of Mistral Large 2411), the spaces of SentencePiece taken out of both.
  test("the generation with a system block writes every conversation as the library's text reads"):
    val seventh = templates.Mistral(templates.Mistral.Generation.V7)
    val wrong = for
      (name, entry) <- reference("v7").obj.toSeq
      if entry.obj.contains("text")
      wanted   = entry("text").str.stripPrefix("<s>").replace("<0x0A>", "\n").replace("▁", " ")
      rendered = seventh.render(history(entry), thinking = false)
      // SentencePiece puts a space in front of a text behind a control token; the template
      // writes none, so one is taken out of the library's text there. A tag that a caller
      // wrote cannot be told from a control in a text, so that history is held by its ids in
      // the other generations only.
      if name != "tags-as-text" && rendered != wanted.replaceAll("(\\[/?[A-Z_]+\\]|</s>) ", "$1")
    yield s"$name: $rendered | wanted $wanted"
    assert(wrong.isEmpty, wrong.mkString("\n", "\n", "\n"))

  test("a history with tool calls is refused, and so is an earlier answer without text"):
    val third = templates.Mistral(templates.Mistral.Generation.V3)
    val user  = Message(Role.User, "Hi")
    assert(third.unfit(Seq(user, Message(Role.Tool, "4")), Nil).exists(_.contains("tool")))
    assert(third.unfit(Seq(user), Seq(ujson.Obj("name" -> "f"))).isDefined)
    assert(third.unfit(Seq(user, Message(Role.Assistant, ""), user), Nil).isDefined)
    assertEquals(third.unfit(Seq(user, Message(Role.Assistant, "")), Nil), None) // an answer to begin
