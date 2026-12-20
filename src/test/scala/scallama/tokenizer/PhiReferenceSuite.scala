package scallama.tokenizer

import scala.util.Using
import scallama.{Fixtures, Prompt, PromptEncoder}
import scallama.gguf.GgufFile
import scallama.model.ModelConfig

/** Phi against Microsoft's own tokenizers and chat templates: the token ids of a conversation
  * are those the checkpoint's tokenizer gives for its template's text
  * (`src/test/resources/phi/reference.json`, written by `tools/measure/phi_reference.py`).
  * The checkpoints differ in their marks, in whether there is a system turn, and in which
  * blanks around a mark the tokenizer takes away.
  */
class PhiReferenceSuite extends munit.FunSuite:
  import Fixtures.ok

  private lazy val reference = ujson.read(Using.resource(getClass.getResourceAsStream("/phi/reference.json"))(_.readAllBytes()))

  private def role(tag: String): Role = tag match
    case "system"    => Role.System
    case "assistant" => Role.Assistant
    case _           => Role.User

  private def history(entry: ujson.Value): Seq[Message] = entry("messages").arr.toSeq.map(m => Message(role(m(0).str), m(1).str))

  /** Conversations the engine writes otherwise than the template, on purpose.
    *  - A mark that a caller wrote is text here and a control token there.
    *  - Phi 3 Medium's template leaves a system message out; the engine keeps it, in the
    *    first user turn.
    *  - A conversation without a user turn, and one whose system message comes late, is
    *    written by the templates as it stands and reordered or refused by the engine.
    */
  private def apart(checkpoint: String, name: String, messages: Seq[Message]): Boolean =
    name == "marks-as-text" || name == "system-only" || name == "late-system" ||
      (checkpoint == "phi3-medium" && messages.exists(_.role == Role.System))

  for (model, checkpoint) <- Seq("phi3:mini" -> "phi3-mini", "phi3:medium" -> "phi3-medium", "phi4-mini:latest" -> "phi4-mini", "phi4:latest" -> "phi4") do
    test(s"$model writes a conversation as Microsoft's tokenizer and template do"):
      val file = PromptParityCases.path(model)
      assume(file.nonEmpty, s"$model is unavailable")
      val (tok, template) = Using.resource(GgufFile.open(file.get)) { gguf =>
        val tok = Tokenizer.fromGguf(gguf)
        (tok, ChatTemplate.select(ModelConfig.fromGguf(gguf).architecture.id, tok.specialToken(_).isDefined, gguf.get[String]("tokenizer.chat_template")))
      }
      assert(template.isDefined, s"no chat format found for $model")
      val encoder = PromptEncoder(model, tok, template, None, None, false, 0)
      val cases   = reference(checkpoint)("cases").obj.toSeq.filter((name, entry) => entry.obj.contains("ids") && !apart(checkpoint, name, history(entry)))
      val wrong = for
        (name, entry) <- cases
        ids    = encoder.encode(Prompt.Chat(history(entry))).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row"))).toList
        wanted = entry("ids").arr.toSeq.map(_.num.toInt).toList
        if ids != wanted
      yield
        val at = ids.zip(wanted).indexWhere(_ != _) match
          case -1 => Math.min(ids.length, wanted.length)
          case i  => i
        s"$name: differs at token $at of ${wanted.length}: ${tok.decode(ids.slice(at, at + 6))} | wanted ${tok.decode(wanted.slice(at, at + 6))}\n    reference: ${entry("text").str}"
      assert(cases.length >= 8, s"only ${cases.length} conversations compared")
      assert(wrong.isEmpty, wrong.mkString(s"\n${wrong.length} of ${cases.length} conversations differ:\n", "\n", "\n"))

  // No file of Phi 3 Medium is here: its text is held to the template's, with what the
  // tokenizer takes away after a mark taken out of the template's text.
  test("Phi 3 Medium writes every conversation without a system message as its template's text reads"):
    val wrong = for
      (name, entry) <- reference("phi3-medium")("cases").obj.toSeq
      messages = history(entry)
      if entry.obj.contains("text") && !apart("phi3-medium", name, messages)
      wanted   = entry("text").str.replaceAll("""(<\|[a-z]+\|>)\s+""", "$1")
      rendered = ChatTemplate.Turns.PhiMedium.render(messages, thinking = false)
      if rendered != wanted
    yield s"$name: $rendered | wanted $wanted"
    assert(wrong.isEmpty, wrong.mkString("\n", "\n", "\n"))
    assertEquals(ChatTemplate.Turns.phi(Some(reference("phi3-medium")("template").str)), ChatTemplate.Turns.PhiMedium)
    assertEquals(ChatTemplate.Turns.phi(Some(reference("phi3-mini")("template").str)), ChatTemplate.Turns.Phi)
    assertEquals(ChatTemplate.Turns.phi(Some(reference("phi4-mini")("template").str)), ChatTemplate.Turns.Phi)

  test("G32-002 Phi 3 Medium keeps instructions when no user turn immediately follows"):
    val instruction = Message(Role.System, "Use metric units.")
    val turns = Seq(instruction, Message(Role.Assistant, "It is two metres."), Message(Role.User, "How far is it?"))
    for messages <- Seq(turns, Seq(instruction)) do
      val prompt = ChatTemplate.Turns.PhiMedium.render(messages, thinking = false)
      assert(prompt.contains("<|user|>Use metric units."), prompt)

  test("G32-015 Phi 3 Mini keeps a late instruction in a system turn"):
    val entry = reference("phi3-mini")("cases")("late-system")
    val expected = entry("text").str.replaceAll("""(<\|[a-z]+\|>)\s+""", "$1")
    assertEquals(ChatTemplate.Turns.Phi.render(history(entry), thinking = false), expected)
