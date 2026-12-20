package scallama.tokenizer.templates

import scallama.tokenizer.*

/** The turns of Gemma 2 and 3: `user` and `model`, each closed by `<end_of_turn>`. There is
  * no system turn (instructions open a user turn), no reasoning and no tool syntax.
  */
sealed class GemmaTurns extends HistoryTemplate:
  val stops: Seq[String] = Seq("<end_of_turn>", "<eos>")

  override protected def renderTurns(history: RenderHistory, thinking: Boolean, tools: Seq[ujson.Value], stableHistory: Boolean): PromptText =
    val sb = PromptBuilder()
    Turns.userTurns(history.messages.map(_.asSystem), Nil)(m => m.body(if m.role == Role.System then m.content else m.content.trim)) { (role, content) =>
      sb ++= (if role == Role.Assistant then "<start_of_turn>model\n" else "<start_of_turn>user\n")
      sb.add(content)
      sb ++= "<end_of_turn>\n"
    }
    sb ++= "<start_of_turn>model\n"
    sb.text

/** Gemma 3, which also takes images. */
object Gemma3 extends GemmaTurns:
  override val imageMarkers: Option[Markers[String]] = Some(Markers("<start_of_image>", "<end_of_image>"))
  // As the model's own preprocessing writes an image.
  override val imageSurround: Markers[String] = Markers("\n\n", "\n\n")

/** Gemma 2: text alone. The template in its files refuses a system message and trims every
  * text, and Google's advice for the family is to give instructions in the first user turn,
  * which is what is done here as for Gemma 3: the roles then take turns as they did in
  * training. Where there is no user turn to open (a request of system messages alone, or a
  * history that begins with an answer), the system text is a user turn of its own, so that
  * no instruction is lost or put into the model's mouth. Ollama's templates differ by tag:
  * that of `gemma2:2b` writes a system message as a user turn of its own, trims nothing and
  * leaves a history that ends in an answer open; that of `gemma2:9b` and `gemma2:27b` puts
  * the system text into the user turn with a space. For a conversation of user and assistant
  * messages without blanks around them the prompt is the same as with either, token for token.
  */
object Gemma2 extends GemmaTurns
