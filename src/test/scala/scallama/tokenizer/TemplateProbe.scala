package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import scala.io.Source
import scala.util.Using
import scallama.{Prompt, PromptEncoder, StrictToolFormat}
import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scallama.server.RequestParser
import scallama.tokenizer.templates.Lfm2MoeTemplate

/** Turns chat requests into prompts as the server does, for `tools/measure/template_check.py`.
  *
  * Each argument is a model of the store, or a JSON file with the `architecture`, `template`, `bos`,
  * `eos` and `specials` of one: further special tokens that its template does not name.
  * The program first writes one line about each of them (its `problem` if it cannot be used), then
  * answers each line of its input.
  * All lines are JSON.
  */
object TemplateProbe:
  private final class Format(name: String, architecture: String, source: String, format: ChatTemplate, tokenizer: Option[Tokenizer], marks: Map[String, String]):
    private val parser = RequestParser(name, format.toolSyntax.isDefined, false, false, toolFormat = StrictToolFormat.from(format),
      thinksUnasked = format.thinksUnasked, reasonsBeforeJson = format.reasonsBeforeJson,
      defaultEffort = format.defaultEffort.orElse(Some(ReasoningEffort.Medium)))
    private val encoder = tokenizer.map(PromptEncoder(name, _, Some(format), None, None, stableHistory = false, videoRoom = 0))
    private val inline = Seq("<think>", "</think>", "<|channel>", "<channel|>").filter(mark => tokenizer.exists(_.containsControl(mark)))

    def described: ujson.Value = ujson.Obj("name" -> name, "architecture" -> architecture, "format" -> format.toString, "template" -> source,
      "bos" -> marks.getOrElse("bos", ""), "eos" -> marks.getOrElse("eos", ""))

    def answer(request: String, expected: Option[String]): ujson.Value =
      parser.parse(request.getBytes(UTF_8), chat = true).map(_.request.prompt) match
        case Left(refusal)               => ujson.Obj("refused" -> refusal.toString)
        case Right(chat: Prompt.Chat)    => format.unfit(chat.messages, chat.tools).fold(written(chat, expected))(reason => ujson.Obj("refused" -> reason))
        case Right(raw)                  => ujson.Obj("refused" -> raw.toString)

    private def written(chat: Prompt.Chat, expected: Option[String]): ujson.Value =
      val thinking = chat.thinking || !format.statesEffort && format.alwaysThinks
      val text = format.withEffort(chat.reasoningEffort)
        .renderHistory(RenderHistory(chat.messages, inline), thinking, chat.tools, stable = false, PromptText.empty, automatic = false).text
      val shown = ujson.Obj("text" -> text)
      for prompts <- encoder; words <- tokenizer; theirs <- expected do
        val own = prompts.encode(chat).fold(_ => Seq.empty, _.inputs.toSeq.map(_.fold(identity)((_, _) => -1)))
        val published = words.encode(PromptText.template(theirs)).toSeq
        val begun = if words.bos.exists(published.headOption.contains) then published else words.bos.toSeq ++ published
        if own != begun then
          val at = own.zip(begun).takeWhile(_ == _).size
          def near(ids: Seq[Int]) = ujson.Arr.from(ids.slice(at - 2, at + 4).map(id => words.decode(Seq(id))))
          shown("ids") = ujson.Obj("own" -> near(own), "published" -> near(begun))
      shown

  private def open(argument: String): Either[String, Format] = argument match
    case file if file.endsWith(".json") =>
      val model = ujson.read(Files.readString(Path.of(file)))
      val (architecture, text) = (model("architecture").str, model("template").str)
      val marks = Seq("bos", "eos").flatMap(mark => model(mark).strOpt.map(mark -> _)).toMap
      val specials = marks.values.toSet ++ model.obj.get("specials").toSeq.flatMap(_.arr.map(_.str))
      val format = ChatTemplate.select(architecture, mark => text.contains(mark) || specials(mark), Some(text), Seq(file))
      format.toRight("no known format").map(Format(Path.of(file).getFileName.toString, architecture, text, _, None, marks))
    case model =>
      ModelStore.resolve(model).flatMap(path => Using.resource(GgufFile.open(path)) { gguf =>
        val tokenizer = Tokenizer.fromGguf(gguf)
        val source = ModelStore.chatTemplate(model, gguf)
        val architecture = gguf[String]("general.architecture")
        val format = ChatTemplate.select(architecture, tokenizer.specialToken(_).isDefined, source, Lfm2MoeTemplate.labels(gguf))
        val marks = Seq("bos", "eos").flatMap(mark => gguf.get[Int](s"tokenizer.ggml.${mark}_token_id").map(id => mark -> tokenizer.decode(Seq(id)))).toMap
        format.toRight("no known format").map(Format(model, architecture, source.getOrElse(""), _, Some(tokenizer), marks))
      })

  private def say(value: ujson.Value): Unit =
    println(ujson.write(value))
    Console.flush()

  def main(args: Array[String]): Unit =
    val formats = args.toVector.map(open)
    for (name, format) <- args.zip(formats) do say(format.fold(problem => ujson.Obj("name" -> name, "problem" -> problem), _.described))
    Source.stdin.getLines().foreach { line =>
      val asked = ujson.read(line)
      formats(asked("format").num.toInt).foreach(format => say(format.answer(asked("request").str, asked.obj.get("expected").map(_.str))))
    }
