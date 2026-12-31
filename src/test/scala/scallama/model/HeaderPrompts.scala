package scallama.model

import java.nio.file.Path
import scala.util.{Try, Using}
import scallama.{Prompt, PromptEncoder, Rejection, Vocabulary}
import scallama.gguf.GgufFile
import scallama.tokenizer.{ChatTemplate, Message, NemoChonkPromptSuite, Role, Tokenizer, ToolChoice}

/** Read the original headers, including the full vocabularies and templates.
  * This runs separately from the suites, which need only the compact directories.
  */
object HeaderPrompts:
  def main(args: Array[String]): Unit =
    val directory = Path.of(args.head)
    for model <- BigHeaders.models do
      BigHeaders.full(model, directory)(file => if model.id == "mixtral" then refused(file) else check(model.id, file))

  /** The conversion that lost the scores of its tokens and the marks of its chat format. */
  private def refused(file: GgufFile): Unit =
    require(Try(Tokenizer.fromGguf(file)).failed.toOption.exists(_.getMessage.contains("tokenizer.ggml.scores")), "mixtral was not refused")

  private def check(id: String, file: GgufFile): Unit =
    val family = file[String]("general.architecture")
    val tok = Tokenizer.fromGguf(file)
    val rows = file.tensor("token_embd.weight").rows
    if family == "nemochonk" || family == "nemotron_h_moe" then
      require(rows == tok.vocabSize)
      tok.requireByteFallback()
    else
      val config = ModelConfig.fromGguf(file)
      Vocabulary.checked(config, tok, rows)
      config.ngrams.foreach(n => require(n.videoToken == 248057))

    val source = file.get[String]("tokenizer.chat_template")
    val template = ChatTemplate.select(family, tok.specialToken(_).isDefined, source).map(_.writtenFor(tok))
    val encoder = PromptEncoder(id, tok, template, None, None, false, 0)
    val missing = template.toSeq.flatMap(_.stops).filter(tok.specialToken(_).isEmpty)
    require(template.isDefined && missing.isEmpty, s"$id has a missing template or stops $missing")
    val name = template.fold("unknown")(_.getClass.getSimpleName.stripSuffix("$"))
    val accent = tok.encode("e\u0301").toSeq
    def hello(thinking: Boolean): Seq[Int] =
      val chat = Prompt.Chat(Seq(Message(Role.User, "Hi")), thinking, reasoningEffort = None)
      val encoded = encoder.encode(chat).fold(reason => sys.error(reason.toString), identity)
      encoded.inputs.toSeq.map(_.fold(identity)((_, _) => sys.error("unexpected media")))
    val direct = hello(false)
    val thinking = hello(true)
    family match
      case "qwen4exp" =>
        require(encoder.stopTokens == Set(248046, 248044))
        val hi = Seq(248045, 846, 198, 12675, 248046, 198, 248045, 74455, 198, 248068)
        val xhigh = Seq(248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472,
          279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, 25605, 11, 321, 60445, 55404, 11, 27224, 11, 321,
          30246, 303, 279, 1534, 4087, 13, 248046, 198)
        require(direct == hi ++ Seq(271, 248069, 271) && thinking == xhigh ++ hi ++ Seq(198), s"$id differs from the publisher prompt")
        require(accent == Seq(933), s"$id does not normalize decomposed accents")
        def tool(name: String) = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))
        val request: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Hi")), false, Seq(tool("é")), ToolChoice.Function("é"))
        require(encoder.encode(request).isRight)
        val ambiguous = request.copy(tools = Seq(tool("e\u0301"), tool("é")), choice = ToolChoice.Function("e\u0301"))
        require(encoder.encode(ambiguous).left.exists {
          case Rejection.InvalidInput(reason) => reason.contains("NFC")
          case _ => false
        }, s"$id could call a different offered function after NFC")
      case "nemochonk" =>
        // The high-effort example in nemochonk/prompts.json.
        require(direct == Seq(1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 25415, 4))
        require(thinking == direct && encoder.stopTokens == Set(2))
        require(NemoChonkPromptSuite.examples.size == 10)
        for
          (example, entry) <- NemoChonkPromptSuite.examples
          (reasoning, encoded) <- NemoChonkPromptSuite.prompts(encoder, template.get, example, entry)
        do
          val label = s"$id $example (thinking=$reasoning)"
          require(tok.decode(encoded) == entry("text").str, s"$label differs from the NemoChonk reference text")
          require(encoded == entry("ids").arr.toVector.map(_.num.toInt), s"$label differs from the Tekken IDs")
      case _ if id == "q235" || id == "vl" =>
        require(direct == Seq(151644, 872, 198, 13048, 151645, 198, 151644, 77091, 198) && thinking == direct)
        require(encoder.stopTokens == Set(151645, 151643))
        val tool = ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "weather"))
        val chat: Prompt.Chat = Prompt.Chat(Seq(Message(Role.User, "Hi")), true, Seq(tool), ToolChoice.Required)
        require(!encoder.reasonsBeforeCall(chat))
      case _ if id == "large2b" => mistral(encoder, id, "v7")
      case _ if id == "mixiq" =>
        mistral(encoder, id, "v3")
        require(tok.bos.contains(1) && tok.specialToken("[INST]").contains(3) && tok.specialToken("[/INST]").contains(4))
        require(direct == Seq(1, 3, 16127, 4) && encoder.stopTokens == Set(2))
        val raw = encoder.encode(Prompt.Raw("ia")).fold(reason => sys.error(reason.toString), identity)
        require(raw.inputs.toSeq.map(_.fold(identity)((_, _) => sys.error("unexpected media"))) == Seq(1, 29473, 1283))
        require(tok.encode(" t").toSeq == Seq(29473, 1029))
        require(tok.specialToken("[control_8]").contains(10) && tok.specialToken("[control_749]").contains(751))
        require(file[Boolean]("tokenizer.ggml.add_bos_token") && file[Boolean]("tokenizer.ggml.add_space_prefix"))
      case _ => ()
    println(s"$id ${tok.vocabSize} $name missing=${missing.mkString(",")} accent=${accent.mkString(",")} Hi=${direct.mkString(",")} thinking=${thinking.length}")

  private def mistral(encoder: PromptEncoder, id: String, version: String): Unit =
    val reference = ujson.read(Using.resource(getClass.getResourceAsStream("/mistral/reference.json"))(_.readAllBytes()))
    val cases = reference(version).obj.toSeq
    require(cases.size == 17, s"$id expected 17 $version conversations, found ${cases.size}")
    val wrong = cases.flatMap { (name, entry) =>
      val messages = entry("messages").arr.toSeq.map { m =>
        val tag = m(0).str
        // A final assistant message asks the model to continue the answer.
        val role = if tag == "prefill" then Role.Assistant else Role.parse(tag).get
        Message(role, m(1).str)
      }
      val encoded = encoder.encode(Prompt.Chat(messages)).fold(reason => sys.error(s"$id $name $reason"), identity)
      val ids = encoded.inputs.toSeq.map(_.fold(identity)((_, _) => sys.error(s"$id $name unexpected media")))
      val wanted = entry("ids").arr.toSeq.map(_.num.toInt)
      Option.when(ids != wanted) {
        val at = ids.iterator.zip(wanted.iterator).takeWhile((a, b) => a == b).length
        def token(tokens: Seq[Int]): String = tokens.lift(at).fold("end")(_.toString)
        s"$id $version $name differs at token $at, got ${token(ids)}, expected ${token(wanted)}"
      }
    }
    require(wrong.isEmpty, wrong.mkString("\n"))
