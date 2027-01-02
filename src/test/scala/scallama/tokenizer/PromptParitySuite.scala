package scallama.tokenizer

import java.util.zip.GZIPInputStream
import scala.io.Source
import scala.util.Using
import scallama.{FinishReason, Prompt, PromptEncoder}
import scallama.audio.Lfm3Voice

/** Token IDs from main (84ff48ebefd), recorded before editing the encoder. Each distinct
  * sequence is stored once, followed by the model/format/history keys that produced it.
  * For a listed exception the additional row was made on main by applying only the literal
  * edits or literal tag encoding in exceptions.json, using main's tokenizer.
  */
class PromptParitySuite extends munit.FunSuite:
  import PromptParityCases.*

  private def rows(file: String): Map[String, Array[Int]] =
    val resource = getClass.getResourceAsStream(s"/prompt-parity/$file-ids.tsv.gz")
    Using.resource(Source.fromInputStream(new GZIPInputStream(resource), "UTF-8")) { lines =>
      lines.getLines().flatMap { line =>
        val cols = line.split("\t")
        val ids = cols.head.split(" ").map(_.toInt)
        cols.tail.map(_ -> ids)
      }.toMap
    }

  // Gemma 2's rows are from 5dc2255, the last revision with the family that encoded one string.
  private lazy val recorded = rows("main") ++ rows(Later)

  private lazy val exceptions =
    val json = Using.resource(Source.fromResource("prompt-parity/exceptions.json"))(s => ujson.read(s.mkString))
    (for item <- json.arr; format <- item("formats").arr; history <- item("histories").arr yield
      (format.str, history.str) -> item).toMap

  for model <- models do test(s"$model preserves main's saved-prompt and prefix-cache keys by matching the entire input ID sequence") {
    val file = path(model)
    assume(file.nonEmpty, s"$model is unavailable")
    val tok = tokenizer(file.get)
    for (family, template) <- formats if !Renewed(family); history <- histories do
      val key = s"$model/$family/${history.name}"
      val baseline = recorded(key)
      val rendered = exceptions.get(family -> history.name).filter { item =>
        item.obj.get("literalTags").forall(_.arr.exists(tag => tok.specialToken(tag.str).exists(baseline.contains)))
      }.fold(baseline) { item =>
        val id = item("id").str
        val intended = recorded(s"$key/$id")
        assert(!intended.sameElements(baseline), s"redundant exception $key/$id")
        intended
      }
      // D1 Omni reserves the word "python". These three inputs deliberately spell a control
      // in caller data on this one vocabulary. The same inputs are ordinary on the other 23.
      val literal = tok.specialToken("python").filter(_ => history.name.startsWith("python-")).fold(rendered) { id =>
        literalPython(rendered, id, family, tok)
      }
      val dated = if template == ChatTemplate.Llama3 then new templates.Llama3Format(() => day) else template
      // Forced turns of always-reasoning families now open analysis, including after an assistant prefill.
      val expected = if history.choice == ToolChoice.Auto then literal else template match
        case _: templates.Harmony | ChatTemplate.Qwen3Thinking =>
          val name = history.choice match
            case ToolChoice.Function(n) => Some(n)
            case _                      => None
          val call = template.toolSyntax.get.openingParts(name, history.tools)
          val (turn, before, after) = template match
            case _: templates.Harmony => ("<|start|>assistant", "", "<|channel|>analysis<|message|>")
            case _ => ("<|im_start|>assistant\n", "<think>\n\n</think>\n\n", "<think>\n")
          // Replace only the old call suffix in the recorded IDs. Include the turn opening
          // on both sides so a token merging across the edit is replaced along with it.
          val old = tok.encode(PromptText.template(turn + before) ++ call)
          val next = tok.encode(turn + after)
          val common = old.lazyZip(next).takeWhile(_ == _).size
          val suffix = old.drop(common)
          assert(literal.endsWith(suffix), s"$key: recorded call suffix")
          literal.dropRight(suffix.length) ++ next.drop(common)
        case _ => literal
      // Replay the original request. For formats that gained vision later, the recorded
      // "image" history contained only text. Negative IDs identify actual image rows.
      val got = ids(dated, if Trimmed(family) then history.trimmed else history, tok, includeImage = baseline.exists(_ < 0))
      val prefix = expected.lazyZip(got).takeWhile(_ == _).size
      assert(got.sameElements(expected), s"$key at $prefix: expected ${expected.slice(prefix, prefix + 8).toList}, got ${got.slice(prefix, prefix + 8).toList}")
    def readOut(text: String, voice: String, lang: String) =
      val encoder = PromptEncoder(model, tok, None, None, None, false, 0)
      encoder.encodeText(Lfm3Voice.readOutPrompt(text, voice, lang)).inputs.map(_.fold(identity)((_, _) => fail("unexpected media row")))
    def embed(text: String) = scallama.EmbeddingRequests.tokens(tok, Seq(text), 512, 512, truncate = false).toOption.get.head
    for (name, values) <- OtherPromptParity.rows(model, tok, embed, readOut) do
      assertEquals(values.toList, recorded(s"$model/other/$name").toList, name)
  }

  // Start with the recorded IDs. Keep every structural ID, including the printed Python
  // manual heading and Llama's ipython role. Re-encode only the intervening runs that
  // contained a caller-supplied python. This also checks BPE merges on either side of it.
  private def literalPython(ids: Array[Int], python: Int, family: String, tok: Tokenizer): Array[Int] =
    val words = scala.collection.mutable.ArrayBuffer.empty[Int]
    val out = Array.newBuilder[Int]
    def flush(): Unit =
      if words.contains(python) then out ++= tok.encode(tok.decode(words), parseSpecial = false)
      else out ++= words
      words.clear()
    ids.foreach { id =>
      val structural = id == python && (family match
        case "harmony-ollama" => tok.decode(words).endsWith("## ")
        case "llama3" => tok.decode(words).endsWith("i")
        case _ => false)
      if tok.isSpecial(id) && (id != python || structural) then
        flush()
        out += id
      else words += id
    }
    flush()
    out.result()

  test("all other formats preserve main's cut-off events for streaming and buffered tools at both limits") {
    val expected = Seq("main", Later).flatMap(file => Using.resource(Source.fromResource(s"prompt-parity/$file-finishes.tsv"))(_.getLines().toVector)).toVector
    for reason <- Seq(FinishReason.Length, FinishReason.Context, FinishReason.Stop) do
      val actual = for (name, f) <- formats if !name.startsWith("harmony"); (key, value) <- FinishParity.rows(f, _.finish(reason)) yield
        s"$name\t$key\t$value"
      assertEquals(actual, expected)
  }

  // Past turns stay bare as in the GGUF chat template. The new turn is bare where the model is to
  // think (it opens the block itself) and an empty closed block where it is not, as Ollama renders
  // `think: false`: left bare, the model reasoned unasked and spent a short answer's tokens there.
  private val spoken =
    val question = "What is the capital of France? Answer in one short sentence."
    val user = Message(Role.User, question)
    val first = s"<|im_start|>user\n$question<|im_end|>\n<|im_start|>assistant\n"
    val past = Seq(user, Message(Role.Assistant, "Paris.", reasoning = Some("Recall the city.")), Message(Role.User, "And Italy?"))
    val second = first + "Paris.<|im_end|>\n<|im_start|>user\nAnd Italy?<|im_end|>\n<|im_start|>assistant\n"
    for thinking <- Seq(false, true); (turns, reference) <- Seq(Seq(user) -> first, past -> second) yield
      (thinking, turns, if thinking then reference else reference + "<think></think>")

  test("LFM3-Audio keeps past turns bare and closes an empty reasoning block where it is not to think") {
    for (thinking, turns, expected) <- spoken do
      assertEquals(templates.ReasonedChatMl.Lfm3Audio.render(turns, thinking = thinking).stripPrefix("<|startoftext|>"), expected, s"thinking $thinking")
  }

  test("the template that LFM3-Audio's file selects gives the tokens of that text") {
    val model = "lfm3-audio:2b"
    val file = path(model)
    assume(file.nonEmpty, s"$model is unavailable")
    Using.resource(scallama.gguf.GgufFile.open(file.get)) { gguf =>
      val tok = Tokenizer.fromGguf(gguf)
      val format = ChatTemplate.select(gguf[String]("general.architecture"), tok.specialToken(_).isDefined, gguf.get[String]("tokenizer.chat_template")).get
      for (thinking, turns, expected) <- spoken do
        assertEquals(ids(format, History("audio", turns, thinking = thinking), tok).toList, tok.encode("<|startoftext|>" + expected).toList, s"thinking $thinking")
    }
  }

  test("G32-001 Gemma 3 keeps leading instructions outside the model turn") {
    val instruction = Message(Role.System, "Use metric units.")
    val answer = Message(Role.Assistant, "It is two metres.")
    val question = Message(Role.User, "How far is it?")
    val assistantFirst = ChatTemplate.Gemma3.render(Seq(instruction, answer, question), thinking = false)
    assert(assistantFirst.startsWith("<start_of_turn>user\nUse metric units.<end_of_turn>\n<start_of_turn>model\nIt is two metres."), assistantFirst)
    val systemOnly = ChatTemplate.Gemma3.render(Seq(instruction), thinking = false)
    assert(systemOnly.startsWith("<start_of_turn>user\nUse metric units.<end_of_turn>"), systemOnly)
  }

  test("G32-003 non-reasoning histories preserve a quoted closing think tag") {
    val answer = "The tag </think> ends the block."
    val turns = Seq(Message(Role.User, "What does the tag do?"), Message(Role.Assistant, answer), Message(Role.User, "Give an example."))
    val cases = Seq("gemma3:4b" -> ChatTemplate.Gemma3, "phi3:mini" -> ChatTemplate.Turns.Phi)
    val rendered = cases.map { (model, format) =>
      val file = path(model)
      assume(file.nonEmpty, s"$model is unavailable")
      val tok = tokenizer(file.get)
      model -> tok.decode(ids(format, History("quoted-think", turns), tok))
    }
    val truncated = rendered.filterNot(_._2.contains(answer))
    assertEquals(truncated, Nil)
  }

  test("G32-004 Gemma 4 retains reasoning after the last user without a tool call") {
    val turns = Seq(Message(Role.User, "How long is it?"), Message(Role.Assistant, "Two metres.", reasoning = Some("Convert centimetres.")))
    val prompt = ChatTemplate.Gemma4.render(turns, thinking = true)
    assert(prompt.contains("<|turn>model\n<|channel>thought\nConvert centimetres.\n<channel|>Two metres.<turn|>"), prompt)
  }

  test("G32-011 Gemma 4 does not silently drop an orphan tool result") {
    val format = ChatTemplate.Gemma4
    val result = "The flight was cancelled."
    val turns = Seq(Message(Role.User, "Check the flight."), Message(Role.Tool, result))
    assert(format.unfit(turns, Nil).isDefined || format.render(turns, thinking = false).contains(result))
  }

  test("G32-012 Gemma 4 resumes in the thought channel after a tool result") {
    import scallama.Fixtures.ok
    val model = "gemma4:e2b"
    val file = path(model)
    assume(file.nonEmpty, s"$model is unavailable")
    val tok = tokenizer(file.get)
    val encoder = PromptEncoder(model, tok, Some(ChatTemplate.Gemma4), None, None, false, 0)
    val turns = Seq(Message(Role.User, "Where is Bern?"),
      Message(Role.Assistant, "", Seq(ToolCall("lookup", ujson.Obj("city" -> "Bern")))), Message(Role.Tool, "Switzerland."))
    val request: Prompt.Chat = Prompt.Chat(turns, thinking = true, tools = Seq(lookup))
    val prompt = tok.decode(encoder.encode(request).ok.inputs.map(_.fold(identity)((_, _) => fail("unexpected media row"))))
    assert(prompt.endsWith("<tool_response|><|channel>thought\n"), prompt)
    val reader = encoder.reader(request)
    val pieces = reader.feed("Use the lookup result.<channel|>Switzerland.") ++ reader.finish()
    assertEquals(pieces, Seq(ResponseEvent.Reasoning("Use the lookup result."), ResponseEvent.Content("Switzerland.")))
  }
