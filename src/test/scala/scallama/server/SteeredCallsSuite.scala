package scallama.server

import java.nio.charset.StandardCharsets.UTF_8
import scala.collection.mutable
import scala.util.{Failure, Success, Try}
import scallama.{MadeUpGguf, Prompt, PromptEncoder, RequestConstraints, StrictToolFormat}
import scallama.MadeUpGguf.Meta
import scallama.properties.Draw
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, Sampler, SamplingParams}
import scallama.tokenizer.{CallRoundTripSuite, ChatTemplate, Message, Role, Tokenizer, ToolCall}

/** What a template writes for calls in a history is what its model learned to write, so the grammar that steers the model
  * has to allow it, token by token, whether a call is offered, demanded or named.
  */
class SteeredCallsSuite extends munit.FunSuite:
  import SteeredCallsSuite.*
  private val Cases = 40

  for (name, template) <- CallRoundTripSuite.Templates do
    test(s"the grammar allows the calls that the template writes: $name") {
      val seen = mutable.Map.empty[String, Int].withDefaultValue(0)
      val wrong = (1 to Cases).flatMap { number =>
        val draw   = Draw(number * 7919L + name.hashCode)
        val choice = Choice.fromOrdinal(number % Choice.values.length)
        val calls  = Vector.fill(if choice == Choice.Named || draw.chance(60) then 1 else 2)(CallRoundTripSuite.drawn(draw)).map(call => allowed(CallRoundTripSuite.sayable(template, call)))
        // An aside in a frame of its own may come before a call that is not named, any other text only where the call may stay out.
        val said   = if draw.chance(60) then "" else "I will look."
        val before = if template.hasCommentary then Message(Role.Assistant, "", commentary = Option.when(said.nonEmpty && choice != Choice.Named)(said))
          else Message(Role.Assistant, if choice == Choice.Auto then said else "")
        val strict = draw.chance(70)
        val parallel = Option.when(calls.size > 1 || draw.chance(50))(calls.size > 1)
        val schema = choice == Choice.Auto && before.content.isEmpty && draw.chance(50)
        Try(refused(template, choice, calls, before, strict, schema, parallel)) match
          case Success(Right(why)) => seen("steered") += 1; why.map(w => s"case $number, $choice, ${if strict then "strict, " else ""}${if schema then "an answer by a schema, " else ""}$before, $calls:\n  $w")
          case Success(Left(why))  => seen(why) += 1; None
          case Failure(e)          => Some(s"case $number, $choice, $calls:\n  raised $e at ${e.getStackTrace.find(_.getClassName.startsWith("scallama")).orNull}")
      }
      // There is no grammar for the calls of Flint, which refuses strict tools by name.
      assert((seen("steered") > 0) == (template != ChatTemplate.Flint), s"steered or not: $seen")
      assert(wrong.isEmpty, s"${wrong.size} of $Cases, among them\n${wrong.sortBy(_.length).take(3).mkString("\n")}")
    }

    test(s"whatever the grammar of strict tools lets through is a call of one of them: $name") {
      val seen = mutable.Map.empty[String, Int].withDefaultValue(0)
      val wrong = (1 to Cases).flatMap { number =>
        val draw   = Draw(number * 104729L + name.hashCode)
        val choice = draw.pick(Seq(Choice.Required, Choice.Named))
        val tools  = offered(draw.pick(Parameters))
        Try(wandered(template, choice, tools, draw)) match
          case Success(Right(End.Call))       => seen("a call") += 1; None
          case Success(Right(End.Unfinished)) => seen("no end") += 1; None
          case Success(Right(End.Other(why))) => Some(s"case $number, $choice, ${tools.head.render()}:\n  $why")
          case Success(Left(why))             => seen(why) += 1; None
          case Failure(e)                     => Some(s"case $number, $choice, ${tools.head.render()}:\n  raised $e at ${e.getStackTrace.find(_.getClassName.startsWith("scallama")).orNull}")
      }
      assert(wrong.isEmpty, s"${wrong.size} of $Cases, among them\n${wrong.sortBy(_.length).take(3).mkString("\n")}")
      assert(seen("a call") >= seen("no end"), s"how they ended: $seen")
      assertEquals(seen("a call") > 0, StrictToolFormat.from(template) match
        case StrictToolFormat.Unsupported | StrictToolFormat.Inkling => false
        case _ => true
      , seen)
    }

private object SteeredCallsSuite:
  enum Choice:
    case Auto, Required, Named

  /** The call without a null where its tool's schema has no null, which a strict call may not have, and without booleans from a
    * list: a grammar takes the values of a list as JSON writes them, also where the format has `True` for `true`.
    */
  private def allowed(call: ToolCall): ToolCall =
    call.copy(arguments = ujson.Obj.from(call.arguments.obj.toSeq.filterNot((name, value) =>
      value.isNull && name.contains("_forgotten_") || name.startsWith("boolean_") && !name.contains("_any_"))))

  /** The letters that GPT-2 spells the 256 bytes with. */
  private val Letters: Seq[String] =
    val shown = (('!' to '~') ++ ('¡' to '¬') ++ ('®' to 'ÿ')).map(_.toInt)
    val rest  = (0 until 256).filterNot(shown.contains)
    ((0 until 256).map(b => if shown.contains(b) then b.toChar else (256 + rest.indexOf(b)).toChar)).map(_.toString)
  /** What is one token in the vocabularies of the models. */
  private val Control = """<\|[^<>|\s]{1,40}\|?>|<[a-z_]{1,20}\|>|</?(?:think|tool_call|tool_response|tool_calls)>|\[/?[A-Z_]{3,20}\]""".r

  /** The beginning of the marker that follows the calls in a history. */
  private val Unfinished = "<\\|?[a-z_]*$".r

  private def vocabulary(texts: Seq[String]): Tokenizer =
    val controls = "<eos>" +: texts.flatMap(Control.findAllIn(_)).distinct
    MadeUpGguf.withFile(Seq("tokenizer.ggml.model" -> Meta.Str("gpt2"), "tokenizer.ggml.eos_token_id" -> Meta.Num(0),
      "tokenizer.ggml.tokens" -> Meta.Strings(controls ++ Letters), "tokenizer.ggml.token_type" -> Meta.Ints(Seq.fill(controls.size)(3) ++ Seq.fill(Letters.size)(1))), Nil)(Tokenizer.fromGguf)

  /** What a function may say of its arguments, down to nothing at all. */
  private val Parameters: Seq[Option[ujson.Value]] =
    def schema(text: String) = Some(ujson.read(text))
    Seq(None, schema("{}"), schema("""{"type":"object"}"""), schema("""{"type":"object","properties":{}}"""), schema("""{"type":"object","additionalProperties":true}"""),
      schema("""{"type":"object","properties":{"any":{}},"required":["any"]}"""), schema("""{"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}"""),
      schema("""{"type":"object","properties":{"place":{"type":"object","properties":{"names":{"type":"array","items":{"type":"string"}}}}},"additionalProperties":false}"""))

  private def offered(parameters: Option[ujson.Value]): Seq[ujson.Value] = CallRoundTripSuite.tools.map { tool =>
    val function = ujson.Obj("name" -> tool("function")("name").str, "strict" -> true)
    for declared <- parameters do function("parameters") = ujson.copy(declared)
    ujson.Obj("type" -> "function", "function" -> function)
  }

  private enum End:
    case Call, Unfinished
    case Other(why: String)

  /** A sampler at the place where a call begins. `begun` is what the prompt has already written of it. */
  private final case class Steering(words: Tokenizer, sampler: ConstrainedSampler, prompt: String, begun: String, thought: String, stops: Set[Int], onlyArguments: Boolean):
    def next(logits: Array[Float]): Int = sampler.sample(logits, Sampler(SamplingParams.Greedy))
    /** The first of `ids` that the grammar turns away. */
    def refused(ids: Array[Int]): Option[Int] = ids.indices.iterator.takeWhile(_ => !sampler.closed).find { at =>
      val logits = Array.fill(words.vocabSize)(-50f)
      logits(ids(at)) = 50f
      next(logits) != ids(at)
    }

  /** Right with the place where the grammar turns `calls` away, if it does, or Left with why this request is not steered. */
  private def refused(template: ChatTemplate, choice: Choice, calls: Seq[ToolCall], before: Message, strict: Boolean, schema: Boolean, parallel: Option[Boolean]): Either[String, Option[String]] =
    val said  = Unfinished.replaceFirstIn(CallRoundTripSuite.written(template, calls, before).stripLeading, "")
    val tools = CallRoundTripSuite.tools.map { tool => val copy = ujson.copy(tool); copy("function")("strict") = strict; copy }
    steering(template, choice, calls.head.name, said, tools, schema, parallel).map { steering =>
      import steering.words
      val ids = words.encode(steering.thought + said.drop(steering.begun.length))
      steering.refused(ids).map(at => s"'${words.decode(Array(ids(at)))}' is not allowed after '${words.decode(ids.take(at))}'; the prompt ends in '${steering.prompt.takeRight(30)}'")
    }

  private val Patience = 40
  private val Longest  = 1500

  /** An answer by chance, of whatever the grammar allows. After a while it takes what ends a text, a list or a call when it may. */
  private def wandered(template: ChatTemplate, choice: Choice, tools: Seq[ujson.Value], draw: Draw): Either[String, End] =
    val name = "clock_2"
    val said = Unfinished.replaceFirstIn(CallRoundTripSuite.written(template, Seq(ToolCall(name, ujson.Obj("city" -> "x")))).stripLeading, "")
    steering(template, choice, name, said, tools, schema = false, parallel = None).map { steering =>
      import steering.{sampler, stops, words}
      val tail = said.drop(said.lastIndexOf('x') + 1)
      assert(steering.refused(words.encode(steering.thought)).isEmpty, "the thought is not allowed")
      @scala.annotation.tailrec def go(written: Vector[Int]): Option[Vector[Int]] =
        if sampler.closed || written.lastOption.exists(stops) then Some(written)
        else if written.sizeIs >= Longest then None
        else
          val logits = Array.fill(words.vocabSize)(draw.below(1000) / 1000f)
          if written.sizeIs >= Patience then
            val text = words.decode(written.takeRight(tail.length).toArray)
            val at   = (tail.length - 1 to 0 by -1).find(n => text.endsWith(tail.take(n))).getOrElse(0)
            for (ending, weight) <- Seq(">" -> 1.5f, "]" -> 2f, "\"" -> 3f, "}" -> 4f, tail.slice(at, at + 1) -> 5f) if ending.nonEmpty do words.encode(ending).foreach(logits(_) = weight)
            stops.foreach(logits(_) = 6f)
          go(written :+ steering.next(logits))
      go(Vector.empty).fold(End.Unfinished) { ids =>
        val answer  = steering.begun + words.decode(ids.filterNot(stops).toArray)
        val reading = CallRoundTripSuite.Reading(template, tools)
        // For a function that is named, some formats have the model write nothing but the arguments.
        def whole   = reading.read(reading.fresh, Seq(reading.sampled(answer.stripPrefix(template.frameOpening))), ids.lastOption.filter(stops).map(id => words.decode(Array(id))))
        def alone   = Try(ujson.read(answer.stripPrefix(said.take(said.indexOf("{\"city\""))))).toOption.map(name -> _).toSeq
        (if steering.onlyArguments then alone else CallRoundTripSuite.finished(whole)) match
          case calls if calls.nonEmpty && calls.forall((called, arguments) => arguments.objOpt.nonEmpty && (called == name || choice != Choice.Named && tools.exists(_("function")("name").str == called))) => End.Call
          case _ => End.Other(s"'$answer' reads as ${if steering.onlyArguments then alone else whole}")
      }
    }

  /** How a request with `tools` is steered where a call begins, or Left with why it is not. */
  private def steering(template: ChatTemplate, choice: Choice, name: String, said: String, tools: Seq[ujson.Value], schema: Boolean, parallel: Option[Boolean]): Either[String, Steering] =
    val asked: ujson.Value = choice match
      case Choice.Auto     => "auto"
      case Choice.Required => "required"
      case Choice.Named    => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name))
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "ask")), "tools" -> ujson.Arr.from(tools),
      "tool_choice" -> asked)
    for wanted <- parallel do body("parallel_tool_calls") = wanted
    if schema then body("response_format") = ujson.read("""{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"city":{"type":"string"}}}}}""")
    val parser = RequestParser("made-up", true, false, false, toolFormat = StrictToolFormat.from(template), thinksUnasked = template.thinksUnasked, reasonsBeforeJson = template.reasonsBeforeJson)
    for
      request <- parser.parse(body.render().getBytes(UTF_8), chat = true).left.map(_.message.take(90)).map(_.request)
      chat    <- request.prompt match { case chat: Prompt.Chat => Right(chat); case _ => Left("no chat") }
      words    = vocabulary(Seq(said, template.render(chat.messages, chat.thinking, chat.tools), template.reasoningMarkers.open, template.reasoningMarkers.close) ++ template.stops ++ template.frameTokens)
      prompts  = PromptEncoder("made-up", words, Some(template), None, None, false, 0)
      allowed  = GrammarVocabulary(words, prompts.stopTokens)
      before  <- prompts.encode(request).left.map(_.toString.take(90))
      body    <- RequestConstraints(prompts, Some(template), StrictToolFormat.from(template), allowed).sampler(request).left.map(_.toString.take(90))
      sampler <- prompts.afterReasoning(request, body, allowed).toRight("nothing steers it")
    yield
      // A demanded call may have been begun by the prompt.
      val prompt  = words.decode(before.inputs.map(_.toString.toInt))
      val begun   = (said.length to 0 by -1).find(n => prompt.endsWith(said.take(n))).get
      val thought = if prompts.reasonsBeforeCall(chat) || template.startsInReasoning(chat.thinking || template.alwaysThinks) then s"Hm.${template.reasoningMarkers.close}${if said.startsWith(template.frameOpening) then "" else template.frameOpening}" else ""
      Steering(words, sampler, prompt, said.take(begun), thought, prompts.stopTokens, request.strictTool.nonEmpty && request.grammar.nonEmpty)
