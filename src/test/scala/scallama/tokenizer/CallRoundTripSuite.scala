package scallama.tokenizer

import java.lang.reflect.Modifier
import java.nio.file.{FileSystems, Files, Path}
import scala.concurrent.duration.Duration
import scala.jdk.CollectionConverters.*
import scala.util.{Failure, Success, Try, Using}
import scala.util.matching.Regex
import scallama.properties.Draw

/** What a template writes for a call in the history is what the model learned to write, so the reader of answers has to
  * find the same call in it: whole, in pieces cut anywhere, with its arguments as a stream, and
  * never a finished call in an answer that ends in the middle of one.
  */
class CallRoundTripSuite extends munit.FunSuite:
  override val munitTimeout = Duration(2, "min")
  import CallRoundTripSuite.*

  for (name, template) <- Templates do
    test(s"a call comes back as it was written: $name") {
      val wrong = (1 to 150).iterator.flatMap { number =>
        val draw = Draw(number * 7919L + name.hashCode)
        val calls = Vector.fill(if draw.chance(70) then 1 else draw.between(2, 3))(drawn(draw)).map(sayable(template, _))
        Try(check(template, calls, draw)) match
          case Success(found) => found.map(why => s"case $number, $calls:\n  $why")
          case Failure(e)     => Some(s"case $number, $calls:\n  raised $e at ${e.getStackTrace.find(_.getClassName.startsWith("scallama")).orNull}")
      }.toSeq
      assert(wrong.isEmpty, s"${wrong.size} of 150, among them\n${wrong.sortBy(_.length).take(4).mkString("\n")}")
    }

  test("every format that has calls is in the list") {
    val listed = Templates.map(_._2.getClass)
    val home   = Path.of(classOf[ChatTemplate].getProtectionDomain.getCodeSource.getLocation.toURI)
    def names(root: Path): Seq[String] = Using.resource(Files.walk(root.resolve("scallama/tokenizer"))) { files =>
      files.iterator.asScala.map(file => root.relativize(file).toString).filter(_.endsWith(".class")).map(_.stripSuffix(".class").replace('/', '.')).toVector
    }
    val all = (if Files.isDirectory(home) then names(home) else Using.resource(FileSystems.newFileSystem(home))(jar => names(jar.getPath("/"))))
      .map(Class.forName(_, false, classOf[ChatTemplate].getClassLoader))
      .filter(kind => classOf[ChatTemplate].isAssignableFrom(kind) && !Modifier.isAbstract(kind.getModifiers))
    assert(all.sizeIs > 15, all)
    val missing = all.filterNot(kind => listed.exists(kind.isAssignableFrom)).map(_.getName.split('.').last.stripSuffix("$")).toSet
    assertEquals(missing, WithoutCalls)
  }

private[scallama] object CallRoundTripSuite:
  /** The formats that no call is written in. */
  private val WithoutCalls = Set("Gemma2", "Gemma3", "GemmaTurns", "Granite3", "Granite3Format", "ReasonedChatMl", "SmolVLM", "Turns")

  val Templates: Seq[(String, ChatTemplate)] = Seq(
    "Qwen3" -> ChatTemplate.Qwen3, "Granite 4" -> ChatTemplate.Granite4, "GLM 4" -> ChatTemplate.Glm4, "Llama 3" -> ChatTemplate.Llama3,
    "Flint" -> ChatTemplate.Flint, "Gemma 4" -> ChatTemplate.Gemma4, "NemoChonk" -> ChatTemplate.NemoChonk(), "Nemotron" -> templates.Nemotron,
    "Qwen4" -> templates.Qwen4(), "Inkling 2" -> templates.Inkling2(), "LFM2 MoE" -> ChatTemplate.Lfm2Moe,
    "Qwen3, always thinking" -> templates.Qwen3Thinking, "Qwen3 Coder" -> templates.Qwen3Coder(""),
    "Gemma 4 without a thought" -> templates.Gemma4Bare,
    "Muse Glimmer" -> templates.MuseGlimmer(), "Harmony" -> templates.Harmony.fromTemplate(None),
  ) ++ templates.Mistral.Format.values.map(format => s"Mistral, $format" -> templates.Mistral(templates.Mistral.Generation.V7, tools = true, format = format)
  ) ++ PublishedTemplates.files.collect { case (name, file) if file.format.toolSyntax.nonEmpty => name -> file.format }

  /** The arguments of a function: what is declared of each, and what a call may say there. */
  private val Fields: Seq[(String, ujson.Value, Draw => ujson.Value)] =
    def text(draw: Draw) = ujson.Str(draw.pick(Texts))
    def typed(name: String) = ujson.Obj("type" -> name)
    Seq(
      ("city", typed("string"), text),
      ("note", typed("string"), text),
      ("days", typed("integer"), _.between(-3, 1000)),
      ("share", typed("number"), _.pick(Seq(0.5, -2.25, 10.0, 1e-7))),
      ("wet", typed("boolean"), _.chance(50)),
      ("places", ujson.Obj("type" -> "array", "items" -> typed("string")), draw => ujson.Arr.from(Seq.fill(draw.below(3))(text(draw)))),
      ("more", typed("object"), draw => ujson.Obj.from(Seq.tabulate(draw.below(3))(i => s"k$i" -> text(draw)))),
      ("unit", ujson.Obj("enum" -> ujson.Arr("c", "f", ujson.Null)), _.pick(Seq[ujson.Value]("c", "f", ujson.Null))),
      ("size", ujson.Obj("type" -> "string", "enum" -> ujson.Arr("1", "2", "true")), _.pick(Seq[ujson.Value]("1", "2", "true"))),
      ("grade", ujson.Obj("enum" -> ujson.Arr("1", "2", "null")), _.pick(Seq[ujson.Value]("1", "2", "null"))),
      ("level", ujson.Obj("type" -> ujson.Arr("integer", "null")), draw => if draw.chance(50) then ujson.Null else draw.below(9)),
      ("either", ujson.Obj("anyOf" -> ujson.Arr(typed("integer"), typed("string"))), draw => if draw.chance(50) then draw.below(9) else "a; b"),
      ("kind", ujson.Obj("const" -> "7"), _ => "7"),
      ("place", ujson.Obj("$ref" -> "#/$defs/Name"), text),
    )

  /** Every plain type that may also be null, with a list of its values or without, in each way that a schema can say it. */
  private val Nullable: Seq[(String, ujson.Value, Draw => ujson.Value)] =
    val plain = Seq[(String, Seq[ujson.Value])]("string" -> Seq("warm", "a; b"), "integer" -> Seq(3, -12), "number" -> Seq(0.5, -2.25), "boolean" -> Seq(true, false))
    // Many lists forget the null that the type allows.
    val lists = Seq[(String, Seq[ujson.Value] => ujson.Obj)]("any" -> (_ => ujson.Obj()), "listed" -> (all => ujson.Obj("enum" -> ujson.Arr.from(all :+ ujson.Null))),
      "forgotten" -> (all => ujson.Obj("enum" -> ujson.Arr.from(all))))
    for
      (kind, values) <- plain
      (list, among)  <- lists
      (form, declared) <- Seq[(String, ujson.Value)](
        "flat"  -> ujson.Obj.from(Seq("type" -> ujson.Arr(kind, "null")) ++ among(values).value),
        "union" -> ujson.Obj("anyOf" -> ujson.Arr(ujson.Obj.from(Seq("type" -> ujson.Str(kind)) ++ among(values).value.filterNot(_ => list == "listed")), ujson.Obj("type" -> "null"))))
    yield (s"${kind}_${list}_$form", declared, (draw: Draw) => if draw.chance(40) then ujson.Null else draw.pick(values))

  private[scallama] val tools: Seq[ujson.Value] = Seq("weather", "clock_2").map(name => ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> name,
    "description" -> "a function", "parameters" -> ujson.Obj("type" -> "object", "properties" -> ujson.Obj.from((Fields ++ Nullable).map((field, declared, _) => field -> declared)),
      "$defs" -> ujson.Obj("Name" -> ujson.Obj("type" -> "string"))))))

  private val Mark  = "§§"
  private val Texts = Seq("", "Bern", "a; b", "say \"hi\"", "back\\slash", "{\"a\": [1, 2}", "]}", "two\nlines", "Zürich 🌧", "it's", "<b>", "a, b: c", "12", "true", "null", "x=1&y=2", "// no", "`code`", "\ttab")

  private[scallama] def drawn(draw: Draw): ToolCall =
    ToolCall(draw.pick(Seq("weather", "clock_2")), ujson.Obj.from((Fields.filter(_ => draw.chance(30)) ++ Nullable.filter(_ => draw.chance(6))).map((field, _, value) => field -> value(draw))))

  /** Ordinary Granite writes no quotes, so where a text or a null is declared, a null reads as the text "null" (`Granite4.readsText`). */
  private[scallama] def sayable(template: ChatTemplate, call: ToolCall): ToolCall =
    if template != ChatTemplate.Granite4 then call
    else call.copy(arguments = ujson.Obj.from(call.arguments.obj.toSeq.filterNot((field, value) => (field == "unit" || field.startsWith("string_")) && value.isNull)))

  /** The part of a prompt that is an earlier answer: where two prompts differ that are the same in all else. A frame
    * says at its beginning what is in it, so it is taken from there.
    */
  private[scallama] def written(template: ChatTemplate, calls: Seq[ToolCall], before: Message = Message(Role.Assistant, "")): String =
    // As the server reads a history: a whole number stays whole.
    val sent = calls.map(call => call.copy(arguments = BoundedJson.read(call.arguments.render(), BoundedJson.depth).toOption.get))
    def prompt(answer: Message*) = template.render(Message(Role.User, "ask") +: answer :+ Message(Role.User, "and"), false, tools)
    val (plain, called) = (prompt(Message(Role.Assistant, Mark)), prompt(before.copy(toolCalls = sent)))
    val at = plain.indexOf(Mark)
    if template.frameTokens.isEmpty then called.substring(at, called.length - (plain.length - at - Mark.length))
    else
      // Between two messages of the user are the token that ends the first and the frame that opens the second.
      val alone   = prompt()
      val between = alone.substring(alone.lastIndexOf("ask") + "ask".length, alone.lastIndexOf("and"))
      val next    = between.substring(between.indexOf('>') + 1)
      called.substring(plain.lastIndexOf("<|", plain.zip(called).takeWhile(_ == _).size), called.lastIndexOf(next + "and"))

  private def merged(events: Seq[ResponseEvent]): Seq[ResponseEvent] = events.foldLeft(Vector.empty[ResponseEvent]) {
    case (before :+ ResponseEvent.Content(a), ResponseEvent.Content(b))     => before :+ ResponseEvent.Content(a + b)
    case (before :+ ResponseEvent.Reasoning(a), ResponseEvent.Reasoning(b)) => before :+ ResponseEvent.Reasoning(a + b)
    case (before :+ ResponseEvent.Arguments(a), ResponseEvent.Arguments(b)) => before :+ ResponseEvent.Arguments(a + b)
    case (before :+ ResponseEvent.Calls(a), ResponseEvent.Calls(b))         => before :+ ResponseEvent.Calls(a ++ b)
    case (before, next) => before :+ next
  }

  /** The finished calls among the events, from the pieces of a stream too. */
  private[scallama] def finished(events: Seq[ResponseEvent]): Seq[(String, ujson.Value)] =
    val (done, _) = events.foldLeft((Vector.empty[(String, ujson.Value)], Option.empty[(String, String)])) {
      case ((done, _), ResponseEvent.Calls(calls))                => (done ++ calls.map(c => c.name -> c.arguments), None)
      case ((done, _), ResponseEvent.CallStart(name))             => (done, Some(name -> ""))
      case ((done, Some((name, text))), ResponseEvent.Arguments(more)) => (done, Some(name -> (text + more)))
      case ((done, Some((name, text))), ResponseEvent.CallEnd(true))   => (done :+ (name -> ujson.read(text)), None)
      case ((done, open), _)                                      => (done, open)
    }
    done

  /** Reads the answers of a model whose thought, if the format begins with one, is empty. */
  private[scallama] final class Reading(template: ChatTemplate, tools: Seq[ujson.Value]):
    private val controls = template.frameTokens.zipWithIndex.map((text, id) => id -> text).toMap
    private val opening = if template.startsInReasoning(false) then template.reasoningMarkers.close else ""
    def sampled(text: String): SampledText = SampledText(text, controls.toVector.flatMap { (id, control) =>
      Regex.quote(control).r.findAllMatchIn(text).map(found => SpecialToken(id, found.start, found.end))
    }.sortBy(_.from))
    def fresh: ResponseReader = ResponseReader(template, thinking = false, tools, sampled(template.frameOpening), controls = controls, repeatCalls = true)
    /** @param ended the token that ended the answer, if one did */
    def read(reader: ResponseReader, pieces: Seq[SampledText], ended: Option[String] = None): Seq[ResponseEvent] =
      merged(reader.feed(opening) ++ pieces.flatMap(reader.feed) ++ reader.finish(stoppedBy = ended.map(template.frameTokens.indexOf(_))))

  private def check(template: ChatTemplate, calls: Seq[ToolCall], draw: Draw): Option[String] =
    val answer = written(template, calls).stripPrefix(template.frameOpening)
    val wanted = calls.map(c => c.name -> c.arguments)
    val reading = Reading(template, tools)
    import reading.*
    // A control token and a character come whole, whatever else is cut.
    def cut(text: SampledText): Seq[SampledText] =
      val at = (0 +: Seq.fill(draw.between(1, 12))(draw.below(text.text.length + 1)) :+ text.text.length)
        .filterNot(i => text.specials.exists(token => token.from < i && i < token.until) || (i < text.text.length && text.text(i).isLowSurrogate)).distinct.sorted
      at.zip(at.drop(1)).map(text.slice(_, _))
    val whole = read(fresh, Seq(sampled(answer)))
    val pieces = cut(sampled(answer))
    lazy val stream = read(fresh.streaming, pieces)
    lazy val broken = cut(sampled(answer)).dropRight(1).map(_.text).mkString
    lazy val early = finished(read(if draw.chance(50) then fresh else fresh.streaming, cut(sampled(broken))))
    if finished(whole) != wanted then Some(s"whole: $whole\n  from $answer")
    else if read(fresh, pieces) != whole then Some(s"in pieces ${pieces.map(_.text)}: ${read(fresh, pieces)}\n  whole: $whole")
    else if finished(stream) != wanted then Some(s"as a stream of ${pieces.map(_.text)}: $stream")
    else if !wanted.startsWith(early) then Some(s"ended early after '$broken': $early")
    else unusual(template, answer, wanted, text => read(if draw.chance(50) then fresh else fresh.streaming, cut(sampled(text))))

  /** The same call where a model puts one at times: after its thoughts, among them, without its end and without a name. */
  private def unusual(template: ChatTemplate, answer: String, wanted: Seq[(String, ujson.Value)], read: String => Seq[ResponseEvent]): Option[String] =
    def told(what: String, text: String, holds: Seq[ResponseEvent] => Boolean) =
      val found = read(text)
      Option.when(!holds(found))(s"$what: $found\n  from $text")
    val thoughts = template.thoughtMarkers.filter(_ => template.frameTokens.isEmpty)
    def after = thoughts.flatMap(t => told("after thoughts", s"${t.open}\nA call will do.\n${t.close}\n\n$answer", finished(_) == wanted))
    def among = thoughts.flatMap(t => told("only thought of", s"${t.open}\nPerhaps $answer\n${t.close}\n\nNo.", finished(_).isEmpty))
    def open = template.toolSyntax.flatMap(_.markers).map(_.close).filter(close => close.nonEmpty && answer.contains(close))
      .flatMap(close => told("without its end", answer.take(answer.lastIndexOf(close)), finished(_).sizeIs < wanted.size))
    // A client has begun a call as soon as it hears of one.
    def nameless = told("without a name", wanted.map(_._1).distinct.foldLeft(answer)((text, name) => text.replace(name, "")), _.forall {
      case ResponseEvent.Calls(_) | ResponseEvent.CallStart(_) | ResponseEvent.Arguments(_) => false
      case _ => true
    })
    after.orElse(among).orElse(open).orElse(nameless)
