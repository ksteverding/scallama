package scallama

import scallama.audio.{AudioInput, PreparedAudio, Waveform}
import scallama.model.{Input, Reading, SourceId}
import scallama.sampling.{ConstrainedSampler, GrammarVocabulary, JsonGrammar}
import scallama.tokenizer.{ChatTemplate, DeclaredTypes, Markers, Media, Message, PromptText, RenderHistory, ResponseReader, Role, SampledText, SoundPosition, Tokenizer, ToolChoice}
import scallama.tokenizer.templates.{Harmony, Mistral, Qwen3CoderXml}
import scallama.video.{VideoPiece, Video}
import scallama.vision.{Idefics3Vision, Image, ImageInput, Inkling2Vision, MuseVision, PixtralVision, PreparedImage}
import java.text.Normalizer
import scala.collection.mutable

/** An image or a segment of sound, ready to be turned into rows of a model's input. */
enum Prepared:
  /** @param columns input rows of the model per row of the picture, where the model wants to
    *                know it (0 otherwise)
    */
  case Picture(image: PreparedImage, columns: Int)

  /** Frames `first until first + count` of a recording. */
  case Sound(audio: PreparedAudio, first: Int, count: Int)

  private[scallama] def key: String = this match
    case Picture(image, columns)    => s"image/${image.digest}/$columns"
    case Sound(audio, first, count) => s"audio/${audio.digest}/$first+$count"

  def rows: Int = this match
    case Picture(image, _)  => image.tokens
    case Sound(_, _, count) => count

/** A prompt as the model takes it: its inputs, and which picture or sound the rows among them belong to. */
final case class Encoded(inputs: Array[Input], sources: Seq[(SourceId, Prepared)]):
  private[scallama] def ordinaryText(spoken: Boolean, constrained: Boolean): Boolean =
    !spoken && !constrained && sources.isEmpty && inputs.forall(_.isToken)

  /** The inputs up to the end of the last image or sound, 0 where there is none. */
  private[scallama] lazy val mediaEnd: Int = inputs.lastIndexWhere(!_.isToken) + 1

  /** How many inputs this prompt and `other` begin with alike. Rows of a picture or of sound
    * count as alike only when their numbers and the pictures or sounds behind them are the same.
    */
  private[scallama] def commonPrefix(other: Encoded): Int =
    val alike   = Input.commonPrefix(inputs, other.inputs)
    val differs = sources.collect { case (id, own) if !other.sources.exists((there, prepared) => there == id && prepared.key == own.key) => id }.toSet
    if differs.isEmpty then alike else inputs.iterator.take(alike).takeWhile(_.source.forall(!differs(_))).size

/** Turns prompts into model inputs: the chat template, the tokenizer, and where images and
  * sound go among the tokens. It needs no device and may be used from any thread.
  *
  * @param vision  the model's image input, if it has one this engine can run
  * @param hearing the same for sound
  * @param videoRoom the most positions a video may take; a longer video is shown in fewer frames
  * @param contextSize the positions available for the complete prompt
  * @param unknown what the model comes with for images and sound that the engine does not know
  */
final class PromptEncoder(
    modelName: String,
    tokenizer: Tokenizer,
    format: Option[ChatTemplate],
    vision: Option[ImageInput],
    hearing: Option[AudioInput],
    stableHistory: Boolean,
    videoRoom: Int,
    contextSize: Int = Int.MaxValue,
    unknown: UnknownParts = UnknownParts.Nothing,
):
  import PromptEncoder.*

  /** The chat format. For a model whose format is not known, this is a format that is never
    * rendered, because `encode` refuses chat prompts for it.
    */
  private val template = format.getOrElse(ChatTemplate.Turns(_ => "", _ => "", Nil))

  // Historical assistant messages can carry reasoning inline. If their old delimiters spell
  // control tokens of the vocabulary inside caller content, preserve them as literal data. A
  // separate reasoning field still gets its trained structural delimiters.
  private val inlineControls = Seq("<think>", "</think>", "<|channel>", "<channel|>").filter(tokenizer.containsControl)
  private def history(messages: Seq[Message]): RenderHistory = RenderHistory(messages, inlineControls)

  /** The tokens of a pair of markers, if the vocabulary has both. */
  private def markers(texts: Option[Markers[String]]): Option[Markers[Int]] =
    for Markers(open, close) <- texts; first <- tokenizer.entry(open); last <- tokenizer.entry(close) yield Markers(first, last)

  private val (imageMarkers, imageBreak) = (template, vision) match
    case (format, Some(_: PixtralVision)) if format.pixtralImages =>
      // The first cell itself opens the image. Both cells and breaks have rows in the projector.
      val controls = for
        cell  <- tokenizer.specialToken(PixtralVision.CellToken)
        line  <- tokenizer.specialToken(PixtralVision.BreakToken)
        close <- tokenizer.specialToken(PixtralVision.EndToken)
      yield (Markers(cell, close), line)
      controls.unzip
    case (_, Some(_: PixtralVision)) => (None, None)
    case _ => (markers(template.imageMarkers), None)
  // Where sound goes: between markers that the vocabulary has, or bare. None if the model's
  // format has no way to include sound.
  private val soundMarkers: Option[Option[Markers[Int]]] = template.sound(vision.isDefined && imageMarkers.isDefined).flatMap {
    case SoundPosition.Between(texts) => markers(Some(texts)).map(Some(_))
    case SoundPosition.Bare           => Some(None)
  }

  val supportsJsonTools: Boolean = template.toolSyntax.exists(_.jsonArguments)
  val supportsTools: Boolean  = template.toolSyntax.isDefined
  val supportsImages: Boolean = vision.isDefined && imageMarkers.isDefined
  val supportsAudio: Boolean  = hearing.isDefined && soundMarkers.isDefined
  private val videoMarkers    = markers(template.videoMarkers)
  /** The special tokens that frame a picture, a recording or a video in a prompt. If a model
    * samples one of them in an answer, it has written no text with it. A token that also
    * frames messages is read by the answer's reader.
    */
  val mediaTokens: Set[Int] =
    val pairs = imageMarkers ++ soundMarkers.flatten ++ videoMarkers
    pairs.flatMap(m => Seq(m.open, m.close)).filter(tokenizer.isSpecial).toSet ++ imageBreak -- template.frameTokens.flatMap(tokenizer.entry)

  /** Why a model that takes images takes no video. A parser uses this to refuse a video part
    * before it decodes the upload. None where the model takes video, or takes no images at
    * all.
    */
  val noVideo: Option[String] = if supportsImages then frames.left.toOption.map(_.message) else None

  /** The tokens that end an assistant turn. */
  val stopTokens: Set[Int] = PromptEncoder.stopTokens(format, tokenizer)

  // Harmony, Muse Glimmer and Inkling 2 read their frames by token. The other formats read a
  // call only where the model sampled the call marker, if their vocabulary has it as a token.
  private val controls =
    if template.frameTokens.nonEmpty then
      template.frameTokens.flatMap(tag => tokenizer.specialToken(tag).map(_ -> tag)).toMap
    else
      (for syntax <- template.toolSyntax.toSeq; markers <- syntax.markers.toSeq; text <- Seq(markers.open, markers.close)
           id <- tokenizer.specialToken(text) yield id -> text).toMap

  // All callers share the last source number and the cache, under its lock. A repeated picture or
  // sound keeps its number, so its rows and a cached conversation that contains it are recognized.
  private val numbers    = Lru[(String, Reading), SourceId](RememberedSources)
  private var nextNumber = 0

  /** One caller assigns numbers to one prompt. A number keeps its meaning within that
    * prompt even if other callers wrap the counter while a file is being prepared.
    */
  private final class PromptNumbers:
    private val used = mutable.Map.empty[SourceId, String]

    def apply(source: Prepared, reading: Reading): (SourceId, Prepared) = numbers.synchronized {
      val key = source.key
      def fresh(): SourceId =
        val candidates = Iterator.iterate(nextNumber)(n => n % (SourceId.Count - 1) + 1).drop(1).take(SourceId.Count - 1)
        val free = candidates.find(n => !used.contains(SourceId(n, reading)))
          .getOrElse(throw IllegalArgumentException("too many media sources in one prompt"))
        nextNumber = free
        val id = SourceId(free, reading)
        numbers.put((key, reading), id)
        id

      val id = numbers.get((key, reading)).filter(id => used.get(id).forall(_ == key)).getOrElse(fresh())
      used(id) = key
      id -> source
    }

  private val harmony = template match
    case _: Harmony => true
    case _          => false

  /** Harmony, Muse Glimmer and Inkling 2 write each message in a frame of its own, behind a
    * header of the assistant (`ChatTemplate.frameOpening`). A demanded call stands in the
    * frame after the reasoning.
    */
  private val framed = template.frameTokens.nonEmpty

  private def demandsCall(chat: Prompt.Chat): Boolean =
    supportsTools && chat.choice.demandsCall && chat.tools.nonEmpty

  private def reasons(chat: Prompt.Chat): Boolean =
    if !demandsCall(chat) then chat.thinking || template.alwaysThinks
    else template match
      case ChatTemplate.Qwen3Instruct => false
      case _: ChatTemplate.Qwen3Family | _: ChatTemplate.Gemma4Family | ChatTemplate.Granite4 | ChatTemplate.Glm4 | _: ChatTemplate.NemoChonk | _: scallama.tokenizer.templates.Qwen4 | scallama.tokenizer.templates.Nemotron | _: scallama.tokenizer.templates.Lfm2MoeTemplate => chat.thinking || template.alwaysThinks
      case m: scallama.tokenizer.templates.Mistral if m.reasoning => chat.thinking || template.alwaysThinks
      case _ => framed

  private[scallama] def reasonsBeforeCall(chat: Prompt.Chat): Boolean = demandsCall(chat) && reasons(chat)

  /** The token that opens a call, where it is a single token. */
  private val callToken = template.toolSyntax.flatMap(_.markers).flatMap(m => tokenizer.specialToken(m.open))

  /** Whether a request that asks for no call is led into the frame the format has for an
    * answer, once the model has reasoned. When they are given tools, GPT-OSS and Inkling 2
    * mostly call one all the same.
    */
  private def answersInFrame(chat: Prompt.Chat): Boolean =
    template.answerFrame.nonEmpty && chat.choice == ToolChoice.Never && chat.tools.nonEmpty && template.responseOpening(chat.messages).isEmpty

  private def demandedName(chat: Prompt.Chat): Option[String] = chat.choice match
    case ToolChoice.Function(name) => Some(name)
    case _                         => None

  /** Opens the reasoning channel exactly once, including after a Gemma tool result. Without
    * reasoning, it starts the demanded call at the same byte as its argument grammar.
    */
  private def opening(chat: Prompt.Chat): PromptText =
    if reasonsBeforeCall(chat) || answersInFrame(chat) then
      if template.startsInReasoning(true) || (!framed && template.responseOpening(chat.messages, true).nonEmpty) then PromptText.empty
      else template match
        case _: ChatTemplate.Qwen3Family => PromptText.template("<think>\n")
        case _ => PromptText.template(template.reasoningMarkers.open)
    else if chat.choice.demandsCall && chat.tools.nonEmpty then
      template.toolSyntax.fold(PromptText.empty)(_.openingParts(demandedName(chat), chat.tools))
    else PromptText.empty

  /** The rest of a forced frame, which only its own `stop` can end. In particular, an end
    * followed by a new assistant frame must not let the model switch from a call to the final
    * channel, or back.
    */
  private def restOfFrame(stop: String): ConstrainedSampler =
    ConstrainedSampler.without((stopTokens ++ controls.keySet) -- tokenizer.specialToken(stop))

  /** Emits the native opening after the thought, then hands the arguments to the same sampler
    * that would have continued the prefilled call. A name in caller data keeps ordinary IDs.
    */
  private[scallama] def afterReasoning(request: CompletionRequest, body: Option[ConstrainedSampler], vocab: => GrammarVocabulary): Option[ConstrainedSampler] =
    request.prompt match
      case chat: Prompt.Chat if reasonsBeforeCall(chat) =>
        val syntax = template.toolSyntax.get
        val name = demandedName(chat)
        val openings = if request.constrainedNativeTools then
          Seq(syntax.openingParts(if request.autoTools.nonEmpty then None else name, chat.tools))
        else name match
          case Some(n) => Seq(syntax.openingParts(Some(n), chat.tools))
          case None => chat.tools.flatMap(ChatTemplate.functionObject).map(fn => syntax.openingParts(Some(fn("name").str)))
        val turn = PromptText.template(template.frameOpening)
        val headers = openings.map(o => tokenizer.encode(turn ++ o))
        val arguments = if harmony then
          Some(restOfFrame(Harmony.Call))
        else body
        val aside = template match
          case _: ChatTemplate.MuseGlimmer if headers.sizeIs > 1 => Some(tokenizer.encode(turn ++ ChatTemplate.MuseGlimmer.CommentaryOpening))
          case _ => None
        Some(ConstrainedSampler.afterThought(vocab, template.reasoningMarkers.close, framed, headers, arguments, aside))
      // A bare JSON answer already excludes all control tokens.
      case chat: Prompt.Chat if chat.choice == ToolChoice.Never && request.bareJson => body
      case chat: Prompt.Chat if answersInFrame(chat) =>
        for frame <- template.answerFrame; end <- tokenizer.specialToken(frame.close) yield
          val header = tokenizer.encode(PromptText.template(frame.open))
          val answer = ConstrainedSampler.until(end, stopTokens ++ controls.keySet)
          ConstrainedSampler.afterThought(vocab, template.reasoningMarkers.close, framed, Seq(header), Some(answer))
      // The other formats have no frame for an answer, but a call cannot begin without its token.
      case chat: Prompt.Chat if chat.choice == ToolChoice.Never && chat.tools.nonEmpty && callToken.nonEmpty =>
        Some(ConstrainedSampler.without(callToken.toSet))
      case _ => body

  /** A reader that splits the text generated for `prompt` into answer, reasoning and tool calls. */
  def reader(prompt: Prompt.Chat): ResponseReader =
    val demanded = opening(prompt)
    val thinking = reasons(prompt)
    val prefix = if demanded.nonEmpty then demanded else template.responseOpening(prompt.messages, thinking)
    val sampled = if controls.nonEmpty then SampledText.opening(prefix, tokenizer) else SampledText(prefix.text)
    ResponseReader(template, thinking, prompt.tools, sampled, controls = controls)

  private[scallama] def encodeText(text: PromptText): Encoded = Encoded(Input.tokens(started(tokenizer.encode(text))), Nil)

  /** A chat template may already have written the start token. */
  private def started(tokens: Array[Int]): Array[Int] =
    if tokenizer.bos.exists(tokens.headOption.contains) then tokens else tokenizer.bos.toArray ++ tokens

  /** The prompt of a whole request, to be read as well as to be counted. */
  def encode(native: CompletionRequest): Either[Rejection, Encoded] = encode(native.prompt, native.automaticNativeTools, native.jsonAnswer)

  /** A prompt that no request with tools or a grammar stands behind. */
  def encode(prompt: Prompt): Either[Rejection, Encoded] = encode(prompt, autoTools = false, json = None)

  /** @param autoTools whether a grammar holds the calls that the model may choose to make
    * @param json      the grammar of the JSON answer, after any required reasoning
    */
  def encode(prompt: Prompt, autoTools: Boolean, json: Option[JsonGrammar]): Either[Rejection, Encoded] = prompt match
    case Prompt.Raw(text) => Preparation.prompt(text.length).map(_ => Encoded(Input.tokens(tokenizer.bos.toArray ++ tokenizer.encode(text)), Nil))
    case _: Prompt.Chat if format.isEmpty =>
      Left(Rejection.Unsupported(s"the chat format of $modelName is not one this engine knows; it can only continue raw text"))
    case chat: Prompt.Chat => render(chat, autoTools, json).flatMap(encodeParts)

  /** Templates can move tool results. Their attachments must follow them. */
  private final case class Rendered(text: PromptText, media: Seq[Media])

  private def render(chat: Prompt.Chat, autoTools: Boolean, json: Option[JsonGrammar]): Either[Rejection, Rendered] =
    val attached = chat.messages.flatMap(_.media)
    val requested = template.withEffort(chat.reasoningEffort).withAnswerSchema(json.flatMap(_.schema))
    val turns = history(chat.messages)
    val demanded = if json.isDefined && !autoTools then template.jsonOpening else opening(chat)
    def renderHistory(tools: Seq[ujson.Value]): PromptText =
      val thinking = if template.statesEffort then chat.thinking else reasons(chat)
      requested.renderHistory(turns, thinking, tools, stableHistory, demanded, autoTools)

    for
      _ <- Either.cond(!chat.choice.demandsCall || chat.tools.nonEmpty, (), Rejection.InvalidInput("a required or named tool call needs an offered tool"))
      _ <- chat.reasoningEffort.flatMap(template.refusesEffort).map(Rejection.Unsupported(_)).toLeft(())
      // Check media support before fitting messages and tools to the template or reading files.
      _ <- attached.traverse(takes)
      tools <- offeredTools(chat)
    yield requested match
      case nemo: ChatTemplate.NemoChonk if attached.nonEmpty =>
        val shown = nemo.renderWithMedia(chat.messages, tools)
        Rendered(shown.text ++ demanded, shown.media)
      case mistral: Mistral if attached.nonEmpty =>
        Rendered(renderHistory(tools), mistral.mediaInOrder(chat.messages))
      case _ => Rendered(renderHistory(tools), attached)

  // If calls are forbidden, a template without room for the tools can leave them out.
  private def offeredTools(chat: Prompt.Chat): Either[Rejection, Seq[ujson.Value]] =
    val tools = if chat.choice == ToolChoice.Never && template.unfit(chat.messages, chat.tools).nonEmpty then Nil else chat.tools
    if supportsTools && tokenizer.usesNfc && changesToolName(chat, tools) then
      Left(Rejection.InvalidInput("a function or parameter name changes under NFC normalization in the prompt. Use a name that keeps its spelling."))
    else template.unfit(chat.messages, tools).map(Rejection.InvalidInput(_)).toLeft(tools)

  // The grammar and reader look up exact names. NFC can even join the equals sign
  // in <function= or <parameter= with a combining character at the start of a name.
  private def changesToolName(chat: Prompt.Chat, tools: Seq[ujson.Value]): Boolean =
    val xml = template.toolSyntax.contains(Qwen3CoderXml) || template == ChatTemplate.Granite4
    def changed(name: String): Boolean =
      !Normalizer.isNormalized(if xml then "=" + name else name, Normalizer.Form.NFC)
    def keys(value: ujson.Value): Boolean = value.objOpt.exists(_.keysIterator.exists(changed))
    def parameters(schema: ujson.Value): Boolean =
      DeclaredTypes.dereferenced(schema).objOpt.exists { fields =>
        fields.get("properties").exists(keys) ||
          fields.get("required").flatMap(_.arrOpt).exists(_.exists(_.strOpt.exists(changed)))
      }
    def offered(tool: ujson.Value): Boolean = ChatTemplate.functionObject(tool).exists { fn =>
      fn.obj.get("name").flatMap(_.strOpt).exists(changed) || xml && fn.obj.get("parameters").exists(parameters)
    }
    chat.choice != ToolChoice.Never && (demandedName(chat).exists(changed) || tools.exists(offered)) ||
      chat.messages.exists(m => m.role == Role.Assistant && m.toolCalls.exists(call => changed(call.name) || xml && keys(call.arguments)))

  private def encodeParts(prompt: Rendered): Either[Rejection, Encoded] =
    val Rendered(text, media) = prompt
    for
      _ <- Preparation.prompt(text)
      pieces = text.aroundMedia
      _ <- Either.cond(pieces.length == media.length + 1, (), Rejection.InvalidInput("the messages do not have one place for each image or sound"))
      tokens = (started(tokenizer.encode(pieces.head)) +: pieces.tail.map(tokenizer.encode(_))).map(Input.tokens)
      plans <- media.traverse(imagePlan)
      _ <- if media.nonEmpty then checkMediaRoom(media, plans.flatten, tokens) else Right(())
      placed <- {
        given PromptNumbers = PromptNumbers()
        media.zip(plans).traverse(place)
      }
    yield
      val between = placed.zip(tokens.tail).flatMap((item, after) => item.inputs ++ after)
      Encoded(tokens.head ++ between, placed.flatMap(_.sources))

  private def imagePlan(item: Media): Either[Rejection, Option[Image.Plan]] = (item, vision) match
    case (Media.Image(file), Some(input @ (_: Idefics3Vision | _: PixtralVision))) =>
      Image.plan(file, model = Some(input)).map(Some(_)).left.map(Rejection.InvalidInput(_))
    case _ => Right(None)

  private enum Overflow:
    case Prompt, TiledImage

  private final case class MediaSize(rows: Long, markers: Long, overflow: Overflow = Overflow.Prompt):
    def refusal(needed: Long): Rejection = overflow match
      case Overflow.Prompt     => Rejection.ContextOverflow(Math.min(needed, Int.MaxValue).toInt, contextSize)
      case Overflow.TiledImage => Rejection.ImageContextOverflow(needed, contextSize)

  /** Checks every tiled or Pixtral image from its sampled header, and every WAV sound from
    * its header, before preparing any pixels or samples. When the image rows alone overflow,
    * even listing the tile markers can be unnecessarily expensive.
    */
  private def checkMediaRoom(media: Seq[Media], plans: Seq[Image.Plan], text: Seq[Array[Input]]): Either[Rejection, Unit] =
    val spoken = text.iterator.map(_.length.toLong).sum
    for
      audio <- audioRoom(media)
      _ <- Either.cond(audio.rows <= contextSize && spoken + audio.markers <= contextSize - audio.rows, (),
        audio.refusal(audio.rows + spoken + audio.markers))
      images <- imageRoom(plans)
      needed = spoken + images.rows + images.markers + audio.rows + audio.markers
      rejection = images.refusal(needed)
      _ <- Either.cond(needed <= contextSize, (), rejection)
    yield ()

  /** The rows and marker tokens of the images, from their sampled sizes. When a large source
    * is subsampled, `place` will build the decoded size, not the size in the header.
    */
  private def imageRoom(plans: Seq[Image.Plan]): Either[Rejection, MediaSize] = vision match
    case Some(input: PixtralVision) =>
      val rows = plans.iterator.map(p => input.rowsOf(input.targetSize(p.size.width, p.size.height)).toLong).sum
      Right(MediaSize(rows, markers = plans.size.toLong))
    case Some(tiles: Idefics3Vision) if plans.nonEmpty =>
      val layouts = plans.map(p => tiles.grid(p.size))
      val imageRows = layouts.map(grid => (grid.area + 1) * tiles.frameFloor)
      imageRows.iterator.scanLeft(0L)(_ + _).find(_ > contextSize) match
        case Some(minimum) => Left(Rejection.ImageContextOverflow(minimum, contextSize))
        case None =>
          val markers = layouts.iterator.flatMap(tiles.prefixes).map(prefix => tokenizer.encode(prefix).length.toLong).sum
          // Each image has one closing marker in addition to the prefix for every view.
          Right(MediaSize(imageRows.sum, markers = markers + layouts.size, overflow = Overflow.TiledImage))
    case _ => Right(MediaSize(0L, 0L))

  /** The rows and marker tokens of the WAV sounds, from their headers. Other formats are
    * bounded by `prepare` as they are decoded. A model that cannot hear has none.
    */
  private def audioRoom(media: Seq[Media]): Either[Rejection, MediaSize] =
    val sounds = media.collect { case Media.Audio(file) => file }
    hearing match
      case Some(input) if sounds.nonEmpty && soundMarkers.isDefined =>
        val rows = sounds.map { file =>
          Waveform.length(file, input.rate, Preparation.soundLimit(MediaLimits.AudioSamples), input.longest) match
            case None                 => Right(0L)
            case Some(Left(_: Waveform.Problem.Invalid)) => Right(0L) // ffmpeg may support the encoding
            case Some(Left(problem))  => Left(Rejection.InvalidInput(problem.message))
            case Some(Right(samples)) => Right(if samples > Int.MaxValue then Long.MaxValue else input.rows(samples.toInt).toLong)
        }.sequence
        val markers = soundMarkers.flatMap(_.map(_ => 2L)).getOrElse(0L)
        rows.map(all => MediaSize(all.sum, markers = markers * sounds.length))
      case _ => Right(MediaSize(0L, 0L))

  /** The audio budget for a prompt of this context. It is the model's sample limit, or less
    * when the context could not hold that many rows.
    */
  private def audioBudget(input: AudioInput): Long =
    Math.max(1L, Math.min(MediaLimits.AudioSamples, contextSize.toLong * input.rowSamples))

  /** An image or a sound among the inputs: its markers and, between them, its rows. */
  private final case class Placed(inputs: Seq[Input], sources: Seq[(SourceId, Prepared)])

  private def between(markers: Option[Markers[Int]], sources: Seq[(SourceId, Prepared)]): Placed =
    val rows = for (number, prepared) <- sources; row <- 0 until prepared.rows yield Input.row(number, row)
    Placed(markers.map(m => Input.token(m.open)).toSeq ++ rows ++ markers.map(m => Input.token(m.close)), sources)

  /** An image between its markers, with what the format puts around them. */
  private def picture(input: ImageInput, markers: Markers[Int], image: PreparedImage)(using numbers: PromptNumbers): Placed =
    // A model that reads an image in order has to be told where its rows of the picture end.
    val columns = if input.reading == Reading.InOrder then image.columns else 0
    val placed  = between(Some(markers), Seq(numbers(Prepared.Picture(image, columns), input.reading)))
    val Markers(before, after) = template.imageSurround
    placed.copy(inputs = Input.tokens(tokenizer.encode(before)).toSeq ++ placed.inputs ++ Input.tokens(tokenizer.encode(after)))

  /** Rows `first until first + count` of a recording. A source holds a limited number of
    * rows, so long sound is several sources one after another.
    */
  private def sound(markers: Option[Markers[Int]], audio: PreparedAudio, first: Int, count: Int)(using numbers: PromptNumbers): Placed =
    between(markers, (first until first + count by SourceId.MaxRows).map { from =>
      val length = Math.min(SourceId.MaxRows, first + count - from)
      numbers(Prepared.Sound(audio, from, length), Reading.InOrder)
    })

  /** The rows of images, or of one recording, with nothing around them. A decision model is
    * shown these with a state. A file is an image if it can be read as one; otherwise it is
    * sound.
    */
  def bare(files: Seq[Array[Byte]]): Either[Rejection, Encoded] =
    given promptNumbers: PromptNumbers = PromptNumbers()
    val placed = files.traverse { file =>
      val item = vision.filter(_ => Image.dimensions(file).isRight) match
        case Some(input) => input.prepare(file).map(image => between(None, Seq(promptNumbers(Prepared.Picture(image, 0), Reading.InOrder))))
        case None => hearing.toRight(s"a file is neither an image nor sound that $modelName can be given")
          .flatMap(input => input.prepare(file, audioBudget(input))).map(audio => sound(None, audio, 0, audio.rows))
      item.left.map(Rejection.InvalidInput(_))
    }
    placed.flatMap { all =>
      val heard = all.count(_.sources.exists((_, prepared) => prepared match { case _: Prepared.Sound => true; case _ => false }))
      Either.cond(heard == 0 || all.length == 1, Encoded(all.flatMap(_.inputs).toArray, all.flatMap(_.sources)), Rejection.InvalidInput("a request has images or one recording, not both"))
    }

  /** SmolVLM-256M, Inkling 2 and NemoChonk take still images only. The frames of Muse Glimmer
    * have a pooling and marks of their own that the engine does not have. Check this before
    * probing the video, both for a single request and for part-by-part reading.
    */
  private[scallama] def videoInput: Either[Rejection, ImageInput] = vision match
    case Some(_: Idefics3Vision | _: MuseVision | _: Inkling2Vision | _: PixtralVision) =>
      Left(Rejection.Unsupported(s"$modelName accepts still images only; video is unsupported"))
    case other => other.toRight(Rejection.Unsupported(unknown.noImages.getOrElse(s"$modelName cannot be given video")))

  private final case class PictureFormat(input: ImageInput, markers: Markers[Int])
  private final case class SoundFormat(input: AudioInput, markers: Option[Markers[Int]])

  /** The input and markers through which an image is given to the model, or why it cannot be
    * given. `frames` and `ears` do the same for a video and for sound.
    */
  private def eyes: Either[Rejection, PictureFormat] =
    for
      input   <- vision.toRight(Rejection.Unsupported(unknown.noImages.getOrElse(s"$modelName cannot be given images")))
      markers <- imageMarkers.toRight(Rejection.Unsupported(s"$modelName cannot be given images"))
    yield PictureFormat(input, markers)

  private def frames: Either[Rejection, PictureFormat] =
    for
      input   <- videoInput
      markers <- imageMarkers.toRight(Rejection.Unsupported(s"$modelName cannot be given video"))
    yield PictureFormat(input, markers)

  private def ears: Either[Rejection, SoundFormat] =
    for
      input   <- hearing.toRight(Rejection.Unsupported(unknown.noSound.getOrElse(s"$modelName cannot be given sound")))
      markers <- soundMarkers.toRight(Rejection.Unsupported(s"$modelName cannot be given sound"))
    yield SoundFormat(input, markers)

  /** Whether the model can be given this kind of media at all, from the kind alone. */
  private def takes(item: Media): Either[Rejection, Unit] = item match
    case _: Media.Image => eyes.map(_ => ())
    case _: Media.Video => frames.map(_ => ())
    case _: Media.Audio => ears.map(_ => ())

  /** Idefics3 writes a position for every tile, then introduces the overview. Each view
    * supplies its own ordinary causal rows, with absolute text positions.
    */
  private def tiledPicture(input: Idefics3Vision, image: Image, key: String, close: Int)(using numbers: PromptNumbers): Placed =
    val chunks = input.views(image, key).map { (prefix, view) =>
      val source = numbers(Prepared.Picture(view, 0), input.reading)
      val chunk = between(None, Seq(source))
      chunk.copy(inputs = Input.tokens(tokenizer.encode(prefix)).toSeq ++ chunk.inputs)
    }
    Placed(chunks.flatMap(_.inputs) :+ Input.token(close), chunks.flatMap(_.sources))

  private def placeImage(file: Array[Byte], plan: Option[Image.Plan], format: PictureFormat)(using numbers: PromptNumbers): Either[String, Placed] =
    val PictureFormat(input, markers) = format
    input match
      case tiles: Idefics3Vision =>
        for
          sampled <- plan.toRight("missing tiled image dimensions")
          image   <- sampled.read(file)
        yield tiledPicture(tiles, image, sampled.key(file), markers.close)
      case pixtral: PixtralVision =>
        for
          sampled <- plan.toRight("missing image dimensions")
          pixels  <- sampled.read(file)
        yield
          val image = pixtral.prepared(pixels, sampled.key(file))
          val placed = between(None, Seq(numbers(Prepared.Picture(image, 0), Reading.InOrder)))
          placed.copy(inputs = placed.inputs :+ Input.token(markers.close))
      case _ => input.prepare(file).map(picture(input, markers, _))

  private def place(item: Media, plan: Option[Image.Plan])(using numbers: PromptNumbers): Either[Rejection, Placed] = item match
    case Media.Image(file) => eyes.flatMap(format => placeImage(file, plan, format).left.map(Rejection.InvalidInput(_)))
    case Media.Audio(file) =>
      for
        SoundFormat(input, markers) <- ears
        audio   <- input.prepare(file, audioBudget(input)).left.map(Rejection.InvalidInput(_))
      yield sound(markers, audio, 0, audio.rows)
    case Media.Video(file, part) =>
      for
        PictureFormat(input, markers) <- frames
        shown   <- Video.read(file, input, hearing.filter(_ => supportsAudio), videoRoom, part).left.map(Rejection.InvalidInput(_))
      yield
        // Frames are images among words that say when they were taken; sound has no markers here.
        val pieces = shown.map {
          case VideoPiece.Words(text)                 => Placed(Input.tokens(tokenizer.encode(text)).toSeq, Nil)
          case VideoPiece.Picture(image)              => picture(input, markers, image)
          case VideoPiece.Sound(audio, first, count)  => sound(None, audio, first, count)
        }
        val around = videoMarkers.fold(Markers(Seq.empty[Input], Seq.empty[Input]))(m => Markers(Seq(Input.token(m.open)), Seq(Input.token(m.close))))
        Placed(around.open ++ pieces.flatMap(_.inputs) ++ around.close, pieces.flatMap(_.sources))

object PromptEncoder:
  private[scallama] def stopTokens(format: Option[ChatTemplate], tokenizer: Tokenizer): Set[Int] =
    format.toSeq.flatMap(_.stops).flatMap(tokenizer.specialToken).toSet ++ tokenizer.endTokens

  /** How many digests are remembered with their numbers. */
  private val RememberedSources = 4096
