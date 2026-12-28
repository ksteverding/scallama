package scallama.sampling

import scallama.Top
import scallama.tokenizer.{ChatTemplate, Tokenizer, ToolCall}
import scallama.tokenizer.templates.{Mistral, MuseGlimmer}
import scala.collection.mutable

/** Groups of tokens shared by the constrained requests of one engine. Most grammar states rule
  * out many groups by their first byte alone (for example while a field name is spelled).
  */
private[scallama] trait GrammarVocabulary:
  def vocabSize: Int
  def stops: Set[Int]
  def bytes(id: Int): Array[Byte]
  def isSpecial(id: Int): Boolean
  def specialToken(text: String): Option[Int]

  def ordinary(id: Int): Boolean =
    id >= 0 && id < vocabSize && !stops(id) && !isSpecial(id) && bytes(id).nonEmpty

  private lazy val groups = (0 until vocabSize).iterator.filter(ordinary).toArray.groupBy(id => bytes(id).head)
  private[sampling] def candidates(state: OutputState): Iterator[Int] =
    groups.iterator.filter((byte, _) => state.step(Array(byte)).isDefined).flatMap(_._2.iterator)

private[scallama] object GrammarVocabulary:
  def apply(tokenizer: Tokenizer, stopTokens: Set[Int]): GrammarVocabulary = new GrammarVocabulary:
    val stops = stopTokens
    export tokenizer.{isSpecial, specialToken, vocabSize}
    def bytes(id: Int): Array[Byte] = tokenizer.rawBytes(id)

private[scallama] sealed trait ConstrainedSampler:
  def active: Boolean = true
  def inForcedThought: Boolean = false
  def closed: Boolean
  def sample(logits: Array[Float], sampler: Sampler): Int

private[scallama] object ConstrainedSampler:
  private[sampling] inline def validDottedName(name: String): Boolean =
    name.length <= ToolCall.MaxStrictNameLength && name.matches("[A-Za-z0-9_.-]+")

  /** Each header ends with the message token. From there the model writes the arguments and
    * samples its own call stop token. Matching uses token IDs, so control spellings in names
    * stay literal.
    */
  final class Headers(choices: Seq[Array[Int]]) extends ConstrainedSampler:
    private val remaining = mutable.ArrayBuffer.from(choices.zipWithIndex.map((ids, at) => ids.iterator.buffered -> at))
    override def active: Boolean = remaining.head._1.hasNext
    def closed: Boolean = false
    /** Which of the choices has been written whole. */
    def written: Option[Int] = Option.unless(active)(remaining.head._2)
    def sample(logits: Array[Float], sampler: Sampler): Int =
      if !active then sampler.sample(logits)
      else
        val ids = remaining.iterator.map(_._1.head).toArray.distinct
        val token = sampler.sample(Top.ordered(ids, ids.map(logits(_)), ids.length))
        remaining.filterInPlace(_._1.head == token).foreach(_._1.next())
        token

  /** Free, except that the tokens in `blocked` are not allowed. */
  def without(blocked: Set[Int]): ConstrainedSampler = new ConstrainedSampler:
    def closed: Boolean = false
    def sample(logits: Array[Float], sampler: Sampler): Int =
      val scores = logits.clone()
      blocked.foreach(id => scores(id) = Float.NegativeInfinity)
      sampler.sample(scores)

  /** Free, except that the tokens in `blocked` are not allowed until `end` is written. Writing
    * `end` closes it: a message in a frame of its own ends with that token, and nothing may
    * follow it.
    */
  def until(end: Int, blocked: Set[Int]): ConstrainedSampler = new ConstrainedSampler:
    private val open = without(blocked - end)
    private var ended = false
    def closed: Boolean = ended
    def sample(logits: Array[Float], sampler: Sampler): Int =
      val token = open.sample(logits, sampler)
      ended = token == end
      token

  /** A Harmony analysis frame closes only on the control token ID. In text formats, a closing
    * delimiter can span several vocabulary entries. No stop token and no call is legal inside
    * the thought.
    */
  private case class Thought(end: String, framed: Boolean, at: Int = 0) extends ByteState:
    def closed: Boolean = at == end.length
    def canStop: Boolean = false
    def byte(b: Int): Option[ByteState] =
      if closed then None
      else if framed then Some(this)
      else if end(at) == b then Some(copy(at = at + 1))
      else Some(copy(at = if end.head == b then 1 else 0))
    override def special(bytes: Array[Byte]): Option[OutputState] = if framed then Some(copy(at = end.length)) else step(bytes)

  /** @param aside the header of a message to the user, which the model may write once before
    *              the call. Without it, a model that wants to say something first would be led
    *              to a function by the letters the two headers share.
    */
  def afterThought(vocab: GrammarVocabulary, end: String, framed: Boolean, choices: Seq[Array[Int]],
                   body: Option[ConstrainedSampler], aside: Option[Array[Int]] = None): ConstrainedSampler = new ConstrainedSampler:
    private def frame = new GrammarSampler(vocab, Thought(end, framed), vocab.specialToken(end).toSet)
    private val thought = frame
    private val header = Headers(choices ++ aside)
    private val said = frame
    private lazy val afterSaid = Headers(choices)
    private def speaking = header.written.contains(choices.size)
    private def headed = !header.active && (!speaking || said.closed && !afterSaid.active)
    override def inForcedThought: Boolean = !thought.closed || speaking && !said.closed
    override def active: Boolean = !thought.closed || !headed || body.exists(_.active)
    def closed: Boolean = thought.closed && headed && body.exists(_.closed)
    def sample(logits: Array[Float], sampler: Sampler): Int =
      if !thought.closed then thought.sample(logits, sampler)
      else if header.active then header.sample(logits, sampler)
      else if speaking && !said.closed then said.sample(logits, sampler)
      else if speaking && afterSaid.active then afterSaid.sample(logits, sampler)
      else body.fold(sampler.sample(logits))(_.sample(logits, sampler))

  private case class Json(json: JsonState) extends OutputState:
    def step(bytes: Array[Byte]): Option[OutputState] = json.step(bytes).map(Json(_))
    def canStop: Boolean = json.complete
    def closed: Boolean = json.closed

  def apply(vocab: GrammarVocabulary, grammar: JsonGrammar, objectOpened: Boolean): ConstrainedSampler =
    val initial = if objectOpened then grammar.start.byte('{').getOrElse(
      throw IllegalArgumentException("tool arguments must be an object")) else grammar.reply
    new GrammarSampler(vocab, Json(initial), Set.empty)

  def automatic(vocab: GrammarVocabulary, template: ChatTemplate, tools: Map[String, JsonGrammar], thinking: Boolean,
                multiple: Boolean = false, required: Boolean = false, forced: Option[String] = None): Option[ConstrainedSampler] =
    template match
      case _: ChatTemplate.NemoChonk | _: Mistral if template.toolSyntax.nonEmpty =>
        val grammar = MistralToolGrammar(template, tools, multiple)
        val markers = grammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
        grammar.start(vocab, required, forced).map(state => new GrammarSampler(vocab, state, markers))
      case _ =>
        AutoToolGrammar(template, tools, thinking, multiple, required).map { state =>
          val markers = AutoToolGrammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
          new GrammarSampler(vocab, state, markers)
        }

  // Coder vocabularies can mark a whole XML delimiter as special, or only part of it. For
  // Coder itself the thinking tags are ordinary response text. Other models that write such
  // calls reason between them.
  private val coderMarkers =
    val tags = Seq("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")
    (for tag <- tags; from <- tag.indices; end <- from + 1 to tag.length yield tag.substring(from, end)).toSet ++ Set("<think>", "</think>")

  /** @param thoughts  whether the reader takes a thought out of the answer, as it always does
    *                   for Granite
    * @param inThought whether the prompt has opened one
    */
  def coder(vocab: GrammarVocabulary, tools: Map[String, CoderToolGrammar], forced: Option[String], multiple: Boolean = false,
            granite: Boolean = false, inThought: Boolean = false, required: Boolean = false, thoughts: Boolean = false): ConstrainedSampler =
    val markers = coderMarkers.flatMap(vocab.specialToken) -- vocab.stops
    new GrammarSampler(vocab, CoderToolGrammar.start(tools, forced, multiple, granite, inThought, required, thoughts), markers)

  /** @param forced a function whose call the prompt or the frame after the reasoning has
    *                opened. A call that is `required` without a name begins after ` to=`.
    */
  def muse(vocab: GrammarVocabulary, tools: Map[String, CoderToolGrammar], forced: Option[String], multiple: Boolean,
           required: Boolean, answer: Option[JsonGrammar]): ConstrainedSampler =
    val grammar = MuseToolGrammar(tools, answer, required, multiple)
    val state = forced.fold(if required then grammar.recipient else grammar.turn)(grammar.named)
    new GrammarSampler(vocab, state, MuseGlimmer.frameTokens.flatMap(vocab.specialToken).toSet -- vocab.stops)

  def gemma(vocab: GrammarVocabulary, tools: Map[String, GemmaToolGrammar], forced: Option[String], multiple: Boolean,
            required: Boolean, inThought: Boolean = false): ConstrainedSampler =
    val first = if required then GemmaToolGrammar.required(tools) else GemmaToolGrammar.start(tools, forced, inThought)
    val state = if multiple then RepeatedCalls(first, "<|tool_call>", GemmaToolGrammar.afterOpening(tools)) else first
    val markers = GemmaToolGrammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
    new GrammarSampler(vocab, state, markers)

  def lfm2Moe(vocab: GrammarVocabulary, tools: Map[String, Lfm2MoeToolGrammar], forced: Option[String], multiple: Boolean,
              required: Boolean, inThought: Boolean): ConstrainedSampler =
    val first = Lfm2MoeToolGrammar.start(tools, forced, multiple, required, thinking = true, inThought = inThought)
    val state =
      if multiple && forced.isEmpty then RepeatedCalls(first, "<|tool_call_start|>", Lfm2MoeToolGrammar.afterOpening(tools, multiple))
      else first
    val markers = Lfm2MoeToolGrammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
    new GrammarSampler(vocab, state, markers)

  /** An answer held to `answer`, or a call of one of the tools, which are given in the one
    * notation of this model. Returns None where the vocabulary has no single token that opens
    * a call.
    */
  def answerOrCall(vocab: GrammarVocabulary, template: ChatTemplate, answer: JsonGrammar, json: Map[String, JsonGrammar],
                   coder: Map[String, CoderToolGrammar], gemma: Map[String, GemmaToolGrammar], thinking: Boolean, inThought: Boolean,
                   multiple: Boolean, lfm: Map[String, Lfm2MoeToolGrammar] = Map.empty): Option[ConstrainedSampler] =
    template.toolSyntax.flatMap(_.markers).map(_.open).filter(open => vocab.specialToken(open).exists(!vocab.stops(_))).map { open =>
      def repeat(first: ByteState) = if multiple then RepeatedCalls(first, open, first) else first
      val (call, texts) = template match
        case _: ChatTemplate.NemoChonk | _: Mistral if template.toolSyntax.nonEmpty =>
          val grammar = MistralToolGrammar(template, json, multiple)
          (grammar.afterOpening(tokenOnly = true), grammar.markers)
        case _ if lfm.nonEmpty => (repeat(Lfm2MoeToolGrammar.afterOpening(lfm, multiple)), Lfm2MoeToolGrammar.markers)
        case _ if gemma.nonEmpty => (repeat(GemmaToolGrammar.afterOpening(gemma)), GemmaToolGrammar.markers)
        case _ if coder.nonEmpty => (repeat(CoderToolGrammar.afterOpening(coder, granite = template == ChatTemplate.Granite4)), coderMarkers)
        case _ => (repeat(AutoToolGrammar.afterOpening(json)), AutoToolGrammar.markers)
      val state = AnswerOrCall(answer, Some(AnswerOrCall.Call(open, call)), template.thoughtMarkers).start(thinking, inThought)
      new GrammarSampler(vocab, state, texts.flatMap(vocab.specialToken).toSet -- vocab.stops)
    }

  /** The template always reasons. The prompt may already have written the opening. */
  def answerWithThought(vocab: GrammarVocabulary, template: ChatTemplate, answer: JsonGrammar, inThought: Boolean): ConstrainedSampler =
    val thoughts = template.thoughtMarkers
    val state = AnswerOrCall(answer, None, thoughts).start(thinking = true, inThought = inThought)
    val texts = thoughts.toSeq.flatMap(m => Seq(m.open, m.close))
    new GrammarSampler(vocab, state, texts.flatMap(vocab.specialToken).toSet -- vocab.stops)

/** The state belongs to one completion, even when one scheduler pass serves several clients.
  * A shortlist is enough only if it contains every legal candidate that the sampler needs.
  */
private final class GrammarSampler(vocab: GrammarVocabulary, initial: OutputState, markers: Set[Int]) extends ConstrainedSampler:
  private var state = initial

  /** A complete number can still grow: 12, 120, 12.3, 12e3. Other completed values can end
    * immediately without generating a stop token or trailing whitespace.
    */
  def closed: Boolean = state.closed

  def sample(logits: Array[Float], sampler: Sampler): Int =
    def step(id: Int) = if markers(id) then state.special(vocab.bytes(id)) else state.step(vocab.bytes(id))
    def legal(id: Int): Boolean =
      if vocab.stops(id) then state.canStop
      else (vocab.ordinary(id) || markers(id)) && step(id).isDefined

    // Try this many logits before scanning the whole vocabulary. The width is chosen, not measured.
    inline val width = 32
    val first = sampler.few.filter(_ <= width).flatMap { k =>
      val shortlist = Top.of(logits, Math.min(width, logits.length)).indices.iterator.filter(legal).take(k).toArray
      Option.when(shortlist.length == k)(Top(shortlist, shortlist.map(logits(_))))
    }
    val best = first.getOrElse {
      val ordinary = (vocab.candidates(state) ++ markers.iterator).filter(id => id < logits.length && step(id).isDefined)
      val ends = vocab.stops.iterator.filter(id => state.canStop && id >= 0 && id < logits.length)
      val ids = (ordinary ++ ends).toArray
      require(ids.nonEmpty, "the vocabulary has no token that can continue this schema")
      Top.ordered(ids, ids.map(logits(_)), sampler.few.getOrElse(ids.length))
    }
    val token = sampler.sample(best)
    if !vocab.stops(token) then state = step(token).get
    token
