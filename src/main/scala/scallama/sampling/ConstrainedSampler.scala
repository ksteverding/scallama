package scallama.sampling

import scallama.Top
import scallama.tokenizer.{ChatTemplate, Tokenizer}

/** Token groups shared by the constrained requests of one engine. Most grammar states
  * rule out many groups by their first byte alone (e.g. while spelling a field name).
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
  /** Each header ends with the message token. From there the model writes the arguments
    * and samples its own call stop. Match IDs so control spellings in names stay literal.
    */
  def headers(choices: Seq[Array[Int]]): ConstrainedSampler = new ConstrainedSampler:
    private val remaining = scala.collection.mutable.ArrayBuffer.from(choices.map(_.iterator.buffered))
    override def active: Boolean = remaining.head.hasNext
    def closed: Boolean = false
    def sample(logits: Array[Float], sampler: Sampler): Int =
      if !active then sampler.sample(logits)
      else
        val ids = remaining.iterator.map(_.head).toArray.distinct
        val token = sampler.sample(Top.ordered(ids, ids.map(logits(_)), ids.length))
        remaining.filterInPlace(_.head == token).foreach(_.next())
        token

  /** Only a call stop can leave the forced Harmony recipient. In particular an end followed
    * by a new assistant frame must not let the model switch back to the final channel.
    */
  def harmonyArguments(blocked: Set[Int]): ConstrainedSampler = new ConstrainedSampler:
    def closed: Boolean = false
    def sample(logits: Array[Float], sampler: Sampler): Int =
      val scores = logits.clone()
      blocked.foreach(id => scores(id) = Float.NegativeInfinity)
      sampler.sample(scores)

  /** A Harmony analysis frame closes only on the control ID. In text formats a closing
    * delimiter can span vocabulary entries. No stop or call is legal inside the thought.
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

  def afterThought(vocab: GrammarVocabulary, end: String, framed: Boolean, choices: Seq[Array[Int]],
                   body: Option[ConstrainedSampler]): ConstrainedSampler = new ConstrainedSampler:
    private val thought = new GrammarSampler(vocab, Thought(end, framed), vocab.specialToken(end).toSet)
    private val header = headers(choices)
    override def inForcedThought: Boolean = !thought.closed
    override def active: Boolean = !thought.closed || header.active || body.exists(_.active)
    def closed: Boolean = thought.closed && !header.active && body.exists(_.closed)
    def sample(logits: Array[Float], sampler: Sampler): Int =
      if !thought.closed then thought.sample(logits, sampler)
      else if header.active then header.sample(logits, sampler)
      else body.fold(sampler.sample(logits))(_.sample(logits, sampler))

  private case class Json(json: JsonState) extends OutputState:
    def step(bytes: Array[Byte]): Option[OutputState] = json.step(bytes).map(Json(_))
    def canStop: Boolean = json.complete
    def closed: Boolean = canStop && !Seq('0', '.', 'e').exists(c => json.byte(c).isDefined)

  def apply(vocab: GrammarVocabulary, grammar: JsonGrammar, objectOpened: Boolean): ConstrainedSampler =
    val initial = if objectOpened then grammar.start.byte('{').getOrElse(
      throw IllegalArgumentException("tool arguments must be an object")) else grammar.reply
    new GrammarSampler(vocab, Json(initial), Set.empty)

  def automatic(vocab: GrammarVocabulary, template: ChatTemplate, tools: Map[String, JsonGrammar], thinking: Boolean,
                multiple: Boolean = false, required: Boolean = false): Option[ConstrainedSampler] =
    AutoToolGrammar(template, tools, thinking, multiple, required).map { state =>
      val markers = AutoToolGrammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
      new GrammarSampler(vocab, state, markers)
    }

  // Coder vocabularies can mark a whole XML delimiter or just part of it as special.
  // The thinking tags in this family are ordinary response text.
  private val coderMarkers =
    val tags = Seq("<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>")
    (for tag <- tags; from <- tag.indices; end <- from + 1 to tag.length yield tag.substring(from, end)).toSet ++ Set("<think>", "</think>")

  def coder(vocab: GrammarVocabulary, tools: Map[String, CoderToolGrammar], forced: Option[String], multiple: Boolean = false,
            granite: Boolean = false, thinking: Boolean = false, required: Boolean = false): ConstrainedSampler =
    val markers = coderMarkers.flatMap(vocab.specialToken) -- vocab.stops
    new GrammarSampler(vocab, CoderToolGrammar.start(tools, forced, multiple, granite, thinking, required), markers)

  def gemma(vocab: GrammarVocabulary, tools: Map[String, GemmaToolGrammar], forced: Option[String], multiple: Boolean,
            required: Boolean, inThought: Boolean = false): ConstrainedSampler =
    val first = if required then GemmaToolGrammar.required(tools) else GemmaToolGrammar.start(tools, forced, inThought)
    val state = if multiple then RepeatedCalls(first, "<|tool_call>", GemmaToolGrammar.afterOpening(tools)) else first
    val markers = GemmaToolGrammar.markers.flatMap(vocab.specialToken).toSet -- vocab.stops
    new GrammarSampler(vocab, state, markers)

/** State belongs to one completion, even when a scheduler pass serves multiple clients.
  * A shortlist suffices only when it contains every legal candidate the sampler needs.
  */
private final class GrammarSampler(vocab: GrammarVocabulary, initial: OutputState, markers: Set[Int]) extends ConstrainedSampler:
  private var state = initial

  /** A complete number can still grow (12, 120, 12.3, 12e3). Other completed values
    * can end immediately without generating a stop token or trailing whitespace.
    */
  def closed: Boolean = state.closed

  def sample(logits: Array[Float], sampler: Sampler): Int =
    def step(id: Int) = if markers(id) then state.special(vocab.bytes(id)) else state.step(vocab.bytes(id))
    def legal(id: Int): Boolean =
      if vocab.stops(id) then state.canStop
      else (vocab.ordinary(id) || markers(id)) && step(id).isDefined

    val first = sampler.few.filter(_ <= 32).flatMap { k =>
      val shortlist = Top.of(logits, Math.min(32, logits.length)).indices.iterator.filter(legal).take(k).toArray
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
