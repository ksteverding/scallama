package scallama

import scallama.audio.Lfm3Voice
import scallama.model.{Input, Reading, SourceId}
import scallama.sampling.Sampler
import scallama.tokenizer.Tokenizer
import scala.collection.mutable
import scala.util.Random

/** What a model said: the words it wrote, and the sound of what it spoke.
  *
  * @param steps what it took to make the answer: tokens and frames of speech together
  */
final case class Spoken(text: String, samples: Array[Float], rate: Int, promptTokens: Int, steps: Int, finish: FinishReason):
  def seconds: Double = samples.length.toDouble / rate

/** That a request is answered in speech.
  *
  * @param continuing whether this is a turn of a conversation, which goes on in words when
  *                   the speech is over; a text that is only read out ends there
  * @param onSound    is given the sound as it is made, a stretch of samples at a time, on the
  *                   engine thread
  */
private final case class Aloud(continuing: Boolean, onSound: Array[Float] => Unit)

/** A streaming exchange owns each new block. Other callers also receive the whole waveform. */
private final class SpeechOutput(continuing: Boolean, onSound: Array[Float] => Unit):
  private val blocks = mutable.ArrayBuffer.empty[Array[Float]]
  private val memory = ResponseMemory.current
  val aloud: Aloud = OutputHandover.current match
    case Some(ring) => Aloud(continuing, samples => ring.offer(ResponsePart.Sound(samples)))
    case None => Aloud(continuing, samples => {
      memory.foreach(_.charge(128L + 48L * samples.length))
      blocks += samples
      Job.delivering(onSound(samples))
    })
  def samples: Array[Float] = blocks.toArray.flatten

/** The tokens with which LFM3-Audio moves between writing and speaking. */
private final case class SpeechTokens(audioStart: Int, mixedStart: Int, textEnd: Int, turnEnd: Int)

private object SpeechTokens:
  def of(tokenizer: Tokenizer): Option[SpeechTokens] =
    for
      audio <- tokenizer.specialToken("<|audio_start|>")
      mixed <- tokenizer.specialToken("<|mixed_start|>")
      text  <- tokenizer.specialToken("<|text_end|>")
      turn  <- tokenizer.specialToken("<|im_end|>")
    yield SpeechTokens(audio, mixed, text, turn)

/** One answer of a model that speaks, step by step: where the language model writes, a token
  * is drawn from its scores; where it speaks, the voice draws a frame of codes from its state
  * and hands back what the model is to read in place of a token. As llama.cpp runs it (MIT
  * License; see NOTICE). The sound of the frames is made while the answer goes on.
  *
  * After `<|audio_start|>` everything is speech until the voice says it is over. After
  * `<|mixed_start|>` words and speech take turns, six tokens and twelve frames at a time,
  * until the words end with `<|text_end|>`; then the rest is spoken.
  *
  * @param opening the last input of the prompt, which says what the answer begins as
  */
private final class Talk(speaker: Voice, marks: SpeechTokens, opening: Input, aloud: Aloud, sampler: Sampler, seed: Option[Long]):
  import Talk.*

  private val voice    = speaker
  private val random   = seed.fold(new Random)(new Random(_))
  private val frames   = mutable.ArrayBuffer.empty[Array[Int]]
  /** The frames whose sound has not been made yet. */
  private val unheard  = mutable.ArrayBuffer.empty[Array[Int]]
  private lazy val sounding = speaker.sounding()

  /** Where an answer is: what it is made of, and inside a stretch of words and speech taking
    * turns, how many slots the present block has left, whether it is speech, and whether
    * the words are finished.
    */
  private final case class Turn(mode: Mode, left: Int, speaking: Boolean, wordsDone: Boolean):
    def writes: Boolean = mode == Mode.Words || (mode == Mode.Both && !speaking)

  private var turn = Turn(
    opening.fold(token => if token == marks.audioStart then Mode.Speech else if token == marks.mixedStart then Mode.Both else Mode.Words)((_, _) => Mode.Words),
    TextBlock, speaking = false, wordsDone = false,
  )

  /** These tokens switch between writing and speaking even if listed as tokenizer stops. */
  def speechMarker(token: Int): Boolean = token == marks.audioStart || token == marks.mixedStart || token == marks.textEnd

  /** The next step of the answer, from the model's `logits` behind what it read last or,
    * where it speaks, from its `state` there.
    */
  def next(logits: Array[Float], state: () => Array[Float]): Step =
    val taking = turn.mode == Mode.Both
    val step =
      if turn.writes then
        val drawn = sampler.sample(logits)
        // An answer that was asked for in speech is not over before any of it was spoken:
        // where the model would end its turn behind a word or two, its words end instead,
        // and it speaks them. (llama.cpp lets such an answer end, without a sound.)
        val token = if taking && drawn == marks.turnEnd && frames.isEmpty && !turn.wordsDone then marks.textEnd else drawn
        // The end of the turn ends the answer, and so does the end of the words outside a stretch of both.
        if token == marks.turnEnd || (!taking && token == marks.textEnd) then Step.Over(Some(token))
        else
          if !taking && token == marks.audioStart then turn = turn.copy(mode = Mode.Speech)
          else if !taking && token == marks.mixedStart then turn = Turn(Mode.Both, TextBlock, speaking = false, wordsDone = false)
          else if taking && token == marks.textEnd then turn = turn.copy(speaking = true, wordsDone = true)
          Step.Word(token)
      else
        val frame = draw(state())
        val over  = frame.contains(voice.endCode)
        // Read out, a text ends with its speech; a turn of a conversation goes on in words.
        if over && !aloud.continuing then Step.Over(None)
        else
          if over then turn = turn.copy(mode = Mode.Words)
          else
            frames += frame
            unheard += frame
          if over || unheard.length == Stretch then voiced()
          Step.Frame(speaker.said(if over then Array.fill(voice.codebooks)(voice.endCode) else frame))
    // A slot of a stretch of both counts down its block, until the words are finished.
    if !step.ended && taking && !turn.wordsDone then
      if turn.left > 1 then turn = turn.copy(left = turn.left - 1)
      else
        if turn.speaking then voiced()
        turn = turn.copy(left = if turn.speaking then TextBlock else SpeechBlock, speaking = !turn.speaking)
    step

  /** Makes the sound of the frames that have none yet, and gives it on. */
  private def voiced(): Unit =
    if unheard.nonEmpty then
      val before = frames.length - unheard.length
      val fresh  = unheard.toArray.flatten
      unheard.clear()
      aloud.onSound(sounding.more(fresh, before))

  /** Ends the answer: the sound that is still to come is given on. */
  def close(): Unit =
    voiced()
    if frames.nonEmpty then aloud.onSound(sounding.end())

  /** A frame of codes for the model's `state`: the codebooks in a random order, a few after
    * each pass of the code head, which sees the ones drawn before.
    */
  private def draw(state: Array[Float]): Array[Int] =
    val order = random.shuffle((0 until voice.codebooks).toVector)
    val known = Array.fill(voice.codebooks)(-1)
    Lfm3Voice.Schedule.scanLeft(0)(_ + _).sliding(2).foreach { case Seq(from, until) =>
      val scores = speaker.propose(state, known)
      for cb <- order.slice(from, until) do
        val ofCodebook = java.util.Arrays.copyOfRange(scores, cb * voice.codes, (cb + 1) * voice.codes)
        // Speech that has not begun cannot be over. (Behind a few words alone the model
        // rates the end almost as high as a beginning, and would often say nothing: in
        // llama.cpp, which has no such rule, one short answer in three has no sound.)
        if frames.isEmpty then ofCodebook(voice.endCode) = Float.NegativeInfinity
        known(cb) = code(ofCodebook, cb)
    }
    known

  /** A code of codebook `cb` by its scores: the codes the codebook took in the last frames
    * count for less, and the code is drawn among the best at the voice's temperature.
    */
  private def code(scores: Array[Float], cb: Int): Int =
    if voice.penalty > 1f then
      for c <- frames.takeRight(voice.penaltyFrames).map(_(cb)).distinct do scores(c) = if scores(c) > 0f then scores(c) / voice.penalty else scores(c) * voice.penalty
    if voice.temperature <= 0f then argMax(scores)
    else
      // The best `topK` and whatever scores as much as the last of them.
      val least  = if voice.topK > 0 && voice.topK < scores.length then scores.sorted.apply(scores.length - voice.topK) else Float.NegativeInfinity
      val most   = scores.max
      val shares = scores.map(s => if s < least then 0.0 else Math.exp((s - most).toDouble / voice.temperature))
      val drawn  = random.nextDouble() * shares.sum
      val ends   = shares.scanLeft(0.0)(_ + _).tail
      Option(ends.indexWhere(drawn <= _)).filter(_ >= 0).getOrElse(scores.length - 1)

private object Talk:
  /** A step of an answer: a token the model wrote, a frame it spoke (as what it reads of the
    * frame in place of a token), or the end.
    */
  enum Step:
    case Word(token: Int)
    case Frame(heard: Array[Float])
    case Over(token: Option[Int])

    def ended: Boolean = this match
      case Over(_) => true
      case _       => false

  /** Frames whose sound is made in one go while speech goes on: about half a second. */
  private val Stretch = 6

  /** What an answer is made of at a point: words, speech, or both taking turns. */
  private enum Mode:
    case Words, Speech, Both

  /** Tokens and frames at a time where words and speech take turns. */
  private val TextBlock   = 6
  private val SpeechBlock = 12

  /** The source of the rows the voice feeds back to the model; its one row is the latest.
    * The sources of prompts have other numbers.
    */
  val Fed: SourceId = SourceId(0, Reading.InOrder)
