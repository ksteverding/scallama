package scallama

import scallama.model.{GeneratedLens, Input, Lens, LensAsk, LensLayers, LensPlan, LensPositions, LensReading, LensWatch, Transformer, WatchFinding}
import java.util.concurrent.CompletableFuture

/** Readings of a lens ([[scallama.model.Lens]]), asked for by themselves or together with an answer. */
private[scallama] object LensRequests:
  /** The most output projections of a reading that comes with an answer. The requests beside it wait
    * for all of them and for its passes. A projection goes once over the output matrix, which is about a
    * twentieth of a 14B model and a third of the smallest ones. So 256 of them take as long as 13 to
    * 85 steps. This is calculated, not measured. They are counted as if one pass read every position.
    * Each further pass can add one for each layer.
    */
  val MostProjections = 256

  /** The reading of `prompt` and, behind it, the tokens of an answer (`after`), or why there is none. */
  def plan(engine: Engine, prompt: Array[Input], ask: LensAsk, after: Seq[Int] = Nil, most: Int = Int.MaxValue): Either[Rejection, LensPlan] =
    for
      _    <- Lens.refusal(engine.config, ask.matrices).map(why => Rejection.Unsupported(s"the lens does not read ${engine.modelName}: $why")).toLeft(())
      _    <- Either.cond(prompt.forall(_.isToken), (), Rejection.InvalidInput("the lens reads text only: the prompt has an image, a recording or a video in it"))
      _    <- Either.cond(prompt.length <= engine.slotContext, (), Rejection.ContextOverflow(prompt.length, engine.slotContext))
      plan <- Lens.plan(engine.config, ask, prompt, after, most,
                engine.tokenizer.encode(_, parseSpecial = false),
                id => engine.tokenizer.decode(Seq(id))).left.map(Rejection.InvalidInput(_))
    yield plan.copy(
      keep = Option.when(ask.maskPunctuation)(LensCommand.wordFilter(engine.tokenizer)),
      watchText = Option.when(ask.watch.nonEmpty)(LensWatch.TextCheck(engine.tokenizer.isSpecial, ids => engine.tokenizer.decode(ids))),
    )

  /** The place of `word` at every layer and position that `reading` has, in its likeliest spelling there. */
  def places(engine: Engine, ask: LensAsk, reading: LensReading, word: String): Either[Rejection, WatchFinding] =
    val answer = reading.answer.getOrElse(Nil)
    for
      plan    <- plan(engine, Input.tokens(reading.prompt.toArray), ask.copy(top = 1, watch = Seq(word)), answer.dropRight(1))
      places  <- read(engine, plan.copy(within = Int.MaxValue))
      finding <- places.watch.flatMap(_.findings.headOption).toRight(Rejection.InvalidInput(s"'$word' was not looked for"))
    yield finding

  /** What the lens reads by itself. `salt` keeps the prompt from requests with another `cache_salt`. */
  def read(engine: Engine, plan: LensPlan, salt: String = ""): Either[Rejection, LensReading] =
    val reply = new CompletableFuture[Either[Rejection, LensReading]]
    engine.submit(Command.Lens(plan, reply, salt), reply)

  /** The old finish chunk covers the prefix a separate reading could have read. */
  private def prefix(engine: Engine, first: LensPlan, room: Int): Int =
    val layers = first.taps.map(_.layer)
    (1 to room).takeWhile(Lens.projections(engine.config, layers, _) <= MostProjections).length

  /** What a stream reads while the answer is being written. A reading that is to show the whole conversation comes
    * at the end. Until then one layer of it says what the model leans towards, five sixths of the way up. In a reply
    * each of Qwen3 0.6B and Qwen3.5 0.8B nearly all that led there were whole words, and more than half were not yet
    * the word that came. Two thirds of the way up, Qwen3 0.6B still had a quarter of pieces without meaning.
    */
  def writing(engine: Engine, ask: LensAsk): Option[LensAsk] = ask.positions match
    case LensPositions.Generated                          => Some(ask)
    case LensPositions.Conversation(_, reply) if reply > 0 =>
      Lens.layers(engine.config, ask).toOption.map { layers =>
        ask.copy(positions = LensPositions.Generated, layers = Some(LensLayers.Selected(Seq(layers(layers.length * 5 / 6)))), top = 1, watch = Nil)
      }
    case _ => None

  /** Other requests wait for just one position at a time. Limit each step, and keep at most
    * 256 positions for readers of the finish chunk. Later positions still go out as they come.
    */
  def stream(engine: Engine, model: => Transformer, prompt: Array[Input], ask: LensAsk): Either[Rejection, GeneratedLens] =
    if ask.steer.isDefined then Left(Rejection.Unsupported("steering is experimental and only available in 'scallama lens'"))
    else plan(engine, prompt, ask, most = MostProjections).map { first =>
      val room = (engine.slotContext - prompt.length + 1).min(MostProjections)
      GeneratedLens(model, first, prefix(engine, first, room))
    }

  /** Looks at the lens of a completion request before its answer is written. The result reads it once
    * the tokens of the answer are there. Of a long answer it reads the first tokens, as many as the
    * context and [[MostProjections]] allow.
    */
  def beside(engine: Engine, prompt: Array[Input], ask: LensAsk, salt: String): Either[Rejection, (Seq[Int], String) => Either[Rejection, LensReading]] =
    // Each cell is written with its likely tokens and with the token at its position.
    def claimed(plan: LensPlan): LensPlan =
      ResponseMemory.current.foreach(_.charge(ResponseMemory.TokenEntry * plan.taps.length * (plan.top + 1)))
      plan
    val textCheck = LensWatch.TextCheck(engine.tokenizer.isSpecial, ids => engine.tokenizer.decode(ids))
    def delivered(reading: LensReading, answer: Seq[Int], reply: String): LensReading =
      reading.copy(watch = reading.watch.map { report =>
        LensWatch.withReply(report, reply).copy(sampled = Some(engine.tokenizer.decode(answer)))
      })
    def planned(after: Seq[Int] = Nil, most: Int = Int.MaxValue) = plan(engine, prompt, ask, after, most)
    /** Reads a plan over the prompt and `answer`, and keeps which tokens those of the answer are. */
    def over(answer: Seq[Int], plan: LensPlan) = read(engine, plan.copy(chosen = answer.toIndexedSeq), salt)
    if ask.steer.isDefined then Left(Rejection.Unsupported("steering is experimental and only available in 'scallama lens'"))
    else ask.positions match
      // Only the command asks for this. It has no other requests that would wait.
      case LensPositions.Conversation(_, _) => planned().map { _ => (answer, reply) =>
        planned(answer.dropRight(1)).flatMap(over(answer, _)).map { reading =>
          delivered(reading.copy(prompt = reading.prompt.take(prompt.length), answer = Some(answer)), answer, reply)
        }
      }
      case LensPositions.Generated => planned(most = MostProjections).map { first =>
        // The state behind the last input chooses one token more.
        val room  = engine.slotContext - prompt.length + 1
        val most  = prefix(engine, first, room)
        val promptTokens = prompt.toSeq.flatMap(_.fold(Option(_))((_, _) => None))
        (answer, reply) =>
          val shown = answer.take(most)
          if shown.isEmpty then
            val emptyWatch = Option.when(first.watch.nonEmpty)(LensWatch.emptyReport(first.watch, promptTokens, textCheck))
            Right(delivered(LensReading(Nil, Nil, Nil, Some(Nil), watch = emptyWatch, masked = ask.maskPunctuation), answer, reply))
          else planned(shown.dropRight(1)).flatMap(plan => over(shown, claimed(plan))).map { reading =>
            delivered(reading.copy(answer = Some(shown), watch = reading.watch.map(_.shiftPositions(1))), answer, reply)
          }
      }
      case _ => planned(most = MostProjections).map { first =>
        val whole = claimed(first)
        (answer, reply) => read(engine, whole, salt).map(delivered(_, answer, reply))
      }
