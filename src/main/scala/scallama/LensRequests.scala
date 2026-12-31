package scallama

import scallama.model.{Input, Lens, LensAsk, LensPlan, LensPositions, LensReading}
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
      plan <- Lens.plan(engine.config, ask, prompt, after, most).left.map(Rejection.InvalidInput(_))
    yield plan.copy(keep = Option.when(ask.maskPunctuation)(LensCommand.wordFilter(engine.tokenizer)))

  /** What the lens reads by itself. `salt` keeps the prompt from requests with another `cache_salt`. */
  def read(engine: Engine, plan: LensPlan, salt: String = ""): Either[Rejection, LensReading] =
    val reply = new CompletableFuture[Either[Rejection, LensReading]]
    engine.submit(Command.Lens(plan, reply, salt), reply)

  /** Looks at the lens of a completion request before its answer is written. The result reads it once
    * the tokens of the answer are there. Of a long answer it reads the first tokens, as many as the
    * context and [[MostProjections]] allow.
    */
  def beside(engine: Engine, prompt: Array[Input], ask: LensAsk, salt: String): Either[Rejection, Seq[Int] => Either[Rejection, LensReading]] =
    // Each cell is written with its likely tokens and with the token at its position.
    def claimed(plan: LensPlan): LensPlan =
      ResponseMemory.current.foreach(_.charge(ResponseMemory.TokenEntry * plan.taps.length * (plan.top + 1)))
      plan
    plan(engine, prompt, ask, most = MostProjections).map { first =>
      if ask.positions != LensPositions.Generated then
        val whole = claimed(first)
        _ => read(engine, whole, salt)
      else
        // The state behind the last input chooses one token more.
        val room  = engine.slotContext - prompt.length + 1
        val most  = (1 to room).takeWhile(Lens.projections(engine.config, first.taps.map(_.layer), _) <= MostProjections).length
        answer =>
          val shown = answer.take(most)
          if shown.isEmpty then Right(LensReading(Nil, Nil, Nil, Some(Nil)))
          else plan(engine, prompt, ask, shown.dropRight(1)).flatMap(plan => read(engine, claimed(plan), salt)).map(_.copy(answer = Some(shown)))
    }
