package scallama.decision

import scallama.model.{Asked, Input, Offered, Sources, Transformer}

/** Where a model's scores for the options of a question are, once it has read the prompt. */
enum Reading:
  /** After the last token, per option, the highest logit of the tokens that say it: its
    * letter, or the ways one writes yes.
    */
  case Labels(tokens: Seq[Seq[Int]])

  /** The model's projected state at the token that ends each option (the positions `ends` in
    * the prompt), held against its state at the last token: see [[Reading.pointed]].
    */
  case Markers(ends: Seq[Int])

  /** What the model's own decision head, asked for questions of kind `kind`, gives at the
    * token that stands for each option (the positions `at`).
    */
  case Scored(at: Seq[Int], kind: Int)

  /** One prompt holds every question and option of the request, and the model's head scores
    * them together. `mine` are the options of this question among all of them, in the order
    * the request gave them.
    */
  case Joint(questions: Seq[Asked], options: Seq[Offered], mine: Seq[Int])

object Reading:
  /** How much the last of `states` of `width` points at each of the rows `ends`: the
    * first half of the last state times the second half of an option's, over the root of the
    * half width.
    */
  def pointed(states: Array[Float], width: Int, ends: Seq[Int]): Seq[Double] =
    val half    = width / 2
    val pointer = states.length - width
    ends.map(end => (0 until half).map(d => states(pointer + d).toDouble * states(end * width + half + d)).sum / Math.sqrt(half))

/** A question as a model is asked it: the tokens of its prompt and where the answer is.
  *
  * @param stated how many of the tokens any question about the same state begins with
  * @param media  rows of images or of a recording that the model reads before the tokens
  */
final case class Ask(tokens: Array[Int], reading: Reading, stated: Int, media: Array[Input] = Array.empty):
  /** Everything the model reads for the question. */
  def inputs: Array[Input] = if media.isEmpty then Input.tokens(tokens) else media ++ Input.tokens(tokens)

  def length: Int = media.length + tokens.length

  /** The first position that has to be evaluated for this question itself: before it, a
    * prompt may be shared with other questions.
    */
  def firstRead: Int = reading match
    case Reading.Labels(_)     => tokens.length - 1
    case Reading.Markers(ends) => ends.min
    case Reading.Scored(_, _)  => 0
    case Reading.Joint(_, _, _) => 0

object Ask:
  /** The model's scores for the options of each question, read on `session`. What the prompts
    * begin with alike (the state they are about, at least) is read once, with the first question:
    * the session goes back to the end of it for every other, and for a later request about the
    * same state. A model that reads a text as a whole (`whole`) reads every prompt from its
    * beginning.
    */
  def scores(session: Transformer#Session, asks: Seq[Ask], whole: Boolean = false, sources: Sources = Sources.none): Seq[Seq[Double]] =
    scallama.EmbeddingCancellation.check()
    asks.head.reading match
      case Reading.Joint(questions, options, _) =>
        // The questions share one prompt, which is read once.
        val all = session.jointScores(asks.head.tokens, questions, options)
        asks.map(_.reading match
          case Reading.Joint(_, _, mine) => mine.map(all)
          case other                     => throw IllegalStateException(s"a joint prompt read as $other"))
      case _ => apart(session, asks, whole, sources)

  /** The input tokens `asks` are asked with: each question's own prompt is counted, so a shared
    * prefix counts in every one, while a joint prompt is counted once.
    */
  def tokens(asks: Seq[Ask]): Int = asks.head.reading match
    case _: Reading.Joint => asks.head.tokens.length
    case _                => asks.iterator.map(_.length).sum

  /** Every question from a prompt of its own. */
  private def apart(session: Transformer#Session, asks: Seq[Ask], whole: Boolean, sources: Sources): Seq[Seq[Double]] =
    val first = asks.head.tokens
    val shared = asks match
      case _ if whole => 0
      case Seq(only)  => Math.min(only.stated, only.firstRead)
      case several    => several.map(ask => Math.min(first.zip(ask.tokens).takeWhile(_ == _).length, ask.firstRead)).min
    val alike = Input.tokens(first.take(shared))
    asks.map { ask =>
      scallama.EmbeddingCancellation.check()
      // After the first question the session goes back to the end of what they share.
      val unread = alike.drop(session.truncate(session.commonPrefix(alike)))
      val rest   = Input.tokens(ask.tokens.drop(shared))
      ask.reading match
        case Reading.Labels(tokens) =>
          val logits = session.evalMarking(unread, rest)
          tokens.map(_.map(logits(_).toDouble).max)
        case Reading.Markers(ends) =>
          val states = session.statesMarking(unread, rest)
          Reading.pointed(states, states.length / rest.length, ends.map(_ - shared))
        // The head reads a prompt as a whole, with what comes before its words.
        case Reading.Scored(at, kind) => session.headScores(ask.media ++ rest, kind, at.map(_ - shared + ask.media.length), sources)
        case joint: Reading.Joint     => throw IllegalStateException(s"a joint prompt among others: $joint")
    }
