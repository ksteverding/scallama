package scallama

import scallama.sampling.SamplingParams
import scallama.tokenizer.{Media, Message, Role, Segment}

/** What was noted of a part of a long video. */
final case class PartNote(part: Segment, text: String)

/** The answer to a question about a long video that was looked at part by part.
  *
  * @param notes  what was noted of every part, in order: an index of the video
  * @param looked the parts looked at again for the question, counted from one and in the
  *               order of the video
  * @param found  what was seen on each second look, in the same order
  * @param finish why the final answer ended
  */
final case class VideoAnswer(answer: String, notes: Seq[PartNote], looked: Seq[Int], found: Seq[String], finish: FinishReason = FinishReason.Stop):
  require(looked.size == found.size, "each video revisit must have one observation")

/** A long video is looked at part by part. A video that does not fit a model's context can only
  * be shown whole in small or few frames. Here every part is shown as a short video is, and a
  * note is kept of it. The notes are an index. For a question, the model says which parts it
  * has to see again, looks at those with the question in mind, and answers from what it saw
  * there and from the notes. Notes are kept for the same sampling plan.
  */
private final class Watching(engine: Engine):
  import Watching.*

  private val kept = Lru[NoteKey, Seq[PartNote]](KeptVideos)

  /** The most tokens of notes one prompt is given. */
  private val room = engine.slotContext / 2

  private def tokens(text: String): Int = engine.tokenizer.encode(text).length

  private def asked(text: String, video: Option[Media], most: Int): Either[Rejection, CompletionResult] =
    val message = Message(Role.User, video.fold("")(_ => Message.MediaMark) + Message.plain(text), media = video.toSeq)
    val allowed = video.flatMap(_ => Preparation.current).fold[Either[String, Unit]](Right(()))(_.part())
    def complete = engine.complete(CompletionRequest(Prompt.Chat(Seq(message)), SamplingParams.Greedy, maxTokens = most))()
    allowed.left.map(Rejection.InvalidInput(_)).flatMap(_ => Preparation.current.fold(complete)(_.temporary(complete)))

  /** The notes on every part of `video`, made now unless they are kept. `onNote` is told of
    * each note as it is made.
    */
  def notes(video: Array[Byte], onNote: (Int, PartNote) => Unit): Either[Rejection, Seq[PartNote]] =
    val name = NoteKey(digest(video), Preparation.current.map(p => SamplingRoom(p.pixelRoom, p.samplesLeft, p.limits.frameBytes)))
    kept.synchronized(kept.get(name)).fold {
      engine.videoParts(video).flatMap { parts =>
        // All notes together must fit one prompt, so a video of many parts gets shorter notes.
        val each = Math.clamp(room.toLong / parts.length, ShortestNote, LongestNote)
        // Each part, and each closer look after the parts, gets an equal share of the pixels left.
        val looks = Preparation.current.fold(0)(p => Math.clamp(p.partsLeft - parts.length, 0, MostLooks))
        parts.zipWithIndex.traverse { (part, i) =>
          val prompt = s"This is a part of a longer video, from ${clock(part.from)} to ${clock(part.until)}. Write a note on it for an index of the " +
            s"video, in at most ${each / 2} words, as keywords: the words and numbers written on screen, exactly as written, the main colours, " +
            "and what happens. No sentences, no introduction."
          Preparation.sharingPixels(parts.length - i + looks)(Preparation.forNote(asked(prompt, Some(Media.Video(video, Some(part))), each))).map { reply =>
            val note = PartNote(part, reply.text.linesIterator.map(_.trim).filter(_.nonEmpty).mkString(" "))
            onNote(i + 1, note)
            note
          }
        }
      }.map[Seq[PartNote]] { made =>
        kept.synchronized(kept.put(name, made))
        made
      }
    } { saved =>
      Either.cond(Preparation.current.forall(_.limits.videoParts >= saved.size), saved, Rejection.InvalidInput("video exceeds the request video parts limit"))
    }

  private def line(notes: Seq[PartNote], i: Int): String = s"Part ${i + 1} (${clock(notes(i).part.from)} to ${clock(notes(i).part.until)}): ${notes(i).text}"

  /** The parts among `candidates` to look at again for `question`, the most useful first. Notes
    * that do not fit one prompt are asked about group by group. Then the chosen ones are asked
    * about together.
    */
  private def chosen(notes: Seq[PartNote], candidates: Seq[Int], question: String): Either[Rejection, Seq[Int]] =
    val lines = candidates.map(i => i -> line(notes, i)).toMap
    select(candidates, room, i => tokens(lines(i))) { group =>
      val prompt = s"These are notes on parts of a video, in order.\n\n${group.map(lines).mkString("\n")}\n\nQuestion about the video: $question\n\n" +
        s"Which parts have to be looked at again, more closely, to answer it? Name as few as possible, often one is enough, and at most $MostLooks. " +
        "Reply with their numbers, the most useful first, separated by commas, and nothing else."
      asked(prompt, None, 24).map(reply => Numbers.findAllIn(reply.text).flatMap(_.toIntOption).map(_ - 1).filter(group.contains).toSeq.distinct.take(MostLooks))
    }

  /** One closer look for each distinct time in the video, up to the limit on closer looks. */
  private def timed(notes: Seq[PartNote], times: Seq[Double]): Seq[Look] =
    times.distinct.flatMap { time =>
      notes.indices.find(i => time >= notes(i).part.from && time < notes(i).part.until).map { i =>
        val from = Math.max(0.0, time - Moment / 2)
        Look(i, Segment(from, Moment.min(notes.last.part.until - from)), s"Around ${clock(time)}")
      }
    }.take(MostLooks)

  /** The times `question` names, in seconds. */
  private def times(question: String): Seq[Double] =
    (Clock.findAllMatchIn(question) ++ Spelled.findAllMatchIn(question)).toSeq.sortBy(_.start)
      .map(m => m.group(1).toInt * 60.0 + Option(m.group(2)).fold(0)(_.toInt))

  /** The parts whose notes have the most of what `question` names. These are its words in
    * capitals or in quotation marks and its numbers, as far as few notes have them.
    */
  private def worded(notes: Seq[PartNote], question: String): Seq[Int] =
    val texts = notes.map(_.text.toLowerCase)
    // A time is not a number that a note would have.
    val named = Names.findAllMatchIn(Spelled.replaceAllIn(Clock.replaceAllIn(question, " "), " ")).flatMap(m => Option(m.group(1)).orElse(Option(m.group(2))).orElse(Option(m.group(0)))).map(_.toLowerCase).toSeq.distinct
    val rare  = named.filter { word =>
      val having = texts.count(_.contains(word))
      having > 0 && having <= Math.max(2, notes.length / 20)
    }
    notes.indices.map(i => i -> rare.count(texts(i).contains)).filter(_(1) > 0).sortBy((i, hits) => (-hits, i)).map(_(0)).take(MostLooks - 1)

  /** The answer to `question` about `video`. */
  def answer(video: Array[Byte], question: String, onNote: (Int, PartNote) => Unit): Either[Rejection, VideoAnswer] =
    for
      all    <- notes(video, onNote)
      // Where the question names a time, or something that few notes have, that says which
      // parts to look at. The model is asked only where the question does not. (Its choice
      // among many notes is less certain, and a part that has nothing to do with the question
      // misleads the answer.)
      named   = times(question)
      moments = timed(all, named)
      told    = (moments.map(_.index) ++ worded(all, question)).distinct.take(MostLooks)
      roomForLooks = Preparation.current.fold(MostLooks)(_.partsLeft.min(MostLooks))
      picked <- if roomForLooks == 0 || told.nonEmpty then Right(told) else chosen(all, all.indices, question)
      looks   = (if moments.nonEmpty then moments else picked.map(i => Look(i, all(i).part, s"Part ${i + 1}")))
                  .take(roomForLooks).sortBy(visit => (visit.index, visit.part.from))
      seen   <- looks.zipWithIndex.traverse((visit, k) => Preparation.sharingPixels(looks.length - k)(look(video, visit.part, visit.name)))
      // The notes that fit: first those of the parts looked at and the parts around them,
      // then the others in order. Where the question itself said where to look, the notes on
      // the rest of the video only distract.
      selected = (told ++ looks.map(_.index)).distinct
      near    = moments.map(_.index) ++ selected.flatMap(i => Seq(i - 1, i, i + 1)).filter(all.indices.contains)
      others  = if told.nonEmpty then Nil else all.indices
      fitting = (near ++ others).distinct.scanLeft((0, -1))((sum, i) => (sum(0) + tokens(line(all, i)), i)).tail.takeWhile(_(0) <= room).map(_(1)).sorted
      prompt  = s"A video is ${clock(all.last.part.until)} long and has ${all.length} parts. Notes on " + (if told.nonEmpty then "some of its parts" else "its parts, in order") +
                  s":\n\n${fitting.map(line(all, _)).mkString("\n")}\n\n" +
                  (if seen.isEmpty then "" else s"Seen on looking at parts again, more closely:\n${seen.mkString("\n")}\n\n") +
                  s"Question: $question${named.map(t => f" (${clock(t)} is second $t%.0f.)").mkString}\n\nAnswer from the notes" +
                  (if seen.isEmpty then "." else " and from what was seen on looking again; where they differ, what was seen on looking again is right.") + " Be brief."
      said   <- asked(prompt, None, LongestAnswer)
    yield VideoAnswer(said.text.trim, all, looks.map(_.index + 1), seen, said.finish)

  /** What a segment of the video shows on a second look, at more length than a note. The
    * model is not told the question: a part cannot know what the other parts show, and a
    * model that is asked the question answers it.
    */
  private def look(video: Array[Byte], part: Segment, name: String): Either[Rejection, String] =
    val (from, until) = (clock(part.from), clock(part.until))
    // The times as the frames write them, in seconds, in addition to minutes and seconds.
    val prompt = f"This is a part of a longer video: what it shows from $from to $until, that is from second ${part.from}%.0f to second ${part.until}%.0f.\n\n" +
      "Describe closely what is on screen, in the order in which it appears: every word and number exactly as written, the colours, and the " +
      "second at which each appears or changes. Only what is seen, in a few sentences."
    asked(prompt, Some(Media.Video(video, Some(part))), LongestLook).map(found => s"$name ($from to $until): ${found.text.linesIterator.map(_.trim).filter(_.nonEmpty).mkString(" ")}")

private object Watching:
  private case class Look(index: Int, part: Segment, name: String)

  def select(candidates: Seq[Int], room: Int, unitsOf: Int => Int)
      (rank: Seq[Int] => Either[Rejection, Seq[Int]]): Either[Rejection, Seq[Int]] =
    val lengths = candidates.iterator.map(i => i -> unitsOf(i)).toMap
    def round(parts: Seq[Int], remaining: Int): Either[Rejection, Seq[Int]] =
      // Pack consecutive notes up to the context allowance. A long note stands alone.
      val groups = Vector.newBuilder[Vector[Int]]
      val (last, _) = parts.foldLeft((Vector.empty[Int], 0L)) { case ((group, used), i) =>
        val size = lengths(i)
        if group.nonEmpty && used + size > room then
          groups += group
          (Vector(i), size.toLong)
        else (group :+ i, used + size)
      }
      val batches = (groups += last).result()
      if batches.size > remaining then Left(Rejection.InvalidInput(s"video selection exceeds $SelectionQuestions model questions"))
      else batches.traverse(rank).flatMap { ranked =>
        val found = ranked.flatten
        if batches.size == 1 || found.size <= MostLooks then Right(found)
        else if found.size == parts.size then
          // No group ruled anything out. Take the highest-ranked choices across all groups.
          Right((0 until MostLooks).flatMap(k => ranked.flatMap(_.lift(k))).take(MostLooks))
        else round(found.sorted, remaining - batches.size)
      }
    round(candidates, SelectionQuestions)

  private val SelectionQuestions = 16

  // The engine fixes the model, context and layout of the parts. Starting with these
  // allowances reproduces the sampling plan of every part, including what earlier parts
  // consumed.
  private case class SamplingRoom(pixels: Long, samples: Long, frameBytes: Long)
  private case class NoteKey(file: String, sampling: Option[SamplingRoom])

  /** The number of videos whose notes are kept. */
  private val KeptVideos = 8

  /** The most parts that are looked at again for a question. */
  private val MostLooks = 3

  /** Token limits: the least and the most tokens of a note, the most tokens of what is said on
    * a second look, and the most tokens of an answer.
    */
  private val ShortestNote  = 24
  private val LongestNote   = 96
  private val LongestLook   = 160
  val LongestAnswer = 300

  /** How many seconds are looked at around a time that a question names. */
  private val Moment = 4.0

  private val Numbers = "\\d+".r
  /** A phrase in quotation marks, a word in capitals, a word that begins with a capital inside
    * a sentence, or a number.
    */
  private val Names   = "\"([^\"]{2,})\"|'([^']{2,})'|\\b\\p{Lu}{2,}\\b|(?<=[\\p{L},;] )\\p{Lu}\\p{Ll}{2,}|\\b\\d{2,}\\b".r
  private val Clock   = "\\b(\\d{1,3}):(\\d\\d)\\b".r
  private val Spelled = "\\b(\\d{1,3}) ?min(?:utes?|s)?(?: (?:and )?(\\d{1,2}) ?s(?:ec(?:onds?|s)?)?)?".r

  /** A time as minutes and seconds. */
  def clock(seconds: Double): String = f"${(seconds / 60).toInt}%d:${Math.floor(seconds % 60).toInt}%02d"
