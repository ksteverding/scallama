package scallama.simulation

import scala.collection.mutable.ArrayBuffer
import scala.concurrent.duration.*
import scala.util.{Failure, Success, Try, Using}
import scallama.PrefixForks
import scallama.Fixtures.relativeError
import scallama.backend.{CheckingCpu, KvLost}
import scallama.gguf.GgufFile
import scallama.model.{ContextOverflow, Fork, Input, LayerSplit, Sources, Transformer}
import scallama.properties.Draw

/** Whatever is done to sequences side by side (read in any pieces, marked, cut back, begun with what another has read,
  * checked by pairs, read together, failed in the middle of a pass), each goes on as a new one does that reads the same text. What is
  * refused changes nothing.
  */
class DrawnSessionsSuite extends munit.FunSuite:
  override val munitTimeout = 5.minutes
  private val Steps = 14

  private def tokens(ids: Seq[Int]): Array[Input] = Input.tokens(ids.toArray)

  /** One run on `model`: what is wrong first, with what was done before it. */
  private def wrong(model: Transformer, longest: Int, draw: Draw, gave: () => Unit, broke: () => Unit)(cpu: CheckingCpu): Option[String] =
    // Behind this length a model with chosen keys keeps more than the keys themselves.
    val edge     = model.config.indexer.map(_.exactUntil).filter(_ < longest).toSeq.flatMap(end => Seq(end, end + 1))
    val contexts = Vector.fill(3)(draw.pick(if edge.isEmpty || draw.chance(50) then Seq(48, 100, 180) else edge).min(longest))
    // Some begin with room for a few rows, so that memory has to be found on the way.
    // Some of those forget their oldest rows where they are full, if the model can do that.
    val slots    = contexts.map { length =>
      model.newSession(length, paged = false, first = if draw.chance(50) then 16.min(length) else length, cuts = draw.chance(30), pages = false)
    }
    val texts    = Array.fill(slots.size)(Vector.empty[Int])
    val done     = ArrayBuffer.empty[String]
    val forks    = PrefixForks[model.type](model)(ArrayBuffer.empty)
    def said(n: Int)      = Vector.fill(n)(draw.below(model.config.vocabSize.min(26)))
    def room(slot: Int)   = contexts(slot) - texts(slot).size + slots(slot).cutAway
    def ahead(slot: Int)  = if slots(slot).slides then 2 * contexts(slot) - texts(slot).size else room(slot)
    /** Layers that read each sequence by itself join any two; the others only two that both choose among their keys, or neither. */
    def join(a: Int, b: Int) = model.config.nemo.isDefined || model.config.choosesBlocks(contexts(a)) == model.config.choosesBlocks(contexts(b))
    def some(most: Int)   = draw.nearSeam(1, most, Seq(1, 4, 16, 32, 64))

    /** What follows the slot's text in a sequence that has read nothing else. */
    def fresh(slot: Int): Array[Float] = Using.resource(model.newSession(contexts(slot)))(_.eval(tokens(texts(slot))).clone)
    /** One that has forgotten rows says something else, until it begins anew. */
    def follows(slot: Int, scores: Array[Float]): Option[String] = Option.when(slots(slot).cutAway == 0)(relativeError(scores, fresh(slot)))
      .filterNot(_ <= 1e-3).map(off => s"slot $slot goes on $off off after ${texts(slot).size} tokens")
    def placed(slot: Int): Option[String] =
      Option.when(slots(slot).position != texts(slot).size)(s"slot $slot is at ${slots(slot).position} and not at ${texts(slot).size}")

    /** What follows `more`, read in as many passes as a sequence needs that forgets rows on the way. */
    def feed(slot: Int, more: Vector[Int]): Array[Float] =
      val n      = if slots(slot).slides then slots(slot).passRoom(slots(slot).position, more.size) else more.size
      val scores = slots(slot).eval(tokens(if n > 0 then more.take(n) else more))
      if 0 < n && n < more.size then feed(slot, more.drop(n)) else scores

    def read(slot: Int): Option[String] =
      val more = said(some(ahead(slot)))
      val cuts = (0 +: Seq.fill(draw.below(3))(draw.below(more.size)) :+ more.size).distinct.sorted
      done += s"slot $slot reads ${more.size} in pieces up to ${cuts.tail.mkString(", ")}"
      val scores = cuts.zip(cuts.tail).map((from, until) => feed(slot, more.slice(from, until))).last
      texts(slot) ++= more
      follows(slot, scores)

    /** A step of the pass fails, or the cache is lost while it is made larger, or there is no memory to make it larger.
      * The sequence keeps a beginning of its text or nothing.
      */
    def broken(slot: Int): Option[String] =
      val more  = said(some(ahead(slot)))
      val steps = draw.below(40)
      val full  = draw.chance(30)
      Try(if full then cpu.refusing(feed(slot, more).clone) else cpu.breaking(steps)(feed(slot, more).clone)) match
        case Success(scores) =>
          done += s"slot $slot reads ${more.size}${if full then " while the card has no memory left" else ""}"
          texts(slot) ++= more
          follows(slot, scores)
        case Failure(_: ContextOverflow) if full =>
          texts(slot) = (texts(slot) ++ more).take(slots(slot).position)
          None
        case Failure(_: CheckingCpu.Broke | _: KvLost) if !full =>
          broke()
          val left = slots(slot).truncate(slots(slot).position)
          done += s"slot $slot fails after $steps steps of reading ${more.size} and keeps $left"
          texts(slot) = (texts(slot) ++ more).take(left)
          None
        case Failure(e) => Some(s"raised $e")

    def together(a: Int, b: Int): Option[String] =
      // One of them may have no room for its part, or only one of them chooses among its keys: then neither has read anything.
      val each  = model.maxBatch / 2
      val parts = Seq(a, b).map(slot => slot -> said(if room(slot) < each && draw.chance(40) then room(slot) + 1 else some(room(slot).min(each))))
      done += s"slots $a and $b read ${parts.map(_._2.size).mkString(" and ")} together"
      Try(model.evalTogether(parts.map((slot, more) => slots(slot) -> tokens(more))).map(_.clone)) match
        case Success(scores) =>
          for (slot, more) <- parts do texts(slot) ++= more
          parts.zip(scores).flatMap { case ((slot, _), one) => follows(slot, one) }.headOption
        case Failure(_) if parts.exists((slot, more) => more.size > room(slot)) || !join(a, b) => None
        case Failure(e) => Some(s"raised $e")

    def cut(slot: Int): Option[String] =
      val keep = draw.below(texts(slot).size + 1)
      done += s"slot $slot is cut to $keep"
      val left = slots(slot).truncate(keep)
      texts(slot) = texts(slot).take(left)
      Option.when(left > keep)(s"slot $slot kept $left")

    /** Drafts of one or two sequences are read at once with the scores behind each token, and only their beginnings stay. */
    def draft(among: Seq[Int]): Option[String] =
      val parts = among.map { slot =>
        val words = said(draw.between(2, room(slot).min(if among.size == 1 && draw.chance(30) then 32 else 8)))
        (slot, words, draw.between(1, words.size))
      }
      done += parts.map((slot, words, keep) => s"slot $slot checks a draft of ${words.size} and keeps $keep").mkString(", ")
      val scores = model.evalTogetherEach(parts.map((slot, words, _) => slots(slot) -> tokens(words)), Sources.none, parts.map(_(1).size), None, () => ())
        .map(_.collect { case row: Array[Float] => row.clone })
      parts.zip(scores).flatMap { case ((slot, words, keep), rows) =>
        val before = texts(slot).size
        texts(slot) ++= words
        val whole = texts(slot)
        // The draft is decided before anything else is read.
        val left = slots(slot).truncate(before + keep)
        Option.when(left > before + keep)(s"slot $slot kept $left").orElse(follows(slot, rows.last)).orElse {
          texts(slot) = whole.take(left)
          Option.when(left == before + keep)(rows(keep - 1)).flatMap(follows(slot, _))
        }
      }.headOption

    def pair(slot: Int): Option[String] =
      val two = said(2)
      done += s"slot $slot checks a pair and keeps one"
      val before = texts(slot).size
      val left = slots(slot).checkPair(two.toArray)(_ => slots(slot).truncate(before + 1))
      texts(slot) = (texts(slot) ++ two).take(left)
      None

    def fork(from: Int, to: Int): Option[String] =
      // A sequence gives what it has read up to a mark.
      val mark = if draw.chance(25) then 0 else
        done += s"slot $from is marked"; slots(from).mark()
        texts(from).size
      val off    = if room(from) > 0 && draw.chance(60) then read(from) else None
      off.orElse(begin(from, to, texts(from).take(draw.between(mark.max(1), texts(from).size))))

    def begin(from: Int, to: Int, shared: Vector[Int]): Option[String] =
      val words  = (shared ++ said(draw.between(1, 9))).take(contexts(to))
      val prompt = tokens(words)
      done += s"slot $to begins a prompt of ${prompt.length}, of which slot $from has read ${shared.size}"
      val target = slots(to)
      val kept   = target.truncate(target.commonPrefix(prompt).min(prompt.length - 1))
      // Without any memory either there is room already or the sequence stays as it was.
      val short  = draw.chance(40)
      if short then done += "  while the card has no memory left"
      def asked  = forks.borrow(target, prompt, kept, slots)
      val had    = if short then cpu.refusing(asked) else asked
      texts(to) = words.take(had)
      if had > kept then gave()
      Option.when(had < kept)(s"slot $to had $kept and has $had")

    def step(): Option[String] =
      val slot  = draw.below(slots.size)
      val other = (slot + draw.between(1, slots.size - 1)) % slots.size
      val filled = texts(slot).nonEmpty
      draw.below(15) match
        case 0 if filled                                   => cut(slot)
        case 1 | 2 if filled                               => done += s"slot $slot is marked"; slots(slot).mark(); None
        case 3 | 4 if filled && Fork.possible(model)       => fork(slot, other)
        case 5 if room(slot) > 2 && model.config.goesByStates && filled && slots(slot).canCheckPair => pair(slot)
        case 6 | 7 if room(slot) > 0 && room(other) > 0    => together(slot, other)
        case 10 | 11 if room(slot) > 2 && filled           => draft(Seq(slot))
        case 12 if !model.config.remembers && Seq(slot, other).forall(s => room(s) > 2 && texts(s).nonEmpty) && join(slot, other) => draft(Seq(slot, other))
        case 13 | 14 if ahead(slot) > 0                    => broken(slot)
        case _ if ahead(slot) > 0                          => read(slot)
        case _                                             => cut(slot)

    try
      (1 to Steps).iterator.flatMap(_ => step().orElse(slots.indices.flatMap(placed).headOption)).nextOption()
        // At last each goes on, whatever happened to it and beside it.
        .orElse(slots.indices.iterator.filter(ahead(_) > 0).flatMap(read).nextOption())
        .map(why => s"$why\n  contexts ${contexts.mkString(", ")}\n  ${done.mkString("\n  ")}")
    finally slots.foreach(_.close())

  /** On one processor, and with the layers divided between two of them where the engine does not refuse that by name. */
  for family <- Family.ofThisPart if !family.cardOnly do
    test(s"each sequence goes on as a new one with its text: ${family.name}") {
      family.open { path =>
        Using.resources(GgufFile.open(path), CheckingCpu(), CheckingCpu(), CheckingCpu()) { (file, alone, first, last) =>
          val whole   = Transformer(alone, file, maxBatch = 64)
          val divided = Try(LayerSplit(file, first, last, cut = 1, batch = 64, context = family.context)) match
            case Failure(_: IllegalArgumentException) => None
            case made                                 => Some(made.get)
          assert(whole.config.trainedContext >= family.context, s"the list says ${family.context} for a file made for ${whole.config.trainedContext}")
          for (model, cpu, on) <- (whole, alone, "one processor") +: divided.map((_, last, "two processors")).toSeq do
            var forks  = 0
            var broken = 0
            val found = (1 to family.cases * 3).iterator
              .flatMap(run => wrong(model, family.context, Draw(run * 7919L + family.name.hashCode), () => forks += 1, () => broken += 1)(cpu).map(why => s"run $run on $on: $why"))
            found.nextOption().foreach(fail(_))
            assert(forks > 0 || !Fork.possible(model), s"no sequence on $on began with what another had read")
            assert(broken > 0, s"no pass on $on failed")
        }
      }
    }
