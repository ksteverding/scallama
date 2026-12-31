package scallama.properties

import scallama.*
import scallama.backend.{CpuBackend, KvParking, KvPages}
import scallama.gguf.GgufFile
import scallama.model.{ParkedRows, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

/** Parking a slot's whole pages and bringing them back into a slot on the CPU backend. The host
  * is a counting one, but its pages hold the real keys and values (copied out of and into the
  * CPU backend's pages) and remember which tokens they were made from. The model is the
  * documented behaviour of `Parking.bringBack` and `ParkedRows.back` over the model of the
  * store (`ParkedModel`): a budgeted, certified, contiguous chain, with the pages it copies
  * and the position and certification the slot ends with. After a restore the slot reads the
  * rest of its prompt, and its logits are those of a fresh sequence that read it all. Every
  * text a slot reads arrives as a prompt, and the model parks what a slot loses where the
  * conversation has come back (`ParkedStore.cameBack`): a later text went on from an earlier one.
  * The model states that rule as the store does, so what it checks is the restore under the
  * rule; the rule itself is `ParkedStoreSuite`'s to hold.
  */
final class RestoreTarget(file: GgufFile, ample: Boolean) extends Target:
  import RestoreTarget.*
  import PrefixTarget.{Text, common, tokensOf, replay}

  private val block = KvPages.BlockSize
  private val Salts = Vector("", "a")

  /** How a request's restore is certified: not at all, to a pass size, or from some length on. */
  enum Rule:
    case All
    case Fixed(pass: Int)
    case FixedFrom(minimum: Int, pass: Int)
    def round: Option[Int => Int] = this match
      case All              => None
      case Fixed(p)         => Some(n => n / p * p)
      case FixedFrom(_, p)  => Some(n => n / p * p)
    def take: Parking.RestoreLimit = this match
      case All              => Parking.RestoreLimit.All
      case Fixed(p)         => Parking.RestoreLimit.Fixed(n => n / p * p)
      case FixedFrom(m, p)  => Parking.RestoreLimit.FixedFrom(m, n => n / p * p)
    def boundary(certified: Int, sibling: Boolean): Option[Int => Int] = this match
      case FixedFrom(m, _) => if sibling && certified >= m then round else None
      case _               => round

  final case class Shape(slots: Int, pagesOfRoom: Int)
  type Setup = Shape

  enum Cmd:
    case Fill(slot: Int, salt: Int, text: Text, certified: Int)
    case Park(slot: Int)
    case Restore(slot: Int, salt: Int, text: Text, rule: Rule)

  final case class Slot(tokens: Vector[Int], salt: Int, fixed: Int)
  type Key = (Int, Vector[Int])
  /** What the prompts after one had behind its last whole page: nothing yet, a page, or different pages. */
  enum Went:
    case Nowhere
    case On(next: Key)
    case Apart
  final case class Ref(slots: Vector[Slot], store: ParkedModel[Key], ends: Map[Key, Went] = Map.empty)

  /** A page of host memory with the real keys and values of one parked page and the tokens they were made from. */
  final class Memory:
    var origin = Vector.empty[Int]
    var k = Vector.empty[Array[Float]]
    var v = Vector.empty[Array[Float]]

  final class Rig(val model: Transformer, val tokenizer: Tokenizer, room: Int):
    val copies = scala.collection.mutable.ArrayBuffer.empty[(Int, Vector[Int])]
    var slot = 0
    val via: KvParking[model.backend.KvCache] = new KvParking[model.backend.KvCache]:
      type Page = Memory
      val pageBytes = PageBytes
      val budget = room * PageBytes
      def allocate(): Option[Memory] = Some(Memory())
      def free(page: Memory): Unit = ()
      def short: Long = 0L
      def out(cache: model.backend.KvCache, page: Int, to: Memory): Unit = cache match
        case kv: CpuBackend.Kv =>
          val plane = kv.paging.get.table(page)
          to.k = plane.k.toVector.map(_.clone)
          to.v = plane.v.toVector.map(_.clone)
          to.origin = Vector.tabulate((page + 1) * block)(i => sessions(slot).history(i).fold(identity)((_, _) => -1))
        case _ => throw IllegalStateException("not a CPU cache")
      def in(cache: model.backend.KvCache, page: Int, from: Memory): Unit = cache match
        case kv: CpuBackend.Kv =>
          val plane = kv.paging.get.table(page)
          from.k.indices.foreach(l => System.arraycopy(from.k(l), 0, plane.k(l), 0, from.k(l).length))
          from.v.indices.foreach(l => System.arraycopy(from.v(l), 0, plane.v(l), 0, from.v(l).length))
          copies += ((page, from.origin))
        case _ => throw IllegalStateException("not a CPU cache")
    val parking = PageParking[model.type](ParkedRows[model.type](model)(via), "model")
    val sessions: Vector[model.Session] = Vector.fill(2)(model.newSession(4 * block, paged = true, 4 * block, cuts = false, pages = false))
    var result = Option.empty[Int]
    var logits = Array.empty[Float]
    var replayed = Array.empty[Float]
    var continued = false
  type Real = Rig

  val properties = RestoreTarget.titles

  def setup(draw: Draw): Shape = Shape(draw.between(1, 2), if ample then 40 else draw.between(2, 5))

  def fresh(s: Shape): (Rig, Ref) =
    (Rig(Transformer(CpuBackend(), file, maxBatch = 64), Tokenizer.fromGguf(file), s.pagesOfRoom),
      Ref(Vector.fill(s.slots)(Slot(Vector.empty, 0, 0)), ParkedModel[Key](s.pagesOfRoom, Vector.empty, Set.empty, 0, 0, 0)))

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    def text() = Text(rnd.below(2), rnd.between(0, 3), rnd.between(0, 3), rnd.pick(Seq(0, 1, 63)))
    val slot = rnd.below(s.slots)
    val rule = rnd.pick(Seq[Rule](Rule.All, Rule.All, Rule.Fixed(64), Rule.Fixed(96), Rule.FixedFrom(64, 96), Rule.FixedFrom(128, 64)))
    rnd.below(10) match
      case n if n < 4 => Some(Cmd.Fill(slot, rnd.below(2), text(), rnd.between(0, 3)))
      case 4          => Some(Cmd.Park(slot))
      case _          => Some(Cmd.Restore(slot, rnd.below(2), text(), rule))

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Fill(_, _, t, _)    => t.length >= 1 && t.length < 4 * block
    case Cmd.Park(_)             => true
    case Cmd.Restore(_, _, t, _) => t.length >= 2 && t.length <= 4 * block - 1

  // ---- the model ----

  private def pageKeys(salt: Int, tokens: Vector[Int], pages: Int): IndexedSeq[Key] = (1 to pages).map(n => (salt, tokens.take(n * block)))

  /** `Parking.wholePages`: a restore ends on both a page and a pass boundary. */
  private def wholePages(pages: Int, boundary: Option[Int => Int]): Int = boundary.fold(pages) { round =>
    @scala.annotation.tailrec def aligned(n: Int): Int =
      val next = round(n * block) / block
      if next == n then n else aligned(next)
    aligned(pages)
  }

  /** `ParkedStore.arrived`: a prompt goes on from the last whole page of an earlier one, the first to do so saying how. */
  private def arrived(ends: Map[Key, Went], salt: Int, tokens: Vector[Int]): Map[Key, Went] =
    val chain = pageKeys(salt, tokens, tokens.length / block)
    val walked = chain.zip(chain.drop(1)).foldLeft(ends) { case (seen, (key, next)) =>
      seen.get(key) match
        case Some(Went.Nowhere)                    => seen.updated(key, Went.On(next))
        case Some(Went.On(other)) if other != next => seen.updated(key, Went.Apart)
        case _                                     => seen
    }
    chain.lastOption.filterNot(walked.contains).fold(walked)(walked.updated(_, Went.Nowhere))

  /** `Parking.park` of a slot under `salt`, where its conversation has come back: its whole pages, the fixed ones those below its certification. */
  private def parkSlot(ref: Ref, store: ParkedModel[Key], slot: Slot, salt: Int, besides: IndexedSeq[Key]): ParkedModel[Key] =
    val chain = pageKeys(salt, slot.tokens, slot.tokens.length / block)
    val cameBack = chain.zip(chain.drop(1)).exists((key, next) => ref.ends.get(key).contains(Went.On(next)))
    if cameBack then store.park(chain, slot.fixed / block, besides, None)._1 else store

  /** The scheduler's choice of what a slot keeps for a request before a restore is tried. */
  private def cutFor(held: Slot, salt: Int, text: Text, rule: Rule): Int =
    val reusable = held.tokens.isEmpty || held.salt == salt
    val common0 = (if reusable then common(held.tokens, text.tokens) else 0).min(text.length - 1)
    val certified = common0.min(held.fixed)
    rule.boundary(certified, common0 < held.tokens.length).fold(common0)(_(certified))

  private final case class Outcome(ref: Ref, result: Option[Int], copied: Vector[Int])

  /** `Scheduler.start` for the parking: bring pages back, or rewind (parking what a rewind loses). */
  private def restore(before: Ref, slotIndex: Int, salt: Int, text: Text, rule: Rule): Outcome =
    // The prompt arrives before the slot's history is parked or lost.
    val ref = before.copy(ends = arrived(before.ends, salt, text.tokens))
    val held = ref.slots(slotIndex)
    val cut = cutFor(held, salt, text, rule)
    val limit = text.length - 1
    val prompt = text.tokens
    def setSlot(r: Ref, sl: Slot) = r.copy(slots = r.slots.updated(slotIndex, sl))
    /** What the scheduler does where nothing is brought back: park what a rewind loses, keep the first `cut`. */
    def rewind(store: ParkedModel[Key]): Outcome =
      val parked = if cut / block < held.tokens.length / block then parkSlot(ref, store, held, held.salt, IndexedSeq.empty) else store
      Outcome(setSlot(ref, Slot(held.tokens.take(cut), salt, held.fixed.min(cut))).copy(store = parked), None, Vector.empty)
    if limit / block * block <= cut then rewind(ref.store)
    else
      val chain = pageKeys(salt, prompt, limit / block)
      val certified = ref.store.fixedLeading(chain) * block
      val boundary = rule.boundary(certified, true)
      val (s1, matching) = ref.store.leading(chain, fixedOnly = boundary.isDefined)
      val count = wholePages(matching, boundary)
      if count * block <= cut then rewind(s1)
      else
        val keys = chain.take(count)
        val s2 = parkSlot(ref, s1, held, held.salt, keys)
        val own = boundary.fold(cut)(_ => cut.min(held.fixed))
        val from = wholePages(own / block, boundary) * block
        val sl = Slot(held.tokens.take(from), salt, held.fixed.min(from))
        def pages(m: ParkedModel[Key]): (ParkedModel[Key], Int) =
          val (next, found) = m.leading(keys, fixedOnly = boundary.isDefined)
          (next, wholePages(found, boundary).min(found))
        val (s3, reserved) = pages(s2)
        val first = from / block
        if (reserved - first) * block > 0 then
          val (s4, again) = pages(s3)
          val taken = reserved.min(again)
          val until = Math.max(taken, first) * block
          val fixed = if sl.fixed == from then Math.max(from, Math.min(s4.fixedLeading(keys) * block, until)) else sl.fixed
          Outcome(setSlot(ref, Slot(prompt.take(until), salt, fixed)).copy(store = s4), Some(until), (first until taken).toVector)
        else Outcome(setSlot(ref, sl).copy(store = s3), Some(from), Vector.empty)

  // ---- running ----

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref =
    rig.result = None
    rig.copies.clear()
    rig.continued = false
    cmd match
      case Cmd.Fill(slot, salt, text, certified) =>
        val session = rig.sessions(slot)
        session.truncate(0)
        session.history.cacheSalt = Salts(salt)
        rig.parking.arrives(Salts(salt), text.inputs)
        session.eval(text.inputs): Unit
        val fixed = Math.min(certified * block, text.length)
        session.certifyPrefix(fixed)
        ref.copy(slots = ref.slots.updated(slot, Slot(text.tokens, salt, fixed)), ends = arrived(ref.ends, salt, text.tokens))
      case Cmd.Park(slot) =>
        rig.slot = slot
        rig.parking.park(rig.sessions(slot))
        val sl = ref.slots(slot)
        ref.copy(store = parkSlot(ref, ref.store, sl, sl.salt, IndexedSeq.empty))
      case Cmd.Restore(slot, salt, text, rule) =>
        rig.slot = slot
        val held = ref.slots(slot)
        val cut = cutFor(held, salt, text, rule)
        val session = rig.sessions(slot)
        session.history.cacheSalt = Salts(salt)
        rig.parking.arrives(Salts(salt), text.inputs)
        val request = CompletionRequest(Prompt.Raw("x"), SamplingParams.Greedy, 2, pastEnd = true, cacheSalt = Salts(salt))
        val job = Job(request, Encoded(text.inputs, Nil), _ => (), Metrics(), rig.tokenizer)
        rig.result = rig.parking.bringBack(session, Command.Generate(job), Salts(held.salt), cut, rule.take)
        if rig.result.isEmpty then
          if cut / block < held.tokens.length / block then rig.parking.park(session, Salts(held.salt))
          session.truncate(cut): Unit
        if rig.result.isDefined then RestoreTarget.restored.incrementAndGet(): Unit
        // As the scheduler goes on: the slot reads the rest of its prompt.
        rig.logits = session.eval(text.inputs.drop(session.position)).clone()
        rig.replayed = replay(rig.model, text.tokens)
        rig.continued = true
        val out = restore(ref, slot, salt, text, rule)
        out.ref.copy(slots = out.ref.slots.updated(slot, out.ref.slots(slot).copy(tokens = text.tokens)))

  // ---- properties ----

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    property match
      case p if p == properties(0) =>
        cmd match
          case Cmd.Restore(slot, salt, text, rule) =>
            val out = restore(before, slot, salt, text, rule)
            if rig.result != out.result then Some(Failure(p, s"restore for a prompt of ${text.length} (rule $rule, slot of ${before.slots(slot).tokens.length} tokens, certified ${before.slots(slot).fixed}) ends at ${out.result}; pages kept ${before.store.lru.size}", s"${rig.result}", "result"))
            else
              val expectedFixed = out.ref.slots(slot).fixed
              Option.when(rig.sessions(slot).fixedPrefix != expectedFixed)(Failure(p, s"certification $expectedFixed after the restore", s"${rig.sessions(slot).fixedPrefix}", "certified"))
          case _ => None
      case p if p == properties(1) =>
        cmd match
          case Cmd.Restore(slot, salt, text, rule) =>
            val out = restore(before, slot, salt, text, rule)
            val got = rig.copies.toVector
            if got.map(_._1) != out.copied then Some(Failure(p, s"pages copied in: ${out.copied}", s"${got.map(_._1)}", "copies"))
            else got.collectFirst { case (page, origin) if origin != text.tokens.take((page + 1) * block) =>
              Failure(p, s"page $page made from the first ${(page + 1) * block} tokens of the prompt", s"made from other tokens (the first difference at ${common(origin, text.tokens)})", "provenance")
            }
          case _ => None
      case p if p == properties(2) =>
        if !rig.continued then None
        else
          val worst = rig.logits.zip(rig.replayed).map((a, b) => Math.abs(a - b)).maxOption.getOrElse(0f)
          Option.when(rig.logits.length != rig.replayed.length || worst > 1e-5f)(Failure(p, "the logits of a sequence that read the whole prompt", s"largest difference $worst (restored to ${rig.result})", "logits"))
      case p =>
        (0 until s.slots).collectFirst { case i if tokensOf(rig.sessions(i)) != after.slots(i).tokens =>
          val held = tokensOf(rig.sessions(i))
          Failure(p, s"slot $i holds ${after.slots(i).tokens.length} tokens", s"${held.length}, the first difference at ${common(held, after.slots(i).tokens)}")
        }

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] =
    def lower(t: Text) = Seq(t.copy(pages = t.pages - 1), t.copy(tail = 0)).filter(q => q.pages >= 0 && q != t)
    cmd match
      case Cmd.Fill(slot, salt, t, c)    => lower(t).map(Cmd.Fill(slot, salt, _, c)) ++ Option.when(c > 0)(Cmd.Fill(slot, salt, t, c - 1))
      case Cmd.Park(_)                   => Seq.empty
      case Cmd.Restore(slot, salt, t, r) => lower(t).map(Cmd.Restore(slot, salt, _, r)) ++ Option.when(r != Rule.All)(Cmd.Restore(slot, salt, t, Rule.All))

  def show(cmd: Cmd): String = cmd match
    case Cmd.Fill(slot, salt, t, c)    => s"slot $slot reads ${t.show} with salt $salt, certified to $c pages"
    case Cmd.Park(slot)                => s"park slot $slot"
    case Cmd.Restore(slot, salt, t, r) => s"bring back for slot $slot, ${t.show} salt $salt, $r"
  def showSetup(s: Shape): String = s"${s.slots} slots, a store of ${s.pagesOfRoom} pages"

object RestoreTarget:
  val PageBytes = 1000L
  /** Restores that brought pages back, so that a suite can say it did not pass by never restoring. */
  val restored = java.util.concurrent.atomic.AtomicInteger(0)

  val titles = Seq(
    "a restore ends where the model of the budgeted, certified chain says, with the certification it says",
    "the pages copied in are those the model says, each made from the prompt's own tokens",
    "after a restore the slot gives the logits of a sequence that read the whole prompt",
    "every slot holds exactly the tokens the model says")
