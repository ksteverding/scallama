package scallama.properties

import scallama.*
import scallama.backend.{CpuBackend, KvPages}
import scallama.gguf.GgufFile
import scallama.model.{Input, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

object PrefixTarget:
  /** How often the generated cases borrowed pages and made a request wait, so that a suite can say it did not pass by never doing so. */
  val borrows = java.util.concurrent.atomic.AtomicInteger(0)
  val waits   = java.util.concurrent.atomic.AtomicInteger(0)
  val titles = Seq(
    "borrow keeps the longer of the existing prefix and the best whole-page match of a same-salt slot, capped before the last input",
    "ready updates pending and cached exactly and waits only for a matching earlier same-salt reader still in prefill",
    "every slot holds exactly the tokens the reference says, borrowing or not",
    "after a borrow, and after the donors change, the slot gives the logits of reading all it holds")

  def replayMismatch(logits: Array[Float], replayed: Array[Float]): Option[String] =
    if logits.isEmpty || logits.length != replayed.length then
      Some(s"row lengths ${logits.length} and ${replayed.length}")
    else
      logits.indices.find { i =>
        val (a, b) = (logits(i), replayed(i))
        !a.isFinite || !b.isFinite || Math.abs(a - b) > 1e-5f
      }.map(i => s"logit $i was ${logits(i)}, dense replay gave ${replayed(i)}")

  /** A prompt: texts of one family agree up to `diverge` pages and then part. */
  final case class Text(family: Int, pages: Int, diverge: Int, tail: Int):
    def length: Int = pages * KvPages.BlockSize + tail
    def token(i: Int): Int = 1 + (family * 5 + i + (if i / KvPages.BlockSize < diverge then 0 else 3 + i % 5)) % 15
    def tokens: Vector[Int] = Vector.tabulate(length)(token)
    def inputs: Array[Input] = tokens.map(Input.token).toArray
    def show: String = s"[family $family, $pages pages + $tail, parting at page $diverge]"

  def common(a: Vector[Int], b: Vector[Int]): Int = a.zip(b).takeWhile(_ == _).length

  def tokensOf(session: Transformer#Session): Vector[Int] =
    Vector.tabulate(session.position)(i => session.history(i).fold(identity)((_, _) => -1))

  /** A fresh dense session that reads the whole prompt in passes of at most 64. */
  def replay(model: Transformer, tokens: Vector[Int]): Array[Float] =
    val session = model.newSession(4 * KvPages.BlockSize)
    tokens.map(Input.token).toArray.grouped(64).map(session.eval(_).clone()).toSeq.last

/** Shared pages between the slots of the CPU backend. The model keeps for every slot the
  * token ids it holds and its salt; the borrowing rule is written out again over those
  * vectors: the best whole-page match of another slot of the same salt, capped before the last
  * input of the prompt, and kept only if it is longer than what the slot already holds.
  */
final class PrefixTarget(file: GgufFile) extends Target:
  import PrefixTarget.{Text, common, tokensOf, replay}

  private val block = KvPages.BlockSize
  private val Salts = Vector("", "a", "b")

  final case class Leader(prompt: Text, salt: Int, reading: Boolean)

  final case class Shape(slots: Int)
  type Setup = Shape

  enum Cmd:
    case Load(slot: Int, salt: Int, prompt: Text)
    case Cut(slot: Int, keep: Int)
    case Borrow(slot: Int, prompt: Text)
    case Ready(slot: Int, prompt: Text, salt: Int, leaders: Vector[Leader])
    case Extend(slot: Int, count: Int)

  final case class Slot(tokens: Vector[Int], salt: Int)
  final case class Ref(slots: Vector[Slot])

  final class Rig(val model: Transformer, val tokenizer: Tokenizer):
    val reuse = PrefixReuse[model.type](model)
    val sessions: Vector[model.Session] = Vector.fill(4)(model.newSession(4 * block, paged = true, 4 * block, cuts = false, pages = false))
    val metrics = Metrics()
    var kept = 0
    var ready = true
    var pending = 0
    var cached = 0
    var logits = Array.empty[Float]
    var replayed = Array.empty[Float]
    var borrowed = false
    var pendingIds = Vector.empty[Int]
  type Real = Rig

  val properties = PrefixTarget.titles

  def setup(draw: Draw): Shape = Shape(draw.between(2, 4))

  def fresh(s: Shape): (Rig, Ref) =
    (Rig(Transformer(CpuBackend(), file, maxBatch = 64), Tokenizer.fromGguf(file)), Ref(Vector.fill(s.slots)(Slot(Vector.empty, 0))))

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    def prompt() = Text(rnd.below(2), rnd.between(0, 3), rnd.between(0, 3), rnd.pick(Seq(0, 1, 2, 63)))
    val slot = rnd.below(s.slots)
    rnd.below(10) match
      case n if n < 3 => Some(Cmd.Load(slot, rnd.below(3), prompt()))
      case 3          => Some(Cmd.Cut(slot, rnd.nearSeam(0, ref.slots(slot).tokens.length, Seq(block, 2 * block))))
      case n if n < 7 => Some(Cmd.Borrow(slot, prompt()))
      case 7          => Some(Cmd.Extend(slot, rnd.between(1, 5)))
      case _          => Some(Cmd.Ready(slot, prompt(), rnd.below(3), Vector.fill(rnd.between(0, 2))(Leader(prompt(), rnd.below(3), rnd.chance(70)))))

  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Load(slot, _, p)      => slot < s.slots && p.length >= 1 && p.length <= 4 * block - 1
    case Cmd.Cut(slot, keep)       => keep >= 0 && keep <= ref.slots(slot).tokens.length
    case Cmd.Borrow(slot, p)       => p.length >= 2 && p.length <= 4 * block - 1 && ref.slots(slot).salt >= 0
    case Cmd.Ready(slot, p, _, ls) => p.length >= 2 && p.length <= 4 * block - 1
    case Cmd.Extend(slot, n)       => ref.slots(slot).tokens.nonEmpty && ref.slots(slot).tokens.length + n <= 4 * block - 1

  // ---- the reference rule ----

  /** What a borrow leaves the target with: the tokens kept in it, and how many. */
  private def borrowRule(ref: Ref, target: Int, salt: Int, prompt: Vector[Int], kept: Int): Int =
    val limit = prompt.length - 1
    val next  = (kept / block + 1) * block
    if limit < next then kept
    else
      val matches = ref.slots.indices.filter(i => i != target && ref.slots(i).tokens.length >= next && ref.slots(i).salt == salt)
        .map(i => Math.min(limit, common(ref.slots(i).tokens, prompt)) / block * block)
      val best = matches.maxOption.getOrElse(0)
      if best > kept then best else kept

  /** What the scheduler keeps of a slot for a request: another client's salt sees an empty prefix. */
  private def keptFor(held: Slot, salt: Int, prompt: Text): Int =
    if held.tokens.nonEmpty && held.salt != salt then 0 else Math.min(common(held.tokens, prompt.tokens), prompt.length - 1)

  private def setSalt(rig: Rig, slot: Int, salt: Int): Unit = rig.sessions(slot).history.cacheSalt = Salts(salt)

  private def job(rig: Rig, prompt: Text, salt: Int, started: Boolean): Job =
    val request = CompletionRequest(Prompt.Raw("x"), SamplingParams.Greedy, 2, pastEnd = true, cacheSalt = Salts(salt))
    val j = Job(request, Encoded(prompt.inputs, Nil), _ => (), rig.metrics, rig.tokenizer)
    j.completionTokens = if started then 1 else 0
    j

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref =
    rig.borrowed = false
    cmd match
      case Cmd.Load(slot, salt, prompt) =>
        val session = rig.sessions(slot)
        session.truncate(0)
        setSalt(rig, slot, salt)
        session.eval(prompt.inputs): Unit
        Ref(ref.slots.updated(slot, Slot(prompt.tokens, salt)))
      case Cmd.Cut(slot, keep) =>
        rig.sessions(slot).truncate(keep)
        Ref(ref.slots.updated(slot, ref.slots(slot).copy(tokens = ref.slots(slot).tokens.take(keep))))
      case Cmd.Borrow(slot, prompt) =>
        val held = ref.slots(slot)
        val keep = Math.min(common(held.tokens, prompt.tokens), prompt.length - 1)
        rig.sessions(slot).truncate(keep)
        // The slot serves the salt of the request (an empty slot has none of its own).
        val salt = held.salt
        val kept = rig.reuse.borrow(rig.sessions(slot), prompt.inputs, keep, rig.sessions)
        rig.kept = kept
        if kept > keep then PrefixTarget.borrows.incrementAndGet(): Unit
        rig.borrowed = true
        rig.logits = rig.sessions(slot).eval(prompt.inputs.drop(kept)).clone()
        rig.replayed = replay(rig.model, prompt.tokens)
        Ref(ref.slots.updated(slot, Slot(prompt.tokens, salt)))
      case Cmd.Ready(slot, prompt, salt, leaders) =>
        val held = ref.slots(slot)
        val keep = keptFor(held, salt, prompt)
        rig.sessions(slot).truncate(keep)
        val j = job(rig, prompt, salt, started = false)
        j.pending = prompt.inputs.drop(keep)
        rig.pending = j.pending.length
        setSalt(rig, slot, salt)
        val others = leaders.map(l => job(rig, l.prompt, l.salt, started = !l.reading))
        rig.ready = rig.reuse.ready(j, rig.sessions(slot), others.iterator, rig.sessions)
        rig.pending = j.pending.length
        if !rig.ready then PrefixTarget.waits.incrementAndGet(): Unit
        rig.cached = j.cached
        rig.pendingIds = j.pending.toVector.map(_.fold(identity)((_, _) => -1))
        // The slot now holds what the model says it kept or borrowed; its salt is the request's.
        val cut = ref.copy(slots = ref.slots.updated(slot, held.copy(tokens = held.tokens.take(keep), salt = salt)))
        val kept = borrowRule(cut, slot, salt, prompt.tokens, keep)
        Ref(ref.slots.updated(slot, Slot(if kept > keep then prompt.tokens.take(kept) else held.tokens.take(keep), salt)))
      case Cmd.Extend(slot, count) =>
        val tokens = ref.slots(slot).tokens
        val more = Vector.tabulate(count)(i => 1 + (tokens.length * 3 + i * 7) % 15)
        rig.borrowed = true
        rig.kept = tokens.length
        rig.logits = rig.sessions(slot).eval(more.map(Input.token).toArray).clone()
        rig.replayed = replay(rig.model, tokens ++ more)
        Ref(ref.slots.updated(slot, ref.slots(slot).copy(tokens = tokens ++ more)))

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    property match
      case p if p == properties(0) =>
        cmd match
          case Cmd.Borrow(slot, prompt) =>
            val held = before.slots(slot)
            val keep = Math.min(common(held.tokens, prompt.tokens), prompt.length - 1)
            val expected = borrowRule(before.copy(slots = before.slots.updated(slot, held.copy(tokens = held.tokens.take(keep)))), slot, held.salt, prompt.tokens, keep)
            Option.when(rig.kept != expected)(Failure(p, s"$expected positions kept for a prompt of ${prompt.length} with ${keep} held; slots ${show(before)}", s"${rig.kept}"))
          case _ => None
      case p if p == properties(1) =>
        cmd match
          case Cmd.Ready(slot, prompt, salt, leaders) =>
            val held = before.slots(slot)
            val keep = keptFor(held, salt, prompt)
            val cut = before.copy(slots = before.slots.updated(slot, held.copy(tokens = held.tokens.take(keep), salt = salt)))
            val kept = borrowRule(cut, slot, salt, prompt.tokens, keep)
            val next = (kept / block + 1) * block
            val waits = next < prompt.length && leaders.exists(l => l.salt == salt && l.reading && l.prompt.length >= next && l.prompt.tokens.take(next) == prompt.tokens.take(next))
            val expectedPending = prompt.length - kept
            if rig.pendingIds != prompt.tokens.drop(kept) then Some(Failure(p, s"the pending inputs are the prompt from $kept on", s"${rig.pendingIds.length} inputs, the first difference at ${common(rig.pendingIds, prompt.tokens.drop(kept))}"))
            else if rig.pending != expectedPending || rig.cached != kept - keep then Some(Failure(p, s"pending $expectedPending and cached ${kept - keep} (kept $kept from $keep)", s"pending ${rig.pending}, cached ${rig.cached}"))
            else Option.when(rig.ready == waits)(Failure(p, s"ready = ${!waits} (next page ends at $next, leaders ${leaders.map(l => (l.salt, l.reading, l.prompt.length))}, salt $salt)", s"${rig.ready}"))
          case _ => None
      case p if p == properties(2) =>
        (0 until s.slots).collectFirst { case i if tokensOf(rig.sessions(i)) != after.slots(i).tokens =>
          val held = tokensOf(rig.sessions(i))
          Failure(p, s"slot $i holds ${after.slots(i).tokens.length} tokens", s"${held.length} tokens, first difference at ${common(held, after.slots(i).tokens)}")
        }
      case p =>
        cmd match
          case Cmd.Borrow(_, _) | Cmd.Extend(_, _) if rig.borrowed =>
            PrefixTarget.replayMismatch(rig.logits, rig.replayed).map(detail => Failure(p, s"logits of a replay after ${rig.kept} kept positions", detail))
          case _ => None

  private def show(ref: Ref): String = ref.slots.map(sl => s"${sl.tokens.length}@${sl.salt}").mkString("[", " ", "]")

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] =
    def lower(p: Text) = Seq(p.copy(pages = p.pages - 1), p.copy(tail = 0)).filter(q => q.pages >= 0 && q != p)
    cmd match
      case Cmd.Load(slot, salt, p)      => lower(p).map(Cmd.Load(slot, salt, _))
      case Cmd.Cut(slot, keep)          => Seq(keep - 1, keep / 2).filter(_ >= 0).distinct.map(Cmd.Cut(slot, _))
      case Cmd.Borrow(slot, p)          => lower(p).map(Cmd.Borrow(slot, _))
      case Cmd.Ready(slot, p, salt, ls) => ls.indices.map(i => Cmd.Ready(slot, p, salt, ls.patch(i, Nil, 1))) ++ lower(p).map(Cmd.Ready(slot, _, salt, ls))
      case Cmd.Extend(slot, n)          => Option.when(n > 1)(Cmd.Extend(slot, n - 1)).toSeq

  def show(cmd: Cmd): String = cmd match
    case Cmd.Load(slot, salt, p)      => s"slot $slot loads ${p.show} with salt $salt"
    case Cmd.Cut(slot, keep)          => s"slot $slot truncates to $keep"
    case Cmd.Borrow(slot, p)          => s"slot $slot borrows for ${p.show} and reads the rest"
    case Cmd.Extend(slot, n)          => s"slot $slot reads $n more tokens"
    case Cmd.Ready(slot, p, salt, ls) => s"ready for slot $slot, ${p.show} salt $salt, earlier jobs ${ls.map(l => s"(salt ${l.salt} ${if l.reading then "in prefill" else "decoding"} ${l.prompt.show})").mkString(", ")}"
  def showSetup(s: Shape): String = s"${s.slots} slots, paged CPU sessions of ${4 * block} positions"
