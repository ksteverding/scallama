package scallama.properties

import scala.collection.mutable
import scallama.ParkedStore
import scallama.ParkedStore.Key
import scallama.model.Input
import scala.util.chaining.*

/** The store of parked conversations over a host that only counts memory, against a plain
  * model of what its documentation says: which keys are resident and in what order they were
  * used, which were written under the fixed schedule, the memory that made room and is spare,
  * and the host's ledger. Every command is applied to both, and what the store answers (pages
  * kept, bytes given back, the chains it still has) is compared with the model's. With
  * `probing` every command ends by asking the store for each chain it has been given, the same
  * in the model, so that the exact set of resident keys is compared.
  */
final class ParkedStoreTarget(probing: Boolean) extends Target:
  import ParkedStoreTarget.*

  final case class Shape(budgetPages: Int, spare: Long)
  type Setup = Shape

  enum Cmd:
    case Park(prompt: Prompt, fixedPages: Int, besides: Option[Prompt], failAt: Option[Int])
    case Look(prompt: Prompt, fixedOnly: Boolean)
    case GiveBack(bytes: Long)
    case Relieve(short: Long)
    case Unfix
    case Refuse(times: Int)

  /** The model of the store and its host, and what the keys have been told to stand for. */
  final case class Ref(m: ParkedModel[Key], chains: Vector[IndexedSeq[Key]], known: Map[Key, (String, Vector[Int])]):
    def lru: Vector[Key] = m.lru
    def fixed: Set[Key] = m.fixed
    def spare: Int = m.spare
    def live: Int = m.live
    def leading(keys: Seq[Key], fixedOnly: Boolean): (Ref, Int) = m.leading(keys, fixedOnly).pipe((next, n) => (copy(m = next), n))

  final class Rig(val store: ParkedStore[Memory], val host: Host):
    var returned = Option.empty[Int]
    var written = Vector.empty[Int]
    var gaveBack = 0L
    var found = 0
    var bytesBefore = 0L
    var freedBefore = 0
    var inconsistent = Vector.empty[String]
  type Real = Rig

  val properties = ParkedStoreTarget.titles

  def setup(draw: Draw): Shape = Shape(draw.between(0, 4), draw.pick(Seq(0L, 0L, 500L)))

  private def most(s: Shape): Int = ((s.budgetPages * PageBytes + s.spare) / PageBytes).toInt

  def fresh(s: Shape): (Rig, Ref) =
    val host = Host()
    (Rig(ParkedStore[Memory](PageBytes, s.budgetPages * PageBytes + s.spare, host), host), Ref(ParkedModel[Key](((s.budgetPages * PageBytes + s.spare) / PageBytes).toInt, Vector.empty, Set.empty, 0, 0, 0), Vector.empty, Map.empty))

  private def modelPark(s: Shape, r0: Ref, keys: IndexedSeq[Key], fixedPages: Int, besides: IndexedSeq[Key], failAt: Option[Int]): (Ref, Vector[Int], Either[Unit, Int]) =
    val (m, writes, outcome) = r0.m.park(keys, fixedPages, besides, failAt)
    (r0.copy(m = m), writes, outcome)

  private def modelGiveBack(s: Shape, r: Ref, bytes: Long): (Ref, Long) =
    val (m, back) = r.m.giveBack(bytes, PageBytes)
    (r.copy(m = m), back)

  // ---- commands ----

  def draw(s: Shape, ref: Ref, rnd: Draw): Option[Cmd] =
    def prompt() = Prompt(rnd.below(3), rnd.below(2), rnd.between(0, 4), rnd.between(0, 4), rnd.pick(Seq(0, 0, 5)))
    rnd.below(20) match
      case n if n < 8 => Some(Cmd.Park(prompt(), rnd.between(0, 3), Option.when(rnd.chance(40))(prompt()), Option.when(rnd.chance(25))(rnd.below(3))))
      case n if n < 12 => Some(Cmd.Look(prompt(), rnd.chance(40)))
      case n if n < 14 => Some(Cmd.GiveBack(rnd.pick(Seq(0L, 1L, 1000L, 1500L, 2500L, 9999L))))
      case 14 | 15 => Some(Cmd.Relieve(rnd.pick(Seq(0L, 1L, 1000L, 2500L, 9999L))))
      case 16 => Some(Cmd.Unfix)
      case _ => Some(Cmd.Refuse(rnd.between(1, 3)))

  /** A failing write is only asked for where the model says the park reaches it. */
  def legal(s: Shape, ref: Ref, cmd: Cmd): Boolean = cmd match
    case Cmd.Park(p, f, b, failAt) =>
      f >= 0 && failAt.forall(_ => modelPark(s, ref, p.keys, f, b.fold(IndexedSeq.empty[Key])(_.keys), failAt)._3.isLeft)
    case _ => true

  private def remembered(ref: Ref, prompts: Seq[Prompt]): Ref =
    ref.copy(known = prompts.foldLeft(ref.known)((known, p) => known ++ p.keys.zip(p.identities)),
      chains = (ref.chains ++ prompts.map(_.keys).filter(_.nonEmpty)).distinct)

  def run(s: Shape, rig: Rig, ref: Ref, cmd: Cmd): Ref =
    rig.returned = None
    rig.inconsistent = Vector.empty
    rig.written = Vector.empty
    rig.bytesBefore = rig.store.use.bytes
    rig.freedBefore = rig.host.freedPages
    val next = cmd match
      case Cmd.Park(prompt, fixedPages, besides, failAt) =>
        val chain = prompt.keys
        val other = besides.fold(IndexedSeq.empty[Key])(_.keys)
        rig.returned =
          try
            Some(rig.store.park(chain, fixedPages, other) { (page, memory) =>
              if failAt.contains(rig.written.length) then throw IllegalStateException("injected write failure")
              memory.holds = Some(chain(page))
              rig.written = rig.written :+ page
            })
          catch case _: IllegalStateException => None
        modelPark(s, remembered(ref, prompt +: besides.toSeq), chain, fixedPages, other, failAt)._1
      case Cmd.Look(prompt, fixedOnly) =>
        rig.found = rig.store.leading(prompt.keys.iterator, fixedOnly).length
        remembered(ref, Seq(prompt)).leading(prompt.keys, fixedOnly)._1
      case Cmd.GiveBack(bytes) =>
        rig.gaveBack = rig.store.giveBack(bytes)
        modelGiveBack(s, ref, bytes)._1
      case Cmd.Relieve(short) =>
        rig.host.missing = short
        rig.gaveBack = rig.store.relieve()
        rig.host.missing = 0
        if short > 0 then modelGiveBack(s, ref, short)._1 else ref
      case Cmd.Unfix =>
        rig.store.unfix()
        ref.copy(m = ref.m.copy(fixed = Set.empty))
      case Cmd.Refuse(times) =>
        rig.host.refusing = times
        ref.copy(m = ref.m.copy(refusing = times))
    if !probing then next
    else
      // Ask for every chain seen, in a fixed order, of the store and of the model alike.
      next.chains.sortBy(_.map(_.low).mkString(",")).foldLeft(next) { (m, chain) =>
        val (after, expected) = m.leading(chain, fixedOnly = false)
        val got = rig.store.leading(chain.iterator).length
        if got != expected then rig.inconsistent = rig.inconsistent :+ s"chain of ${chain.length} pages: the store has $got leading pages, the model $expected"
        after
      }

  override def fired(rig: Rig, cmd: Cmd): Option[Boolean] = cmd match
    case Cmd.Park(_, _, _, Some(_)) => Some(rig.returned.isEmpty)
    case _                          => None

  // ---- properties ----

  def verify(property: String, s: Shape, rig: Rig, before: Ref, cmd: Cmd, after: Ref): Option[Failure] =
    val use = rig.store.use
    property match
      case p if p == properties(0) =>
        if use.bytes != rig.host.live.size * PageBytes then Some(Failure(p, s"${rig.host.live.size} live host pages = ${rig.host.live.size * PageBytes} bytes", s"the store counts ${use.bytes}"))
        else if rig.host.live.size != after.live then Some(Failure(p, s"${after.live} live host pages by the model", s"${rig.host.live.size}"))
        else if use.bytes != (after.lru.size + after.spare) * PageBytes || use.pages != after.lru.size then Some(Failure(p, s"${after.lru.size} pages and ${after.spare} spare by the model", s"${use.pages} pages, ${use.bytes} bytes"))
        else if rig.host.doubleFrees > 0 then Some(Failure(p, "each page freed once", s"${rig.host.doubleFrees} freed twice"))
        else Option.when(use.bytes > s.budgetPages * PageBytes + s.spare)(Failure(p, s"at most ${s.budgetPages * PageBytes + s.spare} bytes", s"${use.bytes}"))
      case p if p == properties(1) =>
        cmd match
          case Cmd.Park(prompt, fixedPages, besides, failAt) =>
            val (_, writes, outcome) = modelPark(s, ref0(before, prompt, besides), prompt.keys, fixedPages, besides.fold(IndexedSeq.empty[Key])(_.keys), failAt)
            val expected = outcome.toOption
            if rig.returned != expected then Some(Failure(p, s"park returns $expected after writing pages $writes (store of ${most(s)} pages)", s"${rig.returned} after writing ${rig.written}", "result"))
            else if rig.written != writes then Some(Failure(p, s"pages written $writes", s"${rig.written}", "writes"))
            else
              val kept = rig.store.leading(prompt.keys.iterator)
              Option.when(kept.exists(m => !m.holds.contains(prompt.keys(kept.indexOf(m)))))(Failure(p, "each kept page holds what its key says", "a page holds another page's keys and values", "payload"))
          case _ => None
      case p if p == properties(2) =>
        rig.inconsistent.headOption.map(Failure(p, "the chains the model keeps, in the order of use", _))
      case p if p == properties(3) =>
        val prompts = cmd match
          case Cmd.Park(prompt, _, besides, _) => prompt +: besides.toSeq
          case Cmd.Look(prompt, _)             => Seq(prompt)
          case _                               => Nil
        prompts.collectFirst(Function.unlift { prompt =>
          val chain = prompt.keys
          val expected = chain.takeWhile(after.fixed).length
          val got = rig.store.fixedLeading(chain.iterator)
          Option.when(got != expected)(Failure(p, s"$expected leading pages written under the fixed schedule", s"$got"))
        })
      case p if p == properties(4) =>
        cmd match
          case Cmd.Relieve(short) =>
            val expected = if short > 0 then modelGiveBack(s, before, short)._2 else 0L
            Option.when(rig.gaveBack != expected || (rig.host.freedPages - rig.freedBefore) * PageBytes != expected)(
              Failure(p, s"$expected bytes given back for a shortage of $short with ${rig.bytesBefore} held", s"returned ${rig.gaveBack}, host freed ${(rig.host.freedPages - rig.freedBefore) * PageBytes}"))
          case Cmd.GiveBack(bytes) =>
            val expected = modelGiveBack(s, before, bytes)._2
            Option.when(rig.gaveBack != expected || (rig.host.freedPages - rig.freedBefore) * PageBytes != expected)(
              Failure(p, s"$expected bytes given back for $bytes asked with ${rig.bytesBefore} held", s"returned ${rig.gaveBack}, host freed ${(rig.host.freedPages - rig.freedBefore) * PageBytes}"))
          case _ => None
      case p =>
        val prompts = cmd match
          case Cmd.Park(prompt, _, besides, _) => prompt +: besides.toSeq
          case Cmd.Look(prompt, _)             => Seq(prompt)
          case _                               => Nil
        val seen = prompts.flatMap(x => x.keys.zip(x.identities))
        val merged = (before.known.toSeq ++ seen).groupBy(_._1).collectFirst { case (k, ids) if ids.map(_._2).distinct.size > 1 => (k, ids.map(_._2).distinct) }
        val same = (before.known.toSeq ++ seen).groupBy(_._2).collectFirst { case (id, ks) if ks.map(_._1).distinct.size > 1 => (id, ks.map(_._1).distinct) }
        merged.map((k, ids) => Failure(p, s"key ${k.low} of one salt and prefix", s"stands for ${ids.map(i => (i._1, i._2.length))}"))
          .orElse(same.map((id, ks) => Failure(p, s"one key for salt '${id._1}' and a prefix of ${id._2.length} tokens", s"keys ${ks.map(_.low)}")))

  private def ref0(before: Ref, prompt: Prompt, besides: Option[Prompt]): Ref = remembered(before, prompt +: besides.toSeq)

  def smaller(s: Shape, cmd: Cmd): Seq[Cmd] = cmd match
    case Cmd.Park(p, f, b, fail) =>
      b.map(_ => Cmd.Park(p, f, None, fail)).toSeq ++ fail.map(_ => Cmd.Park(p, f, b, None)) ++ Option.when(f > 0)(Cmd.Park(p, f - 1, b, fail)) ++
        Option.when(p.pages > 0)(Cmd.Park(p.copy(pages = p.pages - 1), f, b, fail)) ++ Option.when(p.tail > 0)(Cmd.Park(p.copy(tail = 0), f, b, fail))
    case Cmd.Look(p, fo) => Option.when(p.pages > 0)(Cmd.Look(p.copy(pages = p.pages - 1), fo)).toSeq ++ Option.when(fo)(Cmd.Look(p, false))
    case Cmd.GiveBack(b) => Option.when(b > 1)(Cmd.GiveBack(1)).toSeq
    case Cmd.Refuse(n)   => Option.when(n > 1)(Cmd.Refuse(1)).toSeq
    case _               => Seq.empty

  private def showPrompt(p: Prompt): String = s"salt ${p.salt} family ${p.family} ${p.pages} pages(+${p.tail}) diverging at page ${p.diverge}"
  def show(cmd: Cmd): String = cmd match
    case Cmd.Park(p, f, b, fail) => s"park [${showPrompt(p)}] fixed pages $f${b.fold("")(x => s" besides [${showPrompt(x)}]")}${fail.fold("")(n => s", write number $n fails")}"
    case Cmd.Look(p, fo)         => s"leading [${showPrompt(p)}]${if fo then " fixed only" else ""}"
    case Cmd.GiveBack(b)         => s"giveBack($b)"
    case Cmd.Relieve(sh)         => s"the host is short of $sh bytes; relieve"
    case Cmd.Unfix               => "unfix"
    case Cmd.Refuse(n)           => s"the host refuses the next $n allocations"
  def showSetup(s: Shape): String = s"budget ${s.budgetPages * PageBytes + s.spare} bytes, pages of $PageBytes${if probing then ", every chain asked after each command" else ""}"

object ParkedStoreTarget:
  val PageBytes = 1000L
  private val Rows  = ParkedStore.Rows
  private val Salts = Vector("", "a", "b")

  val titles = Seq(
    "store bytes equal live host allocations and the model's pages, and stay within the budget",
    "park returns the pages and writes the pages the model says, and each holds what its key says",
    "the store keeps exactly the chains the model keeps, in the order of use",
    "the pages written under the fixed schedule are exactly those the model says",
    "relieve and giveBack give back what the model says, the page used longest ago first",
    "a key stands for one salt and one whole prefix")

  /** Memory of a page that knows whose keys and values it holds. */
  final class Memory(val number: Int):
    var holds = Option.empty[Key]

  final class Host extends ParkedStore.Host[Memory]:
    val live = mutable.Set.empty[Int]
    var made = 0
    var refusing = 0
    var missing = 0L
    var doubleFrees = 0
    var freedPages = 0
    def allocate(bytes: Long): Option[Memory] =
      if refusing > 0 then
        refusing -= 1
        None
      else
        made += 1
        live += made
        Some(Memory(made))
    def free(page: Memory): Unit =
      freedPages += 1
      if !live.remove(page.number) then doubleFrees += 1
    def short: Long = missing

  /** A prompt: pages of a family of texts that agree up to `diverge` pages and then part. */
  final case class Prompt(salt: Int, family: Int, pages: Int, diverge: Int, tail: Int):
    def length: Int = pages * Rows + tail
    def token(i: Int): Int = (family * 31 + i * (if i / Rows < diverge then 1 else 3) + (if i / Rows < diverge then 0 else 7)) % 97
    def keys: IndexedSeq[Key] = ParkedStore.chain(ParkedStore.seed("model", Salts(salt)), length)(i => Input.token(token(i))).toIndexedSeq
    /** What each page's key has to stand for. */
    def identities: IndexedSeq[(String, Vector[Int])] = (1 to pages).map(n => (Salts(salt), Vector.tabulate(n * Rows)(token)))
