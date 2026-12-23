package scallama

import scallama.backend.KvPages
import scallama.model.Input
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.atomic.LongAdder
import scala.collection.mutable
import scala.util.control.NonFatal

/** What the store of parked conversations holds and has done since the engine started.
  *
  * @param bytes    host memory it has now, pages kept and pages waiting to be used again
  * @param budget   the most it may have; 0 where the engine has no store
  * @param pages    pages kept
  * @param lookups  prompts it was asked about: those that had whole pages to gain
  * @param hits     of those, the ones that got pages back
  * @param restored tokens whose keys and values came back from it instead of being read again
  * @param parked   tokens whose keys and values were copied into it
  * @param evicted  pages that made room for others or were given back to the host
  */
final case class ParkedUse(bytes: Long = 0, budget: Long = 0, pages: Long = 0, lookups: Long = 0, hits: Long = 0,
    restored: Long = 0, parked: Long = 0, evicted: Long = 0)

/** The store of parked conversations (docs/design.md, "Parked conversations"): whole pages of
  * keys and values, `ParkedStore.Rows` positions of every layer each, kept in host memory
  * under keys that say which tokens they are of and what came before them (`ParkedStore.chain`).
  * A conversation whose slot was taken finds its pages here and has them copied back instead
  * of reading its history again.
  *
  * A page is written once and never changed. The pages of all conversations together stay
  * within `budget` bytes: the page that was used longest ago makes room, and that is always
  * the last page of a chain, so what is left of a conversation is a beginning that can still
  * be found. Memory that the host is short of is given back first (`relieve`).
  *
  * Not thread-safe: the store belongs to the engine's thread.
  *
  * @param pageBytes host memory one page takes
  * @param budget    the most host memory the store may take
  * @param host      where the memory comes from, of type `P` a page
  */
private[scallama] final class ParkedStore[P](pageBytes: Long, val budget: Long, host: ParkedStore.Host[P]):
  import ParkedStore.{Key, Rows, Went}
  require(pageBytes > 0 && budget >= 0, "a store of pages that take memory, within a budget")

  // In order of use. A chain is used from its last page to its first (`used`), so no page
  // was used after the page before it, and the page used longest ago of all is the last of
  // its chain: what makes room is a tail, never a page that others hang on.
  private val pages = Lru[Key, P](Long.MaxValue)
  // The pages written under the fixed schedule of passes: what a replay may take.
  private val fixed = mutable.HashSet.empty[Key]
  // Memory of pages that made room, to be written again.
  private val spare = mutable.ArrayBuffer.empty[P]
  private val (lookups, hits, restored, parked, evicted) = (new LongAdder, new LongAdder, new LongAdder, new LongAdder, new LongAdder)

  private val most = budget / pageBytes

  // The last whole page of every prompt that arrived, and what later prompts had behind it:
  // what tells a conversation from a prompt that is asked once.
  private val ends = Lru[Key, Went](ParkedStore.Ends)

  /** A prompt of the chain `keys` arrives. Where it has a page behind the last whole page of an
    * earlier prompt, it went on from that prompt: the first to do so says how the conversation
    * goes on, and one that goes on differently shows the page to be a beginning that prompts
    * share, a system prompt before short questions, and no conversation. Its own last whole
    * page is remembered for the prompts after it.
    */
  def arrived(keys: IndexedSeq[Key]): Unit =
    for (key, next) <- keys.zip(keys.drop(1)) do ends.get(key).foreach {
      case Went.Nowhere                      => ends.put(key, Went.On(next))
      case Went.On(other) if other != next   => ends.put(key, Went.Apart)
      case _                                 => ()
    }
    keys.lastOption.foreach(ends.getOrElseUpdate(_)(Went.Nowhere): Unit)

  /** Whether the conversation of the chain `keys` has come back: it holds the last whole page
    * of an earlier prompt and behind it the page a later prompt went on with. Only such a
    * conversation is worth a copy to the host, which takes longer than reading a short prompt
    * again on a fast card; a prompt that was asked once and does return is read again.
    */
  def cameBack(keys: IndexedSeq[Key]): Boolean =
    keys.zip(keys.drop(1)).exists((key, next) => ends.get(key).contains(Went.On(next)))

  /** Whether the next page parked takes its memory from the host: none waits to be used
    * again, and the budget has room for another.
    */
  def fresh: Boolean = spare.isEmpty && pages.size < most

  /** Whether the store still takes memory from the host for more pages. Its price is that of each page kept then, whenever it was taken. */
  def grows: Boolean = pages.size < most

  /** Takes in memory that was taken ahead: `ahead` is asked for as much as `count` pages more need, and gives what it has by now. */
  def stock(count: Int)(ahead: Int => Seq[P]): Unit =
    spare ++= ahead((Math.min(count, most - pages.size) - spare.length).max(0L).toInt)
    // Pages were parked while some was under way.
    Iterator.continually(unused()).take((pages.size + spare.length - most).max(0L).toInt).flatten.foreach(host.free)

  def use: ParkedUse =
    ParkedUse((pages.size + spare.length) * pageBytes, budget, pages.size, lookups.sum(), hits.sum(), restored.sum(), parked.sum(), evicted.sum())

  /** Counts a prompt the store was asked about, and the tokens it got back. */
  def asked(tokens: Int): Unit =
    lookups.increment()
    if tokens > 0 then
      hits.increment()
      restored.add(tokens)

  /** The pages of the chain `keys` that are kept, from its first to the first that is not;
    * with `fixedOnly` to the first that was not written under the fixed schedule. Counts as
    * a use of each of them.
    */
  def leading(keys: Iterator[Key], fixedOnly: Boolean = false): IndexedSeq[P] =
    val found = keys.map(key => key -> pages.get(key).filter(_ => !fixedOnly || fixed(key))).takeWhile(_(1).isDefined).toIndexedSeq
    used(found.map(_(0)))
    found.flatMap(_(1))

  /** How many pages of the chain `keys`, from its first, were written under the fixed schedule. */
  def fixedLeading(keys: Iterator[Key]): Int = keys.takeWhile(fixed).length

  /** Whether every page of `keys` is kept. Counts as no use of them. */
  def holds(keys: IndexedSeq[Key]): Boolean = keys.forall(pages.contains)

  /** Gives up the pages of `keys` that are kept: what is of no use in part, or was not written. */
  def drop(keys: IndexedSeq[Key]): Unit = for key <- keys; page <- pages.remove(key) do
    fixed -= key
    spare += page

  // From the last to the first, so that the first is the one used last.
  private def used(chain: IndexedSeq[Key]): Unit = chain.reverseIterator.foreach(pages.get(_): Unit)

  /** Keeps the chain `keys`, as much of it from its first page as the budget holds: a page
    * that is not kept yet is given memory and written by `write(page, memory)`, `page` its
    * number in the chain; the first `fixedPages` of them were written under the fixed
    * schedule. Pages of other chains that were used longest ago make room. Returns how many
    * pages of the chain are kept now, from its first. The incoming prefix `besides` stays
    * available to the request taking the slot.
    *
    * Where a write fails, its memory is kept for another page and the failure thrown on; the
    * pages written before it stay.
    */
  def park(keys: IndexedSeq[Key], fixedPages: Int = 0, besides: IndexedSeq[Key] = IndexedSeq.empty)(write: (Int, P) => Unit): Int =
    val chain = keys.take(Math.min(most, Int.MaxValue).toInt)
    val protectedPages = leading(besides.iterator).length
    // Touch both prefixes before allocating so their union is newer than every eviction candidate.
    val shared = chain.iterator.zip(besides.iterator.take(protectedPages)).takeWhile(_ == _).length
    val there = leading(chain.iterator).length
    val added = Iterator.range(there, chain.length).map(page => page -> memory(page + (protectedPages - shared))).takeWhile(_(1).isDefined).flatMap { (page, room) =>
      room.map { to =>
        try write(page, to)
        catch case NonFatal(error) =>
          spare += to
          used(chain.take(page))
          throw error
        pages.put(chain(page), to)
        if page < fixedPages then fixed += chain(page)
        parked.add(Rows)
        page
      }
    }.length
    used(chain.take(there + added))
    there + added

  /** Memory for another page when `kept` pages must stay: what a page that made room
    * left, what the host gives within the budget, or what the page used longest ago of
    * another chain has. None when every page must stay.
    */
  private def memory(kept: Int): Option[P] =
    unused()
      .orElse(Option.when(pages.size < most)(host.allocate(pageBytes)).flatten)
      .orElse(Option.when(pages.size > kept)(dropped()).flatten)

  private def unused(): Option[P] = Option.when(spare.nonEmpty)(spare.remove(spare.length - 1))

  private def dropped(): Option[P] = pages.removeEldest().map { (key, page) =>
    fixed -= key
    evicted.increment()
    page
  }

  /** Gives the host back `bytes`, or all it has: first what no page is in, then the pages
    * used longest ago. Returns the bytes given back.
    */
  def giveBack(bytes: Long): Long =
    val count = Math.min(Math.ceilDiv(Math.max(bytes, 0L), pageBytes), pages.size.toLong + spare.length).toInt
    Iterator.continually(unused().orElse(dropped())).take(count).flatten.foreach(host.free)
    count * pageBytes

  /** Gives back what the host is short of (`Host.short`), as far as the store has it. */
  def relieve(): Long =
    val short = host.short
    if short > 0 then giveBack(short) else 0L

  /** No page counts as written under the fixed schedule any more: the schedule changed. */
  def unfix(): Unit = fixed.clear()

  /** Gives all memory back. */
  def close(): Unit = giveBack(Long.MaxValue): Unit

private[scallama] object ParkedStore:
  /** The positions of a page: those of a page of shared keys and values. */
  val Rows: Int = KvPages.BlockSize

  /** How many ends of prompts a store remembers, the ones used longest ago making room: two
    * keys each at most, some megabytes together. A stated default: far more than the
    * conversations a store of any budget holds, so that prompts asked once in between do not
    * make it forget a conversation.
    */
  val Ends: Int = 65536

  /** What the prompts after one had behind its last whole page. */
  private enum Went:
    /** No prompt went on from it. */
    case Nowhere
    /** A prompt went on from it with the page `next`. */
    case On(next: Key)
    /** Prompts went on from it with different pages. */
    case Apart

  /** Where the memory of pages comes from. */
  trait Host[P]:
    /** Memory for a page of `bytes`, or None where the host has not the memory to spare now. */
    def allocate(bytes: Long): Option[P]
    def free(page: P): Unit
    /** How many bytes the host is short of what it has to keep free; 0 where it has them. */
    def short: Long

  /** The key of a page: 128 bits of a SHA-256. */
  final case class Key(high: Long, low: Long)

  private def digest(feed: MessageDigest => Unit): Key =
    val sha = MessageDigest.getInstance("SHA-256")
    feed(sha)
    val bytes = ByteBuffer.wrap(sha.digest())
    Key(bytes.getLong(), bytes.getLong())

  /** What every chain of an engine's conversations with `salt` begins from: `identity` says
    * what the keys and values are of (the model, the layout and the format of its cache), so
    * that pages of another model or format are never found, and the `cache_salt` of a request
    * keeps the conversations of different salts apart. Each part is preceded by its length,
    * so that no two pairs make the same seed.
    */
  def seed(identity: String, salt: String): Key = digest { sha =>
    for part <- Seq(identity, salt) do
      sha.update(ByteBuffer.allocate(4).putInt(0, part.length))
      part.foreach { unit =>
        sha.update((unit >> 8).toByte)
        sha.update(unit.toByte)
      }
  }

  /** The keys of the whole pages of the first `length` inputs, each made from the key of the
    * page before it (`seed` before the first) and the page's token ids, as they are asked
    * for. The chain ends before the first page that holds anything but tokens: what a row
    * of an image or of sound is, its number does not say.
    */
  def chain(seed: Key, length: Int)(input: Int => Input): Iterator[Key] =
    Iterator.range(0, length / Rows).scanLeft(Option(seed))((before, page) => before.flatMap(next(_, page, input))).drop(1).takeWhile(_.isDefined).flatten

  /** The keys of the `count` pages of a state behind the page with the key `before` and the inputs `rest`, fewer than a page
    * has; none where those hold anything but tokens. No page of rows has such a key: that is made from fewer bytes, and this one
    * always from as many.
    */
  def state(before: Key, rest: IndexedSeq[Input], count: Int): Option[IndexedSeq[Key]] =
    require(rest.length < Rows, s"${rest.length} inputs behind the last whole page")
    Option.when(rest.forall(_.isToken))((0 until count).map { page =>
      val bytes = ByteBuffer.allocate(24 + 4 * Rows).putLong(before.high).putLong(before.low).putInt(page).putInt(rest.length)
      rest.foreach(_.fold(bytes.putInt(_): Unit)((_, _) => ()))
      digest(_.update(bytes.array))
    })

  private def next(before: Key, page: Int, input: Int => Input): Option[Key] =
    val inputs = Array.tabulate(Rows)(i => input(page * Rows + i))
    Option.when(inputs.forall(_.isToken)) {
      val bytes = ByteBuffer.allocate(16 + 4 * Rows).putLong(before.high).putLong(before.low)
      inputs.foreach(_.fold(bytes.putInt(_): Unit)((_, _) => ()))
      digest(_.update(bytes.flip()))
    }
