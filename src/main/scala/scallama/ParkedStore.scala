package scallama

import scallama.backend.KvPages
import scallama.model.Input
import java.nio.ByteBuffer
import java.security.MessageDigest
import java.util.concurrent.atomic.LongAdder
import scala.collection.mutable
import scala.util.control.NonFatal

/** What the store of parked conversations holds now and what it has done since the engine
  * started.
  *
  * @param bytes    host memory it holds now: pages it keeps and pages waiting to be used again
  * @param budget   the most host memory it may hold; 0 where the engine has no store
  * @param pages    pages kept
  * @param lookups  prompts the store was asked about: those that had whole pages to gain
  * @param hits     of those, the prompts that got pages back
  * @param restored tokens whose keys and values came back from it instead of being read again
  * @param parked   tokens whose keys and values were copied into it
  * @param evicted  pages that made room for others or were given back to the host
  */
final case class ParkedUse(bytes: Long = 0, budget: Long = 0, pages: Long = 0, lookups: Long = 0, hits: Long = 0,
    restored: Long = 0, parked: Long = 0, evicted: Long = 0)

/** The store of parked conversations (docs/design.md, "Parked conversations"). It keeps whole
  * pages of keys and values in host memory. Each page holds `ParkedStore.Rows` positions of
  * every layer. The key of a page says which tokens the page holds and what came before it
  * (`ParkedStore.chain`). A conversation whose slot was taken finds its pages here and copies
  * them back instead of reading its history again.
  *
  * A page is written once and never changed. All pages together stay within `budget` bytes.
  * The page used longest ago makes room. That page is always the last page of a chain, so what
  * remains of a conversation is a beginning that can still be found. Memory that the host is
  * short of is given back first (`relieve`).
  *
  * Not thread-safe: the store belongs to the engine's thread.
  *
  * @param pageBytes the host memory one page takes
  * @param budget    the most host memory the store may take
  * @param host      where the memory comes from; `P` is the type of a page
  */
private[scallama] final class ParkedStore[P](pageBytes: Long, val budget: Long, host: ParkedStore.Host[P]):
  import ParkedStore.{Key, Rows, Went}
  require(pageBytes > 0 && budget >= 0, "a store of pages that take memory, within a budget")

  // In order of use. `used` touches a chain from its last page to its first. Each page is
  // marked as used before the page that precedes it in the chain. The page used longest ago
  // is the last page of its chain. The page that makes room is always the end of a chain,
  // never a page that others depend on.
  private val pages = Lru[Key, P](Long.MaxValue)
  // The pages written under the fixed schedule of passes. A replay may take these pages.
  private val fixed = mutable.HashSet.empty[Key]
  // Memory freed by pages that made room, to be written again.
  private val spare = mutable.ArrayBuffer.empty[P]
  private val (lookups, hits, restored, parked, evicted) = (new LongAdder, new LongAdder, new LongAdder, new LongAdder, new LongAdder)

  private val most = budget / pageBytes

  // The last whole page of every prompt that arrived, with what later prompts had after
  // it. It tells a conversation apart from a prompt that is asked once.
  private val ends = Lru[Key, Went](ParkedStore.Ends)

  /** A prompt with chain `keys` arrives. If the chain holds the last whole page of an earlier
    * prompt and the page after it, the prompt continued from that earlier prompt. The first
    * prompt to continue records the page after it. If another prompt continues with a different
    * page, that page is a shared beginning, such as a system prompt before short questions,
    * and not a conversation. The prompt's own last whole page is remembered for prompts that
    * come after it.
    */
  def arrived(keys: IndexedSeq[Key]): Unit =
    for (key, next) <- keys.zip(keys.drop(1)) do ends.get(key).foreach {
      case Went.Nowhere                      => ends.put(key, Went.On(next))
      case Went.On(other) if other != next   => ends.put(key, Went.Apart)
      case _                                 => ()
    }
    keys.lastOption.foreach(ends.getOrElseUpdate(_)(Went.Nowhere): Unit)

  /** Whether the conversation of chain `keys` has come back. The chain holds the last whole
    * page of an earlier prompt, followed by the page a later prompt continued with. Only such
    * a conversation is worth a copy to the host. On a fast card the copy takes longer than
    * reading a short prompt again. A prompt that was asked once and does return is read again.
    */
  def cameBack(keys: IndexedSeq[Key]): Boolean =
    keys.zip(keys.drop(1)).exists((key, next) => ends.get(key).contains(Went.On(next)))

  /** Whether the next parked page takes its memory from the host. It does when no page waits
    * to be reused and the budget has room for another page.
    */
  def fresh: Boolean = spare.isEmpty && pages.size < most

  /** Whether the store can still take host memory for more pages. While it can, the price of
    * that memory counts for every page the store keeps, whenever the memory was taken.
    */
  def grows: Boolean = pages.size < most

  /** Takes in memory reserved in advance. `ahead` is asked for the memory that `count` more
    * pages need and gives what it has.
    */
  def stock(count: Int)(ahead: Int => Seq[P]): Unit =
    spare ++= ahead((Math.min(count, most - pages.size) - spare.length).max(0L).toInt)
    // Pages may have been parked while the reservation was being made. Memory that is too much goes back.
    Iterator.continually(unused()).take((pages.size + spare.length - most).max(0L).toInt).flatten.foreach(host.free)

  def use: ParkedUse =
    ParkedUse((pages.size + spare.length) * pageBytes, budget, pages.size, lookups.sum(), hits.sum(), restored.sum(), parked.sum(), evicted.sum())

  /** Counts a prompt the store was asked about, and the tokens it got back. */
  def asked(tokens: Int): Unit =
    lookups.increment()
    if tokens > 0 then
      hits.increment()
      restored.add(tokens)

  /** The kept pages of chain `keys`, from its first page to the first page not kept. With
    * `fixedOnly`, it stops at the first page that was not written under the fixed schedule.
    * This counts as a use of each page returned.
    */
  def leading(keys: Iterator[Key], fixedOnly: Boolean = false): IndexedSeq[P] =
    val found = keys.map(key => key -> pages.get(key).filter(_ => !fixedOnly || fixed(key))).takeWhile(_(1).isDefined).toIndexedSeq
    used(found.map(_(0)))
    found.flatMap(_(1))

  /** How many pages of chain `keys`, starting from its first page, were written under the fixed schedule. */
  def fixedLeading(keys: Iterator[Key]): Int = keys.takeWhile(fixed).length

  /** Whether every page of `keys` is kept. This does not count as a use of them. */
  def holds(keys: IndexedSeq[Key]): Boolean = keys.forall(pages.contains)

  /** Gives up the pages of `keys` that are kept. This is for pages that are useless without
    * the others of their state, and for pages whose writing failed.
    */
  def drop(keys: IndexedSeq[Key]): Unit = for key <- keys; page <- pages.remove(key) do
    fixed -= key
    spare += page

  // From the last to the first, so that the first page is the one used last.
  private def used(chain: IndexedSeq[Key]): Unit = chain.reverseIterator.foreach(pages.get(_): Unit)

  /** Keeps the chain `keys` from its first page as far as the budget allows. A page that is
    * not kept yet gets memory and is written by `write(page, memory)`. The `page` argument is
    * its number in the chain. The first `fixedPages` pages were written under the fixed
    * schedule. Pages of other chains that were used longest ago make room. The method returns
    * how many pages of the chain are kept now, starting from its first page. The incoming
    * prefix `besides` stays available to the request that takes the slot.
    *
    * If a write fails, its memory is kept for another page and the failure is thrown on. The
    * pages written before the failure stay.
    */
  def park(keys: IndexedSeq[Key], fixedPages: Int = 0, besides: IndexedSeq[Key] = IndexedSeq.empty)(write: (Int, P) => Unit): Int =
    val chain = keys.take(Math.min(most, Int.MaxValue).toInt)
    val protectedPages = leading(besides.iterator).length
    // Touch both prefixes before allocating so their pages are newer than any eviction candidate.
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

  /** Memory for another page while `kept` pages must stay. It comes from the memory of a page
    * that made room, from memory the host gives within the budget, or from the page of another
    * chain that was used longest ago. None when every page must stay.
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

  /** Gives the host back `bytes` of memory, or all the memory the store has. Unused memory
    * goes first, then the pages used longest ago. Returns the bytes given back.
    */
  def giveBack(bytes: Long): Long =
    val count = Math.min(Math.ceilDiv(Math.max(bytes, 0L), pageBytes), pages.size.toLong + spare.length).toInt
    Iterator.continually(unused().orElse(dropped())).take(count).flatten.foreach(host.free)
    count * pageBytes

  /** Gives back what the host is short of (`Host.short`), as far as the store can. */
  def relieve(): Long =
    val short = host.short
    if short > 0 then giveBack(short) else 0L

  /** No page counts as written under the fixed schedule any more, because the schedule changed. */
  def unfix(): Unit = fixed.clear()

  /** Gives all memory back. */
  def close(): Unit = giveBack(Long.MaxValue): Unit

private[scallama] object ParkedStore:
  /** The positions a page holds: the same positions as a page of shared keys and values. */
  val Rows: Int = KvPages.BlockSize

  /** How many prompt ends a store remembers. The ones used longest ago make room. Each end
    * holds at most two keys, and all of them take some megabytes in total. This is a stated
    * default. It is far more than the conversations a store of any budget holds, so prompts that
    * are asked once in between do not make it forget a conversation.
    */
  val Ends: Int = 65536

  /** What later prompts had after a prompt's last whole page. */
  private enum Went:
    /** No prompt continued from it. */
    case Nowhere
    /** A prompt continued from it with page `next`. */
    case On(next: Key)
    /** Prompts continued from it with pages that differ from each other. */
    case Apart

  /** Where the memory of pages comes from. */
  trait Host[P]:
    /** Memory for a page of `bytes`, or None where the host does not have the memory to spare now. */
    def allocate(bytes: Long): Option[P]
    def free(page: P): Unit
    /** How many bytes the host is short of the memory it has to keep free; 0 where it has those bytes. */
    def short: Long

  /** The key of a page: 128 bits of a SHA-256 digest. */
  final case class Key(high: Long, low: Long)

  private def digest(feed: MessageDigest => Unit): Key =
    val sha = MessageDigest.getInstance("SHA-256")
    feed(sha)
    val bytes = ByteBuffer.wrap(sha.digest())
    Key(bytes.getLong(), bytes.getLong())

  /** The seed every chain of an engine's conversations with `salt` begins from. `identity`
    * says what the keys and values belong to (the model, the layout and the format of its
    * cache), so pages of another model or format are never found. The `cache_salt` of a
    * request keeps conversations of different salts apart. Each part is preceded by its
    * length, so no two pairs make the same seed.
    */
  def seed(identity: String, salt: String): Key = digest { sha =>
    for part <- Seq(identity, salt) do
      sha.update(ByteBuffer.allocate(4).putInt(0, part.length))
      part.foreach { unit =>
        sha.update((unit >> 8).toByte)
        sha.update(unit.toByte)
      }
  }

  /** The keys of the whole pages of the first `length` inputs. Each key is made from the key
    * of the page before it (`seed` before the first page) and the page's token ids. A
    * key is made only when it is asked for. The chain ends before the first page that holds anything other than
    * tokens. The number of a row of an image or of sound does not say what it is.
    */
  def chain(seed: Key, length: Int)(input: Int => Input): Iterator[Key] =
    Iterator.range(0, length / Rows).scanLeft(Option(seed))((before, page) => before.flatMap(next(_, page, input))).drop(1).takeWhile(_.isDefined).flatten

  /** The keys of the `count` pages of a state. The state follows the page with key `before`
    * and the inputs `rest`, which are fewer than a page holds. None where `rest` holds anything
    * other than tokens. No page of rows has such a key: the key of a row page uses fewer
    * bytes, while this key always uses the full size.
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
