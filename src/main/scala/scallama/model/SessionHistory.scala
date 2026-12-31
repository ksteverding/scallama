package scallama.model

import scallama.Top
import scallama.backend.KvLayout
import scala.collection.mutable

/** Input identities before the oldest position the sequence can rewind to still count for
  * prefix comparison. Rewinding the recent tail never makes an evicted key available again.
  *
  * The thread running the session owns its history. In the engine this is the scheduler.
  * The scheduler sets the salt before rewinding and binds the media after comparing prefixes.
  *
  * @param places whether the sequence goes back only to marks where the state of its layers
  *               was kept. Such a mark keeps what the rings held before it (`LayerMemory`),
  *               so nothing of the sequence is lost where a ring goes round
  */
private[scallama] final class SessionHistory(layout: KvLayout, places: Boolean = false):
  private val past   = mutable.ArrayBuffer.empty[Input]
  private val recent = mutable.ArrayDeque.empty[Input]

  // The cache_salt of the request whose history this slot holds. Another client's salt makes
  // the history look like an empty prefix, and an empty cache has no salt of its own.
  // The scheduler assigns it to a slot. The draft copies it only after resetting a mismatched prefix.
  var cacheSalt: String = ""

  // One committed prompt boundary in this history. Its token identities are already stored above.
  private final case class Output(end: Int, scores: Array[Float] | Top):
    def width: Int = scores match
      case all: Array[Float] => all.length
      case top: Top          => top.values.length
  private var output = Option.empty[Output]

  // End of the contiguous prefix written by complete prefill blocks under the active schedule.
  private var fixedEnd = 0
  def fixedPrefix: Int = fixedEnd
  def certify(end: Int): Unit =
    require(end >= 0 && end <= length)
    fixedEnd = end

  def outputAt(end: Int, needed: Int): Option[Array[Float] | Top] =
    output.collect { case saved if saved.end == end && saved.width >= needed => saved.scores }

  /** Copies the row out of pass scratch. Another row in the same batch can have asked for
    * many more scores.
    */
  def saveOutput(row: Array[Float] | Top, width: Int, vocabulary: Int): Array[Float] | Top =
    require(length > 0 && width > 0 && width <= vocabulary)
    val scores: Array[Float] | Top = row match
      case all: Array[Float] =>
        require(all.length == vocabulary)
        if 2L * width >= vocabulary then all.clone() else Top.of(all, width)
      case top: Top =>
        require(top.indices.length >= width && top.values.length >= width)
        if width == vocabulary then
          val all = new Array[Float](vocabulary)
          scallama.loop(width)(i => all(top.indices(i)) = top.values(i))
          all
        else Top(top.indices.take(width), top.values.take(width))
    output = Some(Output(length, scores))
    row match
      case top: Top => top // already sorted, including when the saved copy is dense
      case _        => scores

  def invalidatePrompt(): Unit =
    certify(0)
    forgetOutput()

  def forgetOutput(): Unit = output = None

  def forgetMark(at: Int): Unit = if output.exists(_.end == at) then forgetOutput()

  def length: Int = past.length + recent.length
  def apply(i: Int): Input = if i < past.length then past(i) else recent(i - past.length)
  /** The input `back` positions before the end, if the history holds that many. */
  def earlier(back: Int): Option[Input] = Option.when(back >= 1 && back <= length)(apply(length - back))

  // Source numbers packed into inputs can repeat while a session still holds the earlier media.
  private val sources = mutable.Map.empty[SourceId, String]
  private val frames = mutable.Set.empty[SourceId]
  def sourceKeys: collection.Map[SourceId, String] = sources
  /** The sources that are a video's frames. */
  def videoSources: collection.Set[SourceId] = frames

  def bindSources(keys: Map[SourceId, String], videos: Set[SourceId] = Set.empty): Unit =
    sources.clear()
    sources.addAll(keys)
    frames.clear()
    frames.addAll(videos): Unit

  def boundPrefix(prompt: Array[Input], keys: collection.Map[SourceId, String]): Int =
    val count = commonPrefix(prompt)
    if keys.isEmpty || keys.forall((id, key) => sources.get(id).contains(key)) then count
    else Iterator.range(0, count).find(i => prompt(i).source.exists(id => keys.get(id) != sources.get(id))).getOrElse(count)

  def blockBoundary(at: Int): Boolean =
    at <= 0 || at >= length || !apply(at).block.exists(apply(at - 1).block.contains)

  def commonPrefix(prompt: Array[Input]): Int = same(0, Math.min(prompt.length, length))(prompt(_))

  /** How many inputs from the start `other` has too. It is known to have those before `from`. */
  def commonPrefix(other: SessionHistory, from: Int): Int = same(from, Math.min(other.length, length))(other(_))

  private inline def same(from: Int, until: Int)(inline other: Int => Input): Int =
    Iterator.range(from, until).find(i => other(i) != apply(i)).getOrElse(until)

  // The inputs before this position have been here since the last call of `noted`.
  private var unchanged = 0

  /** How many inputs from the start are those that were here when `noted` was last called. One
    * reader can keep up with the history this way, whatever was taken back and read in between.
    */
  def stayed: Int = unchanged
  def noted(): Unit = unchanged = length

  def append(inputs: Array[Input]): Unit =
    recent ++= inputs
    wroteThrough(length)

  def wroteThrough(end: Int): Unit = if !places then
    val floor = layout.rewindFloor(end)
    if floor > past.length then
      for _ <- past.length until floor do past += recent.removeHead()
      if output.exists(_.end < floor) then forgetOutput()

  /** Whether a pass of `n` inputs can be rewound with only `keepNew` of them kept. Where a
    * ring of keys has wrapped, the rows a pass writes take the place of the oldest rows, and
    * what a rewind would need of them is gone.
    */
  def takesBack(n: Int, keepNew: Int = 1): Boolean = layout.rewindFloor(length + n) <= length + keepNew

  def reachable(keep: Int): Int =
    // A cut through an image also changes what its earlier rows could see.
    val end = Math.clamp(keep, 0, length)
    val block = Option.when(end < length)(apply(end)).flatMap(_.block)
    val whole = block.fold(end)(id => Iterator.iterate(end)(_ - 1).dropWhile(i => i > 0 && apply(i - 1).block.contains(id)).next())
    if whole < past.length then 0 else whole

  def truncate(keep: Int): Unit =
    fixedEnd = fixedEnd.min(keep)
    unchanged = unchanged.min(keep)
    if output.exists(_.end > keep) then forgetOutput()
    if keep == 0 then past.clear()
    recent.takeInPlace(keep - past.length)
