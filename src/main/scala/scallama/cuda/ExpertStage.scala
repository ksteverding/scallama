package scallama.cuda

import scallama.Sizes.aligned
import scallama.backend.Closing
import java.util.concurrent.{CompletableFuture, CompletionException, Executors}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

/** Device memory for experts that a batch reads without bringing them into its pool. They stay
  * valid until another layer's experts are staged, so all batches of a pass through one layer
  * share them. While the GPU computes a layer, the link brings the experts that the next layer
  * is likely to lack before that layer asks for them (`ahead`): a prompt's pass uses most experts
  * of every layer, and which ones it uses is known only when that layer's turn comes.
  *
  * The current layer and the next layer fill the memory from its two ends, and the ends swap
  * with every layer. The products of the layer before the current one are done when the current
  * layer's choices are known, so what is written is never being read.
  *
  * @param area the memory, of at least so many bytes; it stays where it is
  * @param send brings experts to where they go and returns when they are there; any thread may call it
  */
private[cuda] final class ExpertStage(area: Long => DevPtr, send: Seq[ExpertUploads.Item] => Unit) extends AutoCloseable:
  import ExpertStage.*

  private var current = Held(None, low = true, Map.empty, 0L)
  private var flight  = Option.empty[Flight]
  private val worker  = Executors.newSingleThreadExecutor(Thread.ofPlatform().daemon().name("expert-ahead").factory())

  /** Where `experts` are, after bringing those that are not here.
    *
    * @param owner  who owns the memory: a layer staged for one owner is not found by another. What
    *               is staged stays valid for any later pass, because an expert's weights never change
    * @param extent bytes of the memory
    * @param next   the experts the next layer lacks, those it is most likely to use first
    */
  def addresses(owner: AnyRef, set: DevExperts, experts: Seq[Int], extent: Long, next: => Option[Next]): Placed =
    val size = aligned(extent, DevExperts.LoadBoundary)
    val mine = Some((owner, set))
    val turned = current.owner != mine
    val landed = if turned then halt() else None
    if turned then current = landed.filter(_.owner == mine).getOrElse(Held(mine, !current.low, Map.empty, 0L))
    val early = if turned then current.at.size else 0
    // A layer that lacks nothing takes no memory, so none is held where every expert has a slot.
    lazy val base = area(size)
    val fresh = experts.filterNot(current.at.contains)
    val grown = if fresh.isEmpty then current else current.adding(set, fresh, base, size)
    // Where the layer lacks more than its end holds, it takes the other end too.
    if flight.exists(_.bytes + grown.bytes > size) then halt(): Unit
    if fresh.nonEmpty then send(fresh.map(e => ExpertUploads.Item(set, e, grown.at(e))))
    current = grown
    if turned then for following <- next do
      val room = ((size - current.bytes) / following.set.slotBytes).toInt
      val likely = following.lacking.take(Math.ceilDiv(following.lacking.size * experts.size, following.of.max(1)).min(room))
      if likely.nonEmpty then
        val held = Held(Some((owner, following.set)), !current.low, Map.empty, 0L)
        flight = Some(Flight(held.adding(following.set, likely, base, size), likely))
    Placed(experts.map(e => e -> current.at(e)).toMap, fresh.size, early, landed.fold(0L)(_.bytes) + fresh.size * set.slotBytes)

  /** `extent` bytes of the memory for whatever else is to be written there, which continues until
    * the next `addresses`. Nothing writes there except through this and `addresses`.
    */
  def cleared(extent: Long): DevPtr =
    forget()
    area(aligned(extent, DevExperts.LoadBoundary))

  /** Forgets what is staged: stops what is on its way there, and nothing is found there any more. */
  def forget(): Unit =
    halt(): Unit
    current = Held(None, low = true, Map.empty, 0L)

  /** Stops the uploads for the next layer as soon as the group being sent has arrived, and
    * returns what has arrived.
    */
  private def halt(): Option[Held] =
    val ending = flight
    flight = None
    ending.map(_.land())

  /** Experts on their way for the next layer, a few at a time so that they can be stopped. */
  private final class Flight(plan: Held, experts: Seq[Int]):
    private val stopped = AtomicBoolean(false)
    private val arrived = AtomicInteger()
    private val set = plan.owner.get(1)
    val bytes: Long = plan.bytes
    private val done = CompletableFuture.runAsync(() =>
      for group <- experts.grouped(Group) if !stopped.get() do
        send(group.map(e => ExpertUploads.Item(set, e, plan.at(e))))
        arrived.addAndGet(group.size): Unit
    , worker)

    /** What has arrived. An upload that failed brought nothing, so the layer that needs it asks
      * once more and hears of the failure itself, rather than a later pass whose layers may need
      * nothing of it.
      */
    def land(): Held =
      stopped.set(true)
      try done.join(): Unit
      catch case _: CompletionException => ()
      val here = experts.take(arrived.get())
      plan.copy(at = plan.at.view.filterKeys(here.toSet).toMap, bytes = here.size * set.slotBytes)

  def close(): Unit = Closing.inOrder(() => halt(): Unit, worker.close)

private[cuda] object ExpertStage:
  /** @param of      how many experts the current layer lacks, some of which it has now asked for
    * @param lacking the experts that `set` lacks, the likeliest first
    */
  final case class Next(set: DevExperts, lacking: Seq[Int], of: Int)

  /** @param staged experts brought now; `early` those that came while the previous layer was
    *               computed
    * @param bytes  of all that came, including what came early for a layer that lacked nothing
    *               in the end
    */
  final case class Placed(at: Map[Int, DevPtr], staged: Int, early: Int, bytes: Long)

  /** The staged experts of a layer, occupying `bytes` bytes from the low or the high end. */
  private final case class Held(owner: Option[(AnyRef, DevExperts)], low: Boolean, at: Map[Int, DevPtr], bytes: Long):
    def adding(set: DevExperts, experts: Seq[Int], base: DevPtr, extent: Long): Held =
      val places = experts.zipWithIndex.map { (e, i) =>
        e -> (base + (if low then bytes + i * set.slotBytes else extent - bytes - (i + 1) * set.slotBytes))
      }
      copy(at = at ++ places, bytes = bytes + experts.size * set.slotBytes)

  private val Group = 4
