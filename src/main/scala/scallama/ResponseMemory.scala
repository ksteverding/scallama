package scallama

import java.util.concurrent.atomic.AtomicReference

/** A claim on the response memory held by a request, given back once. */
private[scallama] final class OutputClaim:
  private val claims = AtomicReference(List.empty[() => Unit])
  def hold(): Unit = claims.set(ResponseMemory.borrow())
  def release(): Unit = claims.getAndSet(Nil).foreach(_())

/** A generated response belongs to the model during a command, and to its submitting
  * thread between commands and while it is rendered. During streaming, the two can charge
  * the same budget at the same time. Reserve memory in advance in blocks, so that most
  * charges only add to the used byte count.
  */
private[scallama] final class ResponseMemory(reserve: Long => Boolean):
  private var used = 0L
  private var capacity = 0L

  def charge(bytes: Long): Unit = synchronized {
    val needed = Math.addExact(used, bytes)
    if needed > capacity then
      val block = Math.max(needed, capacity + (64L << 10))
      if reserve(block) then capacity = block
      else if reserve(needed) then capacity = needed
      else throw ResponseMemory.Exceeded()
    used = needed
  }

  /** The writer gives back the memory of a chunk after flushing it. Only the charges
    * made here belong to the chunk. The scheduler can still be charging for later rows.
    */
  def writing(bytes: Long)(send: => Unit): Unit =
    lazy val part: ResponseMemory = ResponseMemory { needed =>
      try { charge(needed - part.capacity); true }
      catch case _: ResponseMemory.Exceeded => false
    }
    try ResponseMemory.scope.withValue(part) { part.charge(bytes); send }
    finally charge(-part.capacity)

private[scallama] object ResponseMemory:
  // Reserve for the JSON tree and its rendered copies. The allowances are chosen, not measured.
  def envelopeBytes(modelLength: Int): Long = 4096L + 32L * modelLength
  def itemBytes(text: String, overhead: Long = 1024L): Long = overhead + 64L * text.length

  /** A token in a list of likely tokens: its fixed part, and all of it. Each byte becomes a boxed JSON number. */
  val TokenEntry: Long = 1536L
  def tokenBytes(text: String, bytes: Array[Byte]): Long = TokenEntry + 48L * text.length + 160L * bytes.length

  /** Writers building a whole answer allow two bytes per UTF-16 unit. The piece overhead is chosen, not measured. */
  def chargePiece(text: String): Unit = current.foreach(_.charge(64L + 2L * text.length))

  final case class Exceeded() extends Exception("response exceeds the available host memory")
  val scope = ScopedValue.newInstance[ResponseMemory]()
  def current: Option[ResponseMemory] = Option.when(scope.isBound)(scope.get())

  // A streamed generation borrows both nested reservations (result and handover).
  private type Hold = () => (() => Unit)
  private val claims = ScopedValue.newInstance[List[Hold]]()
  private def activeClaims: List[Hold] = if claims.isBound then claims.get() else Nil
  def withClaim[A](hold: Hold)(work: => A): A =
    claims.withValue(hold :: activeClaims)(work)
  def borrow(): List[() => Unit] = activeClaims.map(_())
