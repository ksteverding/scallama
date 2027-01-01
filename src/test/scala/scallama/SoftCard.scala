package scallama

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, SymbolLookup}
import java.lang.foreign.ValueLayout.JAVA_LONG
import java.lang.invoke.MethodHandle
import java.nio.file.{Files, Path}

/** The card that the processor plays (`tools/softcard`), if that is the one the tests run on. It can do
  * what no real card does: have less memory from one moment to the next, refuse a chosen
  * allocation, and say what nobody has given back.
  */
private[scallama] object SoftCard:
  /** Why a test does not run on it: it is about time, about what NVIDIA's compiler writes, or about bits that a real card gave. */
  val Reason = "this needs a real card"

  private val library: Option[SymbolLookup] =
    sys.env.get("CUDA_HOME").map(Path.of(_, "lib64", "libcuda.so.1")).filter(Files.isRegularFile(_))
      .map(SymbolLookup.libraryLookup(_, Arena.global())).filter(_.find("softcard_memory").isPresent)

  def present: Boolean = library.isDefined

  /** All of `cases` on a real card. On this one, which takes a hundred times as long, the first of every `step`: among cases that
    * cross each other, a step that divides none of their numbers still meets each value of each.
    */
  def spread[A](step: Int, cases: Seq[A]): Seq[A] = if present then cases.grouped(step).map(_.head).toSeq else cases

  private def function(name: String, shape: FunctionDescriptor): MethodHandle =
    val at: MemorySegment = library.flatMap(l => Option(l.find(name).orElse(null))).getOrElse(throw AssertionError(s"no $name: the tests do not run on the software card"))
    Linker.nativeLinker().downcallHandle(at, shape)

  private lazy val memory = function("softcard_memory", FunctionDescriptor.ofVoid(JAVA_LONG))
  private lazy val refuse = function("softcard_refuse", FunctionDescriptor.ofVoid(JAVA_LONG, JAVA_LONG))
  private lazy val kind   = function("softcard_kind", FunctionDescriptor.ofVoid(JAVA_LONG, JAVA_LONG))
  private lazy val holding = function("softcard_held", FunctionDescriptor.of(JAVA_LONG))

  /** Runs `body` on a card of so many bytes. */
  def of[A](bytes: Long)(body: => A): A =
    memory.invokeExact(bytes): Unit
    try body
    finally memory.invokeExact(0L): Unit

  /** A kind of card: its compute capability times ten, and whether it is part of the host and shares its memory. */
  enum Kind(val generation: Int, val integrated: Boolean):
    case Usual  extends Kind(86, false)
    // The oldest that a toolkit still has kernels for. An instruction that came later does not compile for it.
    case Oldest extends Kind(52, false)
    case Shared extends Kind(121, true)

  /** Runs `body` on a card of that kind. */
  def as[A](card: Kind)(body: => A): A =
    kind.invokeExact(card.generation.toLong, if card.integrated then 1L else 0L): Unit
    try body
    finally kind.invokeExact(0L, 0L): Unit

  /** Every kind of card in turn, or the one there is where that is a real one. */
  def kinds: Seq[Option[Kind]] = if present then Kind.values.toSeq.map(Some(_)) else Seq(None)
  def as[A](card: Option[Kind])(body: => A): A = card.fold(body)(as(_)(body))

  /** Runs `body` while the card makes `after` more allocations and then refuses `count`. */
  def refusing[A](after: Long, count: Long)(body: => A): A =
    refuse.invokeExact(after, count): Unit
    try body
    finally refuse.invokeExact(0L, 0L): Unit

  /** The allocations, host blocks, streams and events that nobody has given back. */
  def held: Long = holding.invokeExact(): Long
