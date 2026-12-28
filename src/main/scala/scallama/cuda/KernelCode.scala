package scallama.cuda

import java.nio.charset.StandardCharsets.UTF_8
import scallama.backend.MemoryFault
import scala.util.control.NonFatal

/** A kernel module in a form the driver loads. It is PTX, which the driver translates for the
  * card as it loads it and keeps in its own cache, or device code for the card (a cubin),
  * which the driver takes as it is.
  */
private enum KernelCode:
  case Ptx(text: String)
  case Device(image: IArray[Byte])

  /** As it is kept on disk. */
  def bytes: Array[Byte] = this match
    case Ptx(text)     => text.getBytes(UTF_8)
    case Device(image) => IArray.genericWrapArray(image).toArray

private object KernelCode:
  // Drivers before CUDA 12.4 have no parameter query. NVRTC emits the same entries in PTX and device code.
  def parameters(ptx: String): Map[String, Int] =
    val entries = """\.entry\s+([^\s({;]+)\s*(?:\(([^)]*)\))?""".r
    val declarations = ptx.replaceAll("(?s)/\\*.*?\\*/|//[^\\n]*", " ")
    entries.findAllMatchIn(declarations).map { entry =>
      entry.group(1) -> Option(entry.group(2)).fold(0)(args => """\.param\b""".r.findAllIn(args).size)
    }.toMap

  private[cuda] def fallback[A](split: Boolean)(load: => A): Option[A] =
    try Some(load)
    catch case NonFatal(e) if MemoryFault.canRecover(e) && (!split || !scallama.DenseLoading.shortage(e)) => None

  /** Device code is an ELF file; PTX is text, which never begins with those bytes. */
  private val Elf = Array[Byte](0x7f, 'E', 'L', 'F')

  /** What was kept as `bytes`. */
  def of(bytes: Array[Byte]): KernelCode =
    if bytes.startsWith(Elf) then Device(IArray.unsafeFromArray(bytes)) else Ptx(String(bytes, UTF_8))

/** What NVRTC made of a source: the PTX, and device code where it was asked for and could be
  * made. Device code can be made only for a real card's target, not a virtual one.
  */
final case class Compiled(ptx: String, device: Option[IArray[Byte]]):
  /** What to give the driver, in the order to try: device code first, then the PTX if the
    * driver does not take the device code (a driver older than the compiler).
    */
  private[cuda] def forms: Seq[KernelCode] = device.map(KernelCode.Device(_)).toSeq :+ KernelCode.Ptx(ptx)
