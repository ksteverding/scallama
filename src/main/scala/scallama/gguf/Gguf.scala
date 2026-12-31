package scallama.gguf

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.nio.charset.StandardCharsets
import java.nio.file.{Path, StandardOpenOption}
import scala.collection.immutable.VectorMap
import scala.collection.mutable
import scala.util.Using

/** Storage format of a tensor, as defined by ggml.
  *
  * @param id            the numeric id used in the GGUF file
  * @param blockElems    the number of weights stored per block
  * @param blockBytes    the size of one block in bytes
  */
enum GgmlType(val id: Int, val blockElems: Int, val blockBytes: Int):
  case F32  extends GgmlType(0, 1, 4)
  case F16  extends GgmlType(1, 1, 2)
  case Q4_0 extends GgmlType(2, 32, 18)
  case Q4_1 extends GgmlType(3, 32, 20)
  case Q5_0 extends GgmlType(6, 32, 22)
  case Q5_1 extends GgmlType(7, 32, 24)
  case Q8_0 extends GgmlType(8, GgmlType.Q8Values, GgmlType.Q8Bytes)
  case Q2_K extends GgmlType(10, 256, 84)
  case Q3_K extends GgmlType(11, 256, 110)
  case Q4_K extends GgmlType(12, 256, 144)
  case Q5_K extends GgmlType(13, 256, 176)
  case Q6_K extends GgmlType(14, 256, 210)
  case IQ2_XXS extends GgmlType(16, 256, 66)
  case IQ2_XS extends GgmlType(17, 256, 74)
  case IQ3_XXS extends GgmlType(18, 256, 98)
  case IQ4_NL extends GgmlType(20, 32, 18)
  case IQ3_S extends GgmlType(21, 256, 110)
  case IQ2_S extends GgmlType(22, 256, 82)
  case IQ1_M extends GgmlType(29, 256, 56)
  case IQ4_XS extends GgmlType(23, 256, 136)
  case BF16 extends GgmlType(30, 1, 2)
  case MXFP4 extends GgmlType(39, 32, 17)
  case NVFP4 extends GgmlType(40, 64, 36)
  case Q1_0 extends GgmlType(41, 128, 18)
  case Q2_0 extends GgmlType(42, 64, 18)
  case F8_E4M3 extends GgmlType(43, 1, 1)

  def byteSize(elems: Long): Long = Math.multiplyExact(elems / blockElems, blockBytes.toLong)

object GgmlType:
  // ggml's block_q8_0 stores one float16 scale followed by one signed byte per value.
  private[scallama] inline val Q8Values = 32
  private[scallama] inline val Q8ScaleBytes = 2
  private[scallama] inline val Q8Bytes = Q8ScaleBytes + Q8Values

  private val byId = values.map(t => t.id -> t).toMap
  def fromId(id: Int): Either[String, GgmlType] = id match
    case 19  => Left("unsupported IQ1_S tensor (ggml type id 19)")
    case 142 => Left("unsupported PQ2_0 tensor. Use the Q2_0 GGUF file instead.")
    case 143 => Left("unsupported PTQ1_0 tensor. Use the Q2_0 GGUF file instead.")
    case _   => byId.get(id).toRight(s"unsupported ggml tensor type id $id")

/** A metadata value. Integer widths share one type; arrays keep their element type. */
enum MetaValue:
  case Num(value: Long)
  case Real(value: Double)
  case Bool(value: Boolean)
  case Str(value: String)
  case Strs(values: IArray[String])
  case Nums(values: IArray[Int])
  case Reals(values: IArray[Float])
  /** A list of 64-bit numbers when one of them does not fit an `Int` (hash multipliers). The
    * bits of an unsigned number are kept as they are.
    */
  case Wides(values: IArray[Long])
  // Keep the raw Long readable without letting a high-bit uint64 pass as a negative Int.
  case WideUnsigned(bits: Long)

  // Keep long integer lists out of the metadata display and errors. Limit chosen, not measured.
  private inline val MaxInlineInts = 8

  def render: String = this match
    case Num(v)   => v.toString
    case Real(v)  => v.toString
    case Bool(v)  => v.toString
    case Str(v)   => if v.length > 80 then s"\"${v.take(77).replace("\n", "\\n")}...\"" else s"\"$v\""
    case Strs(v)  => s"[${v.length} strings]"
    case Nums(v)  => if v.length <= MaxInlineInts then v.mkString("[", ", ", "]") else s"[${v.length} ints]"
    case Reals(v) => s"[${v.length} floats]"
    case Wides(v) => if v.length <= MaxInlineInts then v.map(java.lang.Long.toUnsignedString).mkString("[", ", ", "]") else s"[${v.length} wide ints]"
    case WideUnsigned(bits) => java.lang.Long.toUnsignedString(bits)

/** A tensor stored in the file. `shape` is outermost-first (rows, cols), the reverse of the
  * on-disk order. `data` is a zero-copy view into the memory-mapped file.
  *
  * @param factors what multiplies the entries of an F8_E4M3 table or the blocks of an NVFP4 matrix: one
  *                factor, or one for each matrix of the outermost dimension (`Factors`). It is
  *                none where the file has none, which is a factor of one.
  */
final case class TensorInfo(name: String, shape: IArray[Int], tpe: GgmlType, data: MemorySegment, factors: Option[IArray[Float]]):
  def elems: Long =
    try TensorInfo.elements(shape)
    // A zero may come last here even when it came first in the file.
    catch case _: ArithmeticException if shape.contains(0) => 0L
  def rows: Int   = if shape.length >= 2 then shape(0) else 1
  def cols: Int   = shape(shape.length - 1)
  /** The factor for the values from element `at` to the end of its matrix. */
  def factor(at: Long): Float = factors.fold(1f)(f => f((at / (elems / f.length)).toInt))
  /** The same values as a matrix of one row. */
  def asRow: TensorInfo = copy(shape = IArray(1, Math.toIntExact(elems)))
  override def toString: String = s"$name ${shape.mkString("[", "×", "]")} $tpe"

object TensorInfo:
  private[gguf] def elements(shape: IArray[Int]): Long = shape.foldLeft(1L)((n, dim) => Math.multiplyExact(n, dim.toLong))

  /** A tensor of a format that has no factors. For NVFP4 and F8_E4M3, a part of a tensor or
    * another shape of it is a `copy`, which keeps the factors. A new tensor would lose them
    * unnoticed.
    */
  def apply(name: String, shape: IArray[Int], tpe: GgmlType, data: MemorySegment): TensorInfo =
    require(tpe != GgmlType.NVFP4 && tpe != GgmlType.F8_E4M3, s"$name is $tpe and says nothing of its factors")
    TensorInfo(name, shape, tpe, data, None)

/** A parsed, memory-mapped GGUF file, or the files of a split model read as one (`SplitParts`).
  * For a split model, the path and the metadata are the first part's, and the size and the
  * identity are those of all `files`. Each tensor's data lies in the mapping of its own part.
  * Closing the file unmaps the tensor data.
  */
final class GgufFile private (
    val files: Seq[Path],
    val byteSize: Long,
    private[scallama] val mappedIdentity: Option[String],
    val version: Int,
    val metadata: VectorMap[String, MetaValue],
    val tensors: VectorMap[String, TensorInfo],
    arena: Arena,
    stored: Option[VectorMap[String, TensorInfo]] = None,
    lent: Option[GgufFile] = None,
) extends AutoCloseable:
  def path: Path = files.head

  /** The tensors as the file stores them. `tensors` may have some of them taken apart
    * (`FusedRows`); an inventory of the file lists these stored tensors.
    */
  def storedTensors: VectorMap[String, TensorInfo] = stored.getOrElse(tensors)

  // Releasing a declined draft and unwinding a later target-load failure can both reach this
  // mapping. The arena itself accepts exactly one close.
  private lazy val unmap: Unit =
    try arena.close()
    finally lent.foreach(_.close())

  /** This file with the tensors `names` of `other`. This is for a model whose file leaves out a
    * tensor that another file has (a tuned Qwen4 without its n-gram table). The metadata, the
    * path and the identity stay this file's. The size counts what was taken. Closing the result
    * closes both files. This file must not be used or closed together with the result.
    */
  def supplied(other: GgufFile, names: Seq[String]): GgufFile =
    val taken = names.flatMap(other.tensorOpt)
    for t <- taken if tensors.contains(t.name) do
      throw GgufError(s"$path has the tensor '${t.name}' itself: ${other.path} is not needed for it")
    val size  = byteSize + taken.map(_.data.byteSize()).sum
    val added = taken.map(t => t.name -> t)
    new GgufFile(files, size, mappedIdentity, version, metadata, tensors ++ added, arena, stored.map(_ ++ added), Some(other))

  def close(): Unit = unmap

  /** The same mapping under other names: an encoder inside a model file, as a file of its own
    * would hold it. The memory stays this file's, so the result must not be closed or used after
    * this file is closed.
    */
  private[scallama] def presented(metadata: VectorMap[String, MetaValue], tensors: VectorMap[String, TensorInfo]): GgufFile =
    new GgufFile(files, tensors.valuesIterator.map(_.data.byteSize()).sum, mappedIdentity, version, metadata, tensors, arena)

  def tensor(name: String): TensorInfo =
    tensors.getOrElse(name, throw GgufError(s"tensor '$name' not found in $path"))

  def tensorOpt(name: String): Option[TensorInfo] = tensors.get(name)

  /** The metadata value under `key` as an `A`, if it is there and of that kind. */
  def get[A](key: String)(using reader: MetaReader[A]): Option[A] = metadata.get(key).flatMap(reader.read.lift)

  /** The metadata value under `key` as an `A`; an error if it is missing or of another kind. */
  def apply[A: MetaReader](key: String): A =
    val read  = summon[MetaReader[A]].read.lift
    val value = metadata.getOrElse(key, throw GgufError(s"metadata '$key' not found in $path"))
    read(value).getOrElse(throw GgufError(s"metadata '$key' has unexpected type: ${value.render}"))

/** How a metadata value is read as an `A`. An instance in scope lets `file[A](key)` and
  * `file.get[A](key)` work for that type.
  */
trait MetaReader[A]:
  def read: PartialFunction[MetaValue, A]

object MetaReader:
  private def of[A](pf: PartialFunction[MetaValue, A]): MetaReader[A] = new MetaReader[A] { val read = pf }

  private def outsideInt(text: String): Nothing = throw GgufError(s"$text is outside the range of an Int")

  private[gguf] def checkedInt(value: Long): Int =
    if value.isValidInt then value.toInt else outsideInt(value.toString)

  given int: MetaReader[Int] = of {
    case MetaValue.Num(v)                         => checkedInt(v)
    case MetaValue.WideUnsigned(bits) if bits < 0 => outsideInt(java.lang.Long.toUnsignedString(bits))
    case MetaValue.WideUnsigned(bits)             => checkedInt(bits)
  }
  given long: MetaReader[Long] = of {
    case MetaValue.Num(v)             => v
    case MetaValue.WideUnsigned(bits) => bits
  }
  given float: MetaReader[Float]           = of { case MetaValue.Real(v) => v.toFloat }
  given boolean: MetaReader[Boolean]       = of { case MetaValue.Bool(v) => v }
  given string: MetaReader[String]         = of { case MetaValue.Str(v) => v }
  given strings: MetaReader[IArray[String]] = of { case MetaValue.Strs(v) => v }
  given ints: MetaReader[IArray[Int]]      = of { case MetaValue.Nums(v) => v }
  given longs: MetaReader[IArray[Long]]    = of {
    case MetaValue.Nums(v)  => v.map(_.toLong)
    case MetaValue.Wides(v) => v
  }
  given floats: MetaReader[IArray[Float]]  = of { case MetaValue.Reals(v) => v }

/** A file in brief: the metadata entries that have one value each, the names of the tensors,
  * and the number of values in each metadata list (the size of a vocabulary, without its words).
  *
  * @param bytes the size of the file, or of all files of a split model
  */
final case class GgufSummary(values: Map[String, MetaValue], tensors: Set[String], lists: Map[String, Long] = Map.empty, bytes: Long = 0L):
  def string(key: String): Option[String] = values.get(key).collect(MetaReader.string.read)
  def number(key: String): Option[Long]   = values.get(key).collect(MetaReader.long.read)

final case class GgufError(message: String) extends RuntimeException(message)

object GgufFile:
  private val Magic            = 0x46554747 // "GGUF", little endian
  private val DefaultAlignment = 32L
  private val MaxRank          = 4 // ggml's GGML_MAX_DIMS: a shape has one to four dimensions

  /** A file as it lies on the disk: a model, or a part of one. */
  private final case class Mapped(path: Path, segment: MemorySegment, version: Int, metadata: VectorMap[String, MetaValue], tensors: VectorMap[String, TensorInfo]) extends Part:
    def number(key: String): Option[Long] = metadata.get(key).collect(MetaReader.long.read)
    def string(key: String): Option[String] = metadata.get(key).collect(MetaReader.string.read)
    def names: Iterable[String]           = tensors.keys

  /** Opens the model in the file at `path`, with the files next to it when it is the first part of a split model. */
  def open(path: Path): GgufFile = opened(path)((first, read) => SplitParts.of(first)(read))

  /** The same for a file from which one tensor is wanted: a later part suffices unless the table needs a scale from another part. */
  def openForTensor(path: Path): GgufFile =
    opened(path)((part, read) => SplitParts.forTensor(part, Factors.missingScale(part.tensors))(read))

  private def opened(path: Path)(gather: (Mapped, Path => Mapped) => Seq[Mapped]): GgufFile =
    val arena = Arena.ofShared()
    def read(path: Path): Mapped = named(path)(parse(path, mapped(path, arena)))
    try joined(gather(read(path), read), arena)
    catch
      case e =>
        arena.close()
        throw e

  private def mapped(path: Path, arena: Arena): MemorySegment =
    Using.resource(FileChannel.open(path, StandardOpenOption.READ))(channel => channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size(), arena))

  /** An error about a file includes the file's name. */
  private def named[A](path: Path)(read: => A): A =
    try read
    catch case GgufError(said) if !said.contains(path.toString) => throw GgufError(s"$path: $said")

  private def joined(parts: Seq[Mapped], arena: Arena): GgufFile =
    val first   = parts.head
    // Some writers give every tensor four dimensions. A padded vector identifies the convention, and a
    // part that holds only expert matrices has none, so all parts are asked together. One part alone is
    // asked by its norms, because a matrix can have four dimensions of its own with ones in front.
    def padded(parts: Seq[Mapped], vector: String => Boolean) =
      def all = parts.iterator.flatMap(_.tensors.valuesIterator)
      all.forall(_.shape.length == MaxRank) && all.exists(t => vector(t.name) && t.shape.init.forall(_ == 1))
    val every  = padded(parts, _ => true)
    val stored = VectorMap.from(parts.iterator.flatMap { part =>
      if every || padded(Seq(part), _.endsWith("norm.weight")) then part.tensors.iterator.map((name, t) => name -> t.copy(shape = t.shape.drop(t.shape.init.takeWhile(_ == 1).length)))
      else part.tensors.iterator
    })
    val family  = first.string("general.architecture")
    val tensors = FusedRows.apart(family, Factors.joined(stored), key => family.flatMap(f => first.number(s"$f.$key")).filter(_.isValidInt).map(_.toInt))
    val ids     = parts.flatMap(part => MappedIdentity(part.path, part.segment))
    new GgufFile(parts.map(_.path), parts.map(_.segment.byteSize()).sum, Option.when(ids.size == parts.size)(ids.mkString("+")), first.version, first.metadata, tensors, arena,
      Option.unless(tensors eq stored)(stored))

  /** What the file at `path` says about itself in brief: what kind of model it is. The metadata
    * lists are passed over (a vocabulary is a list of a hundred thousand words). Of its tensors,
    * only the names are read. So this takes a millisecond where opening the file takes a hundred.
    */
  def summary(path: Path): GgufSummary =
    val parts = SplitParts.of(brief(path))(brief)
    parts.head.said.copy(tensors = parts.flatMap(_.names).toSet, bytes = parts.map(_.said.bytes).sum)

  /** Read one header before the remaining files have been downloaded. */
  private[scallama] def partSummary(path: Path): GgufSummary = brief(path).said

  private final case class Brief(path: Path, said: GgufSummary) extends Part:
    export said.{number, string}
    def names: Iterable[String] = said.tensors

  private enum SummaryEntry:
    case Scalar(value: MetaValue)
    case ListLength(count: Long)

  private def brief(path: Path): Brief =
    Using.resource(Arena.ofConfined()) { arena =>
      named(path) {
        val segment = mapped(path, arena)
        val in      = Cursor(segment)
        val head    = header(path, in)
        val entries = in.entries(head.metaCount) {
          case MetaType.Array => SummaryEntry.ListLength(in.skipList())
          case tpe            => SummaryEntry.Scalar(in.value(tpe))
        }.toMap
        val values = entries.collect { case (key, SummaryEntry.Scalar(value)) => key -> value }
        val lists  = entries.collect { case (key, SummaryEntry.ListLength(count)) => key -> count }
        val names = Vector.fill(head.tensorCount) {
          val name = in.string()
          in.skip(in.rank(name) * 8L + 12) // its dimensions, its type and where it lies
          name
        }
        val tensors = names.toSet
        if tensors.size != head.tensorCount then duplicate(names.iterator)
        Brief(path, GgufSummary(values, tensors, lists, segment.byteSize()))
      }
    }

  /** The version of the file and how many tensors and metadata entries it has. */
  private final case class Header(version: Int, tensorCount: Int, metaCount: Int)

  private def header(path: Path, in: Cursor): Header =
    if in.remaining < 24 || in.i32() != Magic then throw GgufError(s"$path is not a GGUF file")
    val version = in.i32()
    if version < 2 || version > 3 then throw GgufError(s"unsupported GGUF version $version")
    val tensors = in.i64()
    val entries = in.i64()
    if tensors < 0 || entries < 0 then throw GgufError(s"$path: negative GGUF header count ($tensors tensors, $entries metadata entries)")
    val tensorCount = MetaReader.checkedInt(tensors)
    val metaCount   = MetaReader.checkedInt(entries)
    // With empty names, a rank-one tensor needs 32 bytes and a one-byte metadata value needs 13.
    if tensorCount * 32L + metaCount * 13L > in.remaining then
      throw GgufError(s"$path: $tensorCount tensors and $metaCount metadata entries exceed the bytes left in the file")
    Header(version, tensorCount, metaCount)

  private def parse(path: Path, seg: MemorySegment): Mapped =
    val in        = Cursor(seg)
    val head      = header(path, in)
    val meta      = VectorMap.from(in.entries(head.metaCount)(in.value))
    val raws      = Vector.fill(head.tensorCount)(tensor(in))
    val alignment = meta.get("general.alignment").collect(MetaReader.long.read).getOrElse(DefaultAlignment)
    val data      = TensorData(path, seg, alignment, in.position)
    Mapped(path, seg, head.version, meta, data.tensors(raws))

  private final case class Raw(name: String, shape: IArray[Int], tpe: GgmlType, offset: Long, size: Long):
    def end: Long = offset + size

  private def tensor(in: Cursor): Raw =
    val name = in.string()
    val dims = Array.fill(in.rank(name)) {
      val dimension = in.i64()
      if dimension < 0 || dimension > Int.MaxValue then
        throw GgufError(s"tensor '$name': a dimension of $dimension does not fit the range the engine can address")
      dimension.toInt
    }
    val tpe  = GgmlType.fromId(in.i32()).fold(msg => throw GgufError(s"tensor '$name': $msg"), identity)
    if dims(0) % tpe.blockElems != 0 then
      throw GgufError(s"tensor '$name': a row of ${dims(0)} is not whole $tpe blocks of ${tpe.blockElems}: the file is damaged")
    val elems = elementCount(name, dims)
    // On disk the fastest-changing dimension comes first.
    Raw(name, IArray.unsafeFromArray(dims.reverse), tpe, in.i64(), blockBytes(name, tpe, elems))

  private final class TensorData(path: Path, seg: MemorySegment, alignment: Long, headerEnd: Long):
    if alignment <= 0 || (alignment & (alignment - 1)) != 0 then throw GgufError(s"an alignment of $alignment is not a positive power of two: the file is damaged")
    private val dataStart = alignedStart(path, alignment, headerEnd)

    def tensors(raws: Vector[Raw]): VectorMap[String, TensorInfo] =
      val stored = VectorMap.from(raws.map { r =>
        val at = tensorStart(r.name, dataStart, r.offset)
        if r.offset % alignment != 0 then throw GgufError(s"tensor '${r.name}': data offset ${r.offset} is not aligned to $alignment bytes")
        r.name -> TensorInfo(r.name, r.shape, r.tpe, dataSlice(r.name, seg, at, r.size), None)
      })
      if stored.size != raws.size then duplicate(raws.iterator.map(_.name))
      checkRanges(raws)
      stored

    private def checkRanges(raws: Vector[Raw]): Unit =
      val occupied = raws.filter(_.size > 0).sortBy(_.offset)
      for i <- occupied.indices do
        val left  = occupied(i)
        val right = occupied.lift(i + 1)
        right.foreach { next =>
          if left.end > next.offset then throw GgufError(s"tensor '${next.name}': its data overlaps '${left.name}'")
        }
        if left.tpe == GgmlType.NVFP4 then checkNvfp4(left, right)

    // Some files use the same type number for blocks of 40 bytes, which would read as noise.
    // A tensor whose aligned next offset is the same under both block sizes fits either layout.
    // Otherwise the next tensor or the end of the file tells the two apart.
    private def checkNvfp4(left: Raw, right: Option[Raw]): Unit =
      val longer = left.offset + left.size / left.tpe.blockBytes * 40L
      val next36 = alignedStart(path, alignment, left.end)
      val next40 = alignedStart(path, alignment, longer)
      val fits40 = right match
        case Some(next) => next.offset == next40
        case None =>
          val end = seg.byteSize() - dataStart
          end == next40 || end == longer
      if next36 != next40 && fits40 then
        throw GgufError(s"tensor '${left.name}': its NVFP4 blocks are longer than the ${left.tpe.blockBytes} bytes of the format: the file was written before the format was settled")

  /** Find the repeated name only when the table has fewer names than entries. */
  private def duplicate(names: Iterator[String]): Nothing =
    val seen = mutable.HashSet.empty[String]
    val name = names.find(name => !seen.add(name)).get
    throw GgufError(s"duplicate tensor name '$name'")

  /** The number of elements a tensor holds. The product is checked, because a wrapped count
    * would describe a size shorter than the rows that its shape names.
    */
  private def elementCount(name: String, dims: Array[Int]): Long =
    try TensorInfo.elements(IArray.unsafeFromArray(dims))
    catch
      case _: ArithmeticException =>
        throw GgufError(s"tensor '$name': its dimensions hold more elements than a 64-bit count: the file is damaged")

  /** The bytes of `elems` elements of `tpe`. The block count is checked for the same reason as
    * the element count: a wrapped size would leave a slice short of the shape.
    */
  private def blockBytes(name: String, tpe: GgmlType, elems: Long): Long =
    try tpe.byteSize(elems)
    catch
      case _: ArithmeticException =>
        throw GgufError(s"tensor '$name': its $elems $tpe elements take more bytes than a 64-bit count: the file is damaged")

  /** Where the tensor data begins: the header's end rounded up to the file's alignment. */
  private def alignedStart(path: Path, alignment: Long, position: Long): Long =
    try scallama.Sizes.aligned(position, alignment)
    catch
      case _: ArithmeticException =>
        throw GgufError(s"$path: an alignment of $alignment puts the tensor data beyond what a file can address: the file is damaged")

  /** Where a tensor's data begins. A negative offset would point the slice into the header
    * instead of the weights. So would an offset whose sum with the data start wraps.
    */
  private def tensorStart(name: String, dataStart: Long, offset: Long): Long =
    if offset < 0 then throw GgufError(s"tensor '$name': a data offset of $offset is negative: the file is damaged")
    try Math.addExact(dataStart, offset)
    catch
      case _: ArithmeticException =>
        throw GgufError(s"tensor '$name': a data offset of $offset puts its data beyond what a file can address: the file is damaged")

  /** The tensor's data as a slice of the file, its range checked before the slice is made. */
  private def dataSlice(name: String, seg: MemorySegment, at: Long, size: Long): MemorySegment =
    if at < 0 || size < 0 || at > seg.byteSize() - size then
      throw GgufError(s"tensor '$name': its data at byte $at of $size bytes does not lie in the file of ${seg.byteSize()} bytes: the file is damaged or was not fetched to its end")
    seg.asSlice(at, size)

  /** Sequential little-endian reader over the mapped file. */
  private final class Cursor(seg: MemorySegment):
    private val I8  = ValueLayout.JAVA_BYTE
    private val I16 = ValueLayout.JAVA_SHORT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
    private val I32 = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
    private val I64 = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
    private val F32 = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)
    private val F64 = ValueLayout.JAVA_DOUBLE_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN)

    private var at = 0L
    def position: Long = at

    private inline def advance[A](n: Int)(inline read: Long => A): A =
      within(n)
      val v = read(position)
      at += n
      v

    def i8(): Byte    = advance(1)(seg.get(I8, _))
    def i16(): Short  = advance(2)(seg.get(I16, _))
    def i32(): Int    = advance(4)(seg.get(I32, _))
    def i64(): Long   = advance(8)(seg.get(I64, _))
    def f32(): Float  = advance(4)(seg.get(F32, _))
    def f64(): Double = advance(8)(seg.get(F64, _))

    def remaining: Long = seg.byteSize - position

    /** Returns `bytes` if the rest of the file holds that many bytes; a damaged file names lengths it has not. */
    private def within(bytes: Long): Long =
      if bytes < 0 || bytes > remaining then throw GgufError(s"a length of $bytes at byte $position is beyond the file: the file is damaged")
      bytes

    def skip(bytes: Long): Unit = at += within(bytes)

    def rank(name: String): Int =
      val rank = i32()
      if rank < 1 || rank > MaxRank then
        throw GgufError(s"tensor '$name': a rank of $rank is not one to $MaxRank: the file is damaged")
      if rank.toLong * 8 > remaining then throw GgufError(s"tensor '$name': a rank of $rank is beyond the file: the file is damaged")
      rank

    private def count(minWidth: Int): Long =
      val n = i64()
      if n < 0 || n > remaining / minWidth then throw GgufError(s"a count of $n at byte $position is beyond the file: the file is damaged")
      n

    private def arrayLength(minWidth: Int): Int = MetaReader.checkedInt(count(minWidth))

    /** Passes over a list of values without reading them and returns how many values there are. */
    def skipList(): Long =
      val elemType = MetaType.element(i32())
      val width    = elemType.minWidth
      val elements = count(width)
      if elemType == MetaType.Text then (0L until elements).foreach(_ => skip(count(1)))
      else skip(elements * width)
      elements

    def string(): String =
      val len   = arrayLength(1)
      val bytes = new Array[Byte](len)
      MemorySegment.copy(seg, I8, position, bytes, 0, len)
      at += len
      new String(bytes, StandardCharsets.UTF_8)

    private def integer(tpe: MetaType): Long = tpe match
      case MetaType.UInt8   => i8() & 0xffL
      case MetaType.Int8    => i8().toLong
      case MetaType.UInt16  => i16() & 0xffffL
      case MetaType.Int16   => i16().toLong
      case MetaType.UInt32  => i32() & 0xffffffffL
      case MetaType.Int32   => i32().toLong
      case MetaType.Int64   => i64()
      case _                => throw GgufError(s"metadata type ${tpe.code} is not an integer")

    // An iterator, so that each value is read right after its key and before the next key.
    inline def entries[A](number: Int)(inline read: MetaType => A): Iterator[(String, A)] =
      Iterator.fill(number) {
        val key = string()
        key -> read(MetaType.fromCode(i32()))
      }

    def value(tpe: MetaType): MetaValue = tpe match
      case MetaType.UInt64  =>
        val bits = i64()
        if bits < 0 then MetaValue.WideUnsigned(bits) else MetaValue.Num(bits)
      case MetaType.Float32 => MetaValue.Real(f32().toDouble)
      case MetaType.Float64 => MetaValue.Real(f64())
      case MetaType.Bool    => MetaValue.Bool(i8() != 0)
      case MetaType.Text    => MetaValue.Str(string())
      case MetaType.Array   => list()
      case _                => MetaValue.Num(integer(tpe))

    private def list(): MetaValue =
      val elemType = MetaType.element(i32())
      val elements = arrayLength(elemType.minWidth)
      elemType match
        case MetaType.Text    => MetaValue.Strs(IArray.fill(elements)(string()))
        case MetaType.Float32 => MetaValue.Reals(IArray.fill(elements)(f32()))
        case MetaType.Float64 => MetaValue.Reals(IArray.fill(elements)(f64().toFloat))
        case MetaType.Bool    => MetaValue.Nums(IArray.fill(elements)(i8().toInt))
        // A list of 64-bit numbers stays wide when one of them needs it. Every other list
        // holds counts and sizes, which are read as `Int`.
        case t @ (MetaType.UInt64 | MetaType.Int64) =>
          val wide = IArray.fill(elements)(i64())
          if wide.forall(v => v.isValidInt && (t == MetaType.Int64 || v >= 0)) then MetaValue.Nums(wide.map(_.toInt))
          else MetaValue.Wides(wide)
        case t => MetaValue.Nums(IArray.fill(elements)(MetaReader.checkedInt(integer(t))))
