package scallama.cpu

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.{Try, Using}

/** Linux LP64 mmap. Advice precedes first touch so faults can allocate transparent huge
  * pages. Check the actual VMAs after the copy; successful advice alone says nothing.
  */
private[cpu] object AnonymousWeights:
  def supported: Boolean = sys.props("os.name") == "Linux" && Set("amd64", "aarch64").contains(sys.props("os.arch"))

  def map(bytes: Long, arena: Arena, huge: Boolean = true): MemorySegment =
    val linker = Linker.nativeLinker()
    def bind(name: String, desc: FunctionDescriptor) = linker.downcallHandle(linker.defaultLookup().find(name).orElseThrow(), desc)
    val mmap = bind("mmap", FunctionDescriptor.of(ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT, JAVA_LONG))
    val unmap = bind("munmap", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG))
    val advise = bind("madvise", FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT))
    // PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE, anonymous fd and offset.
    val ptr = mmap.invokeExact(MemorySegment.NULL, bytes, 3, 0x4022, -1, 0L): MemorySegment
    require(ptr.address() != -1L, s"anonymous mmap failed for $bytes bytes")
    val region = ptr.reinterpret(bytes, arena, s => {
      val rc = unmap.invokeExact(s, bytes): Int
      require(rc == 0, s"munmap returned $rc")
    })
    val rc = advise.invokeExact(region, bytes, if huge then 14 else 15): Int // MADV_HUGEPAGE
    println(s"anonymous mmap bytes=$bytes huge=$huge madvise=$rc")
    region

  def backing(s: MemorySegment): String =
    val header = """([0-9a-f]+)-([0-9a-f]+) .*""".r
    val huge = """AnonHugePages:\s+(\d+) kB""".r
    Try(Using.resource(Files.lines(Path.of("/proc/self/smaps"))) { lines =>
      val (_, kib) = lines.iterator.asScala.foldLeft(false -> 0L) {
        case ((_, total), header(lo, hi)) =>
          val overlaps = java.lang.Long.parseUnsignedLong(lo, 16) < s.address() + s.byteSize() &&
            java.lang.Long.parseUnsignedLong(hi, 16) > s.address()
          overlaps -> total
        case ((true, total), huge(value)) => true -> (total + value.toLong)
        case (state, _) => state
      }
      s"AnonHugePages in overlapping VMAs=$kib KiB"
    }).getOrElse("AnonHugePages unavailable")
