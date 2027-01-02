package scallama.cuda

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** What can be seen in the text of a kernel, before any card runs it. */
class KernelTextSuite extends munit.FunSuite:
  private val kernels = Path.of("src/main/resources/kernels")

  /** The places that round a float to a half without a limit in the same expression, by file, and why each is right. */
  private val Unlimited = Map(
    "attention.cu"     -> (2, "halves() takes probabilities, which are at most one"),
    "loop_attend.cu"   -> (2, "loop_two_halves() takes probabilities, which are at most one"),
    "half_experts.cuh" -> (1, "both() takes scales of weights, and a row whose sum is not finite is computed again in float"),
    "expert_down.cu"   -> (2, "one is compared with 65504 before, and the other is asked whether it is finite after"),
    "kv_q8_pack.cuh"   -> (1, "the scale is cut to 65504 two lines before"))

  private def sources: Vector[Path] =
    assume(Files.isDirectory(kernels), "the sources are not where the tests run")
    Using.resource(Files.list(kernels))(_.iterator.asScala.toVector)

  /** The lines of a kernel source without what is said about them. */
  private def code(file: Path): Seq[String] = Files.readString(file).linesIterator.map(_.replaceFirst("//.*", "")).toSeq

  // A finite number above 65504 becomes infinite in a half, and an infinite one times zero is no number: ten repairs were of this kind.
  test("a float becomes a half through saturated(), with a limit beside it, or for a reason that is written here") {
    val narrows = """__float2half2?(_rn)?\(""".r
    val literal = """^[-\d.]+f\)""".r
    def open(line: String) = narrows.findAllMatchIn(line).map(m => line.drop(m.end)).count(rest => !rest.contains("65504") && literal.findPrefixOf(rest).isEmpty)
    val found = sources.map(file => file.getFileName.toString -> code(file).map(open).sum).filter(_(1) > 0).toMap
    assertEquals(found, Unlimited.view.mapValues(_(0)).toMap)
  }

  // It has 32 bits where the kernels are compiled on Windows, and four repairs were of indices cut off by it.
  test("no kernel counts in long, whose width depends on the system") {
    val long = """(?<!long )\blong\b(?! long)""".r
    assertEquals(for file <- sources; line <- code(file) if long.findFirstIn(line).isDefined yield s"${file.getFileName}: ${line.trim}", Vector.empty)
  }

  // Callers read shared memory after such a sum. For a block of one warp a shuffle seems to do as well, and two repairs took it out again.
  // `atomicAdd` orders no other memory. Behind it the last block may read what another wrote before the other's count is seen.
  test("the block that counts itself last reads the others' results behind an atomic that orders memory") {
    // The loop's two places have the fence before the count and read past the caches, but no order behind it: to be mended with a card to measure on.
    val relaxed = """atomicAdd\(counter\b""".r
    val found = sources.map(file => file.getFileName.toString -> code(file).count(relaxed.findFirstIn(_).isDefined)).filter(_(1) > 0).toMap
    assertEquals(found, Map("loop_attend.cu" -> 2))
  }

  // Without it the compiler may move what the threads share past the barrier.
  test("a barrier written in assembler says that memory changes there") {
    val barrier = """asm volatile\("(bar|membar|fence)\.""".r
    val found = for file <- sources; line <- code(file) if barrier.findFirstIn(line).isDefined yield (file.getFileName.toString, line.trim)
    assert(found.nonEmpty)
    assertEquals(found.filterNot(_(1).contains(""":: "memory"""")), Vector.empty)
  }

  test("a helper that is named for the block waits for it on every path") {
    val opens = """__device__ .*\b(\w*block_\w+)\(""".r
    val waits = for
      file       <- sources
      lines      = code(file)
      (line, at) <- lines.zipWithIndex
      name       <- opens.findFirstMatchIn(line).map(_.group(1))
      body       = lines.drop(at + 1).takeWhile(!_.startsWith("}"))
      before     = body.takeWhile(!_.contains("__syncthreads();")) if before.sizeCompare(body) < 0
    yield (name, before.exists(_.contains("return")))
    assert(Seq("block_sum", "block_max").forall(waits.map(_(0)).contains), waits)
    assertEquals(waits.filter(_(1)).map(_(0)), Vector.empty)
  }
