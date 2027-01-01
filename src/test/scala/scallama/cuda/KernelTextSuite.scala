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
