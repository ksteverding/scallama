package scallama.cuda

import java.lang.foreign.{Arena, ValueLayout}
import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.ExpertFixture
import scallama.gguf.{Dequant, GgmlType}

class PairDecoderSuite extends munit.FunSuite:
  for format <- Seq(GgmlType.Q2_K, GgmlType.Q3_K) do
    test(s"the $format expert product on the host reads every weight as the processor does for one and two inputs") {
      // Three blocks make lanes cross a block boundary and alternate Q3_K alignment.
      // Five outputs leave one row in the last tile of four.
      val rows = 5
      val cols = 3 * format.blockElems
      Using.resource(Arena.ofConfined()) { arena =>
        val tensor = ExpertFixture.quantized("up", IArray(rows, cols), format, 107, arena)
        val expected = Dequant.all(tensor)
        val root = Files.createTempDirectory(Path.of("target"), "pair-decoder")
        val program = root.resolve("decode")
        try
          val id = KernelRows.PairFormats(format)("FORMAT")
          val build = ProcessBuilder("c++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-Isrc/main/resources/kernels",
            s"-DFORMAT=$id", s"-DWARP=${Kernels.Warp}", s"-DPAIR_WARPS=${Kernels.PairWarps}",
            s"-DPAIR_ROWS=$rows", s"-DPAIR_COLS=$cols", s"-DPAIR_BYTES=${tensor.data.byteSize()}",
            "src/test/resources/pair_decoder.cpp", "-o", program.toString).inheritIO().start()
          assertEquals(build.waitFor(), 0)
          val decoder = ProcessBuilder(program.toString).redirectError(ProcessBuilder.Redirect.INHERIT).start()
          Using.resource(decoder.getOutputStream)(_.write(tensor.data.toArray(ValueLayout.JAVA_BYTE)))
          val bytes = Using.resource(decoder.getInputStream)(_.readAllBytes())
          assertEquals(decoder.waitFor(), 0)
          assertEquals(bytes.length, 3 * expected.length * 4)
          val output = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer()
          for count <- 1 to 2; col <- 0 until cols; input <- 0 until count; row <- 0 until rows do
            val actual = output.get()
            val want = expected(row * cols + (col + input) % cols)
            assert(actual == want, clues(count, col, input, row, actual, want))
        finally
          Files.deleteIfExists(program): Unit
          Files.delete(root)
      }
    }
