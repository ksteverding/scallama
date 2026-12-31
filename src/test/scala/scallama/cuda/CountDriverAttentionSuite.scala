package scallama.cuda

import scallama.backend.Span
import scala.util.Using

class CountDriverAttentionSuite extends munit.FunSuite:
  test("reserving the rest of a million tokens does not split prompt attention into pairs of rows") {
    CountDriver.withDriver("count-attention", scenario = "products") { root =>
      val steps = List("early", "late", "full")
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverAttentionProbe", steps)
      for label <- steps do CountDriver.report(label, CountDriver.calls(trace, label))
      // One 2,048-row batch of one layer. At 32 heads, 256 MiB holds 2^21 scores per head.
      for (label, end, stride, chunk) <- Seq(("early", 8192, 8192, 256), ("late", 128192, 131072, 16), ("full", 1 << 20, 1 << 20, 2)) do
        val calls = CountDriver.calls(trace, label)
        val groups = 2048 / chunk
        assertEquals(calls.count(_ == "upload 1536"), groups, label)
        assertEquals(calls.count(_ == s"launch causal_softmax_f16 ${chunk}x32x1"), groups, label)
        val products = (1 to groups).flatMap { i =>
          val keys = end - 2048 + i * chunk
          Seq(s"gemm $keys $chunk 128 4096 $stride 32", s"gemm 128 $chunk $keys $stride 4096 32")
        }
        assertEquals(calls.filter(_.startsWith("gemm ")), products.toList, label)
        if label != "early" then assert(!calls.exists(_.startsWith("alloc ")), label)
    }
  }

  test("the prompt profile measures each product separately and excludes previous calls") {
    CountDriver.withDriver("count-profile", scenario = "products") { root =>
      val steps = List("first", "second")
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverAttentionProbe", steps, Seq("profile"),
        extraEnv = Map("SCALLAMA_PROFILE" -> "passes"))
      for (label, start, stride, chunk) <- Seq(("first", 6145, 8192, 256), ("second", 8192, 16384, 128)) do
        val calls = CountDriver.calls(trace, label)
        val last = chunk - 1
        val end = start + 2047
        assert(calls.contains(s"gemm $end $last 128 4096 $stride 32"))
        assert(calls.contains(s"launch causal_softmax_f16 ${last}x32x1"))
        assert(calls.contains(s"gemm 128 $last $end $stride 4096 32"))
        val header = s"Prompt profile at $start for 2047 rows in "
        val profile = calls.dropWhile(!_.startsWith(header))
        val measures = """(\d+) ns, (\d+) ns outside operations, 1048576 positions, Native KV""".r
        val times = measures.findFirstMatchIn(profile.head).get
        assert(times.group(2).toLong <= times.group(1).toLong)
        val entries = profile.tail.takeWhile(_ != "End prompt profile")
        assertEquals(profile.last, "End prompt profile")
        val counts = entries.map { line =>
          val parts = line.trim.split("\\s+")
          parts(0) -> parts(1).toInt
        }.toMap
        for name <- Seq("cublas_gemm_batched_f16_qk", "causal_softmax_f16", "cublas_gemm_batched_f16_pv") do
          assertEquals(counts(name), 2048 / chunk)
    }
  }

object CountDriverAttentionProbe:
  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    Using.resource(CudaBackend(powerThrottled = Some(false))) { gpu =>
      require(gpu.setup.blas.isDefined && gpu.setup.kernels.attendBatch.isEmpty)
      val cache = gpu.kvCache(1 << 20, Seq(256))
      val q = gpu.alloc(2048 * 4096)
      val out = gpu.alloc(2048 * 4096)
      if args.contains("profile") then
        var position = 6145
        for label <- Seq("first", "second") do
          println(label)
          gpu.profilePrompt(position, 1 << 20) {
            gpu.attention(q, cache, 0, Span(0, 2047, position), 32, 2, 128, (1 / math.sqrt(128)).toFloat, Int.MaxValue, out)
            position += 2047
          }
          println("end")
      else for (label, end) <- Seq("early" -> 8192, "late" -> 128192, "full" -> (1 << 20)) do
        println(label)
        gpu.attention(q, cache, 0, Span(0, 2048, end - 2048), 32, 2, 128, (1 / math.sqrt(128)).toFloat, Int.MaxValue, out)
        println("end")
    }
    println("finished")
