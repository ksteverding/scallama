package scallama.backend

import scala.util.{Random, Using}

/** One layer of the split Llama 70B. Both paths read the very same prepared pages. */
object HostAttentionBench:
  def main(args: Array[String]): Unit =
    require(args.forall(Set("native", "q8")), "usage: host_attention.sh [--counted] [native|q8]")
    val heads = 64
    val kvHeads = 8
    val dim = 128
    val scale = (1 / Math.sqrt(dim)).toFloat
    val positions = 3341
    val kernel = if ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent then "SIMD" else "counted"
    println(s"$kernel, ${Runtime.getRuntime.availableProcessors()} processors, ${System.getProperty("java.vm.version")}")
    for format <- Seq(KvCacheType.Native, KvCacheType.Q8) if args.isEmpty || args.contains(format.id) do Using.resource(CpuBackend(format)) { cpu =>
      val random = Random(20261202L)
      def plane(n: Int) = Array.fill(n)(2 * random.nextFloat() - 1)
      val cache = cpu.pagedKvCache(KvLayout.dense(positions, Seq(kvHeads * dim)))
      cpu.prepareKvAppend(cache, 0, positions)
      cpu.kvStore(cache, 0, Span(0, positions, 0), plane(positions * kvHeads * dim), plane(positions * kvHeads * dim))
      val q = plane(512 * heads * dim)
      val old = new Array[Float](q.length)
      val fresh = new Array[Float](q.length)
      def run(span: Span, reference: Boolean): Unit =
        if reference then ReferenceAttention(q, cache, 0, span, heads, kvHeads, dim, scale, Int.MaxValue, old, None, None)
        else cpu.attention(q, cache, 0, span, heads, kvHeads, dim, scale, Int.MaxValue, fresh)
      for _ <- 0 until 3; ref <- Seq(true, false) do run(Span(0, 32, 2560), ref)
      for span <- Seq(Span(0, 512, 2560), Span(0, 1, 3340)) do
        if span.n == 1 then
          for _ <- 0 until 24; ref <- Seq(true, false) do run(span, ref)
        val calls = if span.n == 1 then 32 else 1
        def timed(reference: Boolean): Double =
          val start = System.nanoTime()
          for _ <- 0 until calls do run(span, reference)
          (System.nanoTime() - start) * 1e-9 / calls
        val samples = for _ <- 0 until 3 yield (timed(true), timed(false))
        val before = samples.map(_._1).sorted.apply(1)
        val after = samples.map(_._2).sorted.apply(1)
        val error = (0 until span.n * heads * dim).iterator.map(i => math.abs(fresh(i) - old(i))).max
        require(error <= 2e-5f, s"${format.id} maximum absolute error was $error")
        println(f"${format.id}%6s rows=${span.n}%3d pos=${span.pos0} old=${span.n / before}%.2f new=${span.n / after}%.2f rows/s" +
          f"  ${before / after}%.2fx  old=${before * 1000}%.3f new=${after * 1000}%.3f ms  max-error=$error%.3g")
    }
