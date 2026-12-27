package scallama.cuda

import scallama.Fixtures
import scallama.backend.{AttentionTemperature, CpuBackend, KvCacheType, KvLayout, RopePairing, Span}
import scallama.model.{Mistral3Fixture, Transformer}
import scala.util.Using

/** Mistral 3 on a card: the query scale by position and the made-up model against the processor. */
class Mistral3CudaSuite extends munit.FunSuite:
  // The first test compiles the kernels.
  override val munitTimeout = scala.concurrent.duration.Duration(180, "s")

  test("the card scales queries by position and runs the made-up mistral3 model like the processor") {
    assume(Fixtures.hasCuda, "requires CUDA")
    val temperature = AttentionTemperature(0.1f, 4)
    val (n, heads, headDim) = (5, 2, 4)
    val values = Array.tabulate(n * heads * headDim)(i => (i % 17 - 8) / 8f)
    Using.resources(CpuBackend(), CudaBackend(exact = true)) { (cpu, gpu) =>
      val span = Span(0, n, 3)
      val expected = values.clone()
      cpu.scaleQueries(expected, span, heads * headDim, temperature)
      val buf = gpu.alloc(values.length)
      gpu.write(buf, values, values.length)
      gpu.scaleQueries(buf, span, heads * headDim, temperature)
      val got = new Array[Float](values.length)
      gpu.read(buf, 0, got)
      for i <- got.indices do assertEqualsDouble(got(i), expected(i), 1e-6, clues(i))
    }
    val tokens = Seq(1, 3, 0, 5, 2, 7, 4, 6, 1).toArray
    Mistral3Fixture.withModel { file =>
      Using.resources(CpuBackend(), CudaBackend(exact = true)) { (cpu, gpu) =>
        def logits(backend: scallama.backend.Backend) =
          Using.resource(Transformer(backend, file, maxBatch = 16).newSession(tokens.length + 4)) { session =>
            session.evalEach(tokens).map(_.toSeq).toSeq
          }
        val expected = logits(cpu)
        val got = logits(gpu)
        assertEquals(got.length, expected.length)
        for (row, want) <- got.zip(expected) do
          val error = Fixtures.relativeError(row.toArray, want.toArray)
          assert(error < 2e-4, f"relative error $error")
      }
    }
  }

  test("a sequence that goes on past what is held of it scales by its true positions") {
    assume(Fixtures.hasCuda, "requires CUDA")
    for exact <- Seq(true, false) do
      val error = Using.resource(CudaBackend(exact = exact))(Mistral3Fixture.goingOnError)
      assert(error < 2e-3, clues(exact, error))
  }

  // 32 heads of 128 on 8 key heads, as in Ministral 3 and Devstral Small 2. The factor on a query
  // is one on its turned components too, so attention with it is attention to scaled queries.
  for (format, exact) <- Seq((KvCacheType.Native, true), (KvCacheType.Native, false), (KvCacheType.Q8, false)); paged <- Seq(false, true) do
    test(s"$format exact=$exact paged=$paged: rows of one and of several sequences attend with the factor of their own positions") {
      assume(Fixtures.hasCuda, "requires CUDA")
      val (heads, kvHeads, dim) = (32, 8, 128)
      val (queryWidth, width)   = (heads * dim, kvHeads * dim)
      val temperature = AttentionTemperature(0.1f, 100)
      val frequencies = Array.tabulate(dim / 2)(i => math.pow(1000000.0, -2.0 * i / dim))
      // Products in float16 round a scaled query otherwise than one scaled behind its turn: up to 1e-4
      // here, where a missing factor makes 0.09 to 0.32 (RTX A4000).
      val bound = if exact then 1e-5 else 5e-4
      Using.resource(CudaBackend(exact = exact, kvCacheType = format)) { gpu =>
        def upload(values: Array[Float]): gpu.Buf =
          val buf = gpu.alloc(values.length)
          gpu.write(buf, values, values.length)
          buf
        val layout = KvLayout.dense(400, Seq(width))
        /** One pass of `runs`, one sequence each, whose history is what lies before its rows. */
        def attend(runs: Seq[Span], queries: Array[Float], factor: Option[AttentionTemperature]): Array[Float] =
          val n = queries.length / queryWidth
          val sequences = runs.zipWithIndex.map { (span, i) =>
            val cache = if paged then gpu.pagedKvCache(layout) else gpu.kvCache(layout)
            if paged then gpu.prepareKvAppend(cache, 0, span.pos0 + span.n)
            gpu.kvStore(cache, 0, Span(0, span.pos0, 0), upload(Fixtures.randomVector(span.pos0 * width, 51 + i)), upload(Fixtures.randomVector(span.pos0 * width, 81 + i)))
            gpu.Sequence(cache, span, None, factor)
          }
          val out = upload(new Array[Float](queries.length))
          gpu.attend(upload(queries), upload(Fixtures.randomVector(n * width, 29)), upload(Fixtures.randomVector(n * width, 31)), out, 0, sequences,
            heads, kvHeads, dim, frequencies, RopePairing.Adjacent, None, None, None, 1e-6f, (1.0 / math.sqrt(dim)).toFloat, Int.MaxValue)
          val result = new Array[Float](queries.length)
          gpu.read(out, 0, result)
          result
        for runs <- Seq(Seq(Span(0, 1, 230)), Seq(Span(0, 40, 80)), Seq(Span(0, 1, 60), Span(1, 1, 150), Span(2, 1, 330)), Seq(Span(0, 9, 95), Span(9, 1, 310))) do
          val queries = Fixtures.randomVector(runs.map(_.n).sum * queryWidth, 27)
          val scaled  = queries.clone()
          for span <- runs; t <- 0 until span.n; i <- 0 until queryWidth do scaled((span.row0 + t) * queryWidth + i) *= temperature.at(span.pos0 + t)
          val got = attend(runs, queries, Some(temperature))
          assert(Fixtures.relativeError(got, attend(runs, scaled, None)) < bound, clues(runs))
          assert(Fixtures.relativeError(got, attend(runs, queries, None)) > 0.05, clues(runs))
      }
    }
