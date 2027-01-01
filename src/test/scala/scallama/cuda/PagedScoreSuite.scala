package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{KvLayout, KvPages, Span}
import scala.util.Using

class PagedScoreSuite extends CardSuite:
  // A graph can start on the first upload. Even if a later stride check would
  // reject the prediction, every score it writes must already fit (memcheck).
  for exact <- Seq(true, false); pages <- Seq(1, 2) do
    test(s"predicted attention scores fit and growing gathers stay out of graphs (pages=$pages, exact=$exact)") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(CudaBackend(exact = exact, attentionBy = Some("rows"), pagedAttentionBy = Some("direct"))) { b =>
        val dim = if exact then 40 else 640 // one stripe, independent of context length
        val positions = KvPages.BlockSize * pages
        val cache = b.pagedKvCache(KvLayout.dense(positions, Seq(dim)))
        b.prepareKvAppend(cache, 0, positions)
        val keys = b.alloc(positions * dim)
        val values = b.alloc(positions * dim)
        b.write(keys, new Array[Float](positions * dim), positions * dim)
        b.write(values, Array.tabulate(positions * dim)(i => (i / dim).toFloat), positions * dim)
        b.kvStore(cache, 0, Span(0, positions, 0), keys, values)
        val q = b.alloc(dim)
        val out = b.alloc(dim)
        val result = new Array[Float](dim)
        for pos <- 4 until positions do
          val before = b.foreseenPasses.get.launched
          b.launchEarly(pages, Seq(cache -> pos), () => ()) {
            b.write(q, new Array[Float](dim), dim)
            b.attention(q, cache, 0, Span(0, 1, pos), 1, 1, dim, 1f, Int.MaxValue, out)
            b.read(out, 0, result)
          }
          if pos >= KvPages.BlockSize then assertEquals(b.foreseenPasses.get.launched, before, clues(pos))
          assert(result.forall(v => Math.abs(v - pos / 2f) < 1e-4f), clues(pos, result.head))
        val seen = b.foreseenPasses.get
        val (ahead, missed) = (seen.launched, seen.repeated)
        assume(ahead > 0, "needs CUDA graphs")
        assertEquals(missed, 0L, clues(ahead))
      }
    }
