package scallama

import scala.util.Using
import scallama.backend.{CpuBackend, Span}
import scallama.gguf.GgufFile

class StableEmbeddingSuite extends munit.FunSuite with TinyEncoderFixture:
  test("serve --stable-batching makes the encoder named by --embedding-model embed each text alone") {
    fixture() { path =>
      def textsPerPass(flags: String*): Seq[Int] =
        val args = Args.parseFor("serve", List("--model", "decoder", "--embedding-model", path.toString, "--backend", "cpu") ++ flags)
        val options = EngineArgs.embedding(args)
        // The processor can give identical vectors even when both texts share a pass.
        val seen = scala.collection.mutable.ArrayBuffer.empty[Int]
        val backend = new CpuBackend():
          override def encoderAttention(q: Buf, k: Buf, v: Buf, spans: Seq[Span], heads: Int, headDim: Int, scale: Float, out: Buf): Unit =
            seen += spans.size
            super.encoderAttention(q, k, v, spans, heads, headDim, scale, out)
        Using.resource(new Engine(path.toString, GgufFile.open(path), _ => None, None, options, Some(() => backend))) { engine =>
          seen.clear() // Leave out warm-up.
          val results = engine.embedAll(Seq("bolt", "bolts")).fold(r => fail(r.message), identity)
          assertEquals(results.size, 2)
          seen.toList
        }

      assertEquals(textsPerPass(), Seq(2))
      assertEquals(textsPerPass("--stable-batching"), Seq(1, 1))
    }
  }
