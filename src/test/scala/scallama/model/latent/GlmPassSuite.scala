package scallama.model.latent

import scallama.backend.KvPages
import GlmFixture.Trace
import scallama.MadeUpGguf
import scala.util.Using

class GlmPassSuite extends munit.FunSuite:
  private val prompt = Trace("prompt")
  private val other = Trace("other")
  private val donor = Trace("donor")
  private val pageBytes = KvPages.BlockSize * 3 * 9 * 4L

  private def withModel[A](run: GlmModel => A): A =
    MadeUpGguf.withFile(GlmFixture.metadata, GlmFixture.tensors)(f => Using.resource(GlmModel.load(f))(run))

  private def applyCut(trace: Trace, cache: GlmCache): Unit =
    val parameters = trace.cut
    assertEquals(cache.position, parameters.head)
    cache.cut(parameters(1), parameters(2))

  private def close(actual: Array[Float], expected: Array[Double], where: String): Unit =
    assertEquals(actual.length, expected.length, where)
    val errors = expected.indices.map(j => math.abs(expected(j) - actual(j)))
    val worst = errors.indices.maxBy(errors)
    assert(actual.forall(_.isFinite) && errors(worst) <= 5e-6,
      s"$where at $worst, got ${actual(worst)}, expected ${expected(worst)}, error ${errors(worst)}")

  /** Check all components of every new token, including its single cached row at each layer. */
  private def check(trace: Trace, cache: GlmCache, result: GlmResult, from: Int, count: Int): Unit =
    val c = cache.config
    assertEquals(cache.position, from + count)
    assertEquals(result.logits.length, count * c.vocab)
    assertEquals(result.layers.size, c.layers)
    result.layers.foreach(a => assertEquals(a.length, count * c.dim))
    for row <- 0 until count do
      val pos = from + row
      close(result.logits.slice(row * c.vocab, (row + 1) * c.vocab), trace.logits(pos), s"logits at $pos")
      for layer <- 0 until c.layers do
        close(result.layers(layer).slice(row * c.dim, (row + 1) * c.dim), trace.layer(layer, pos), s"layer $layer at $pos")
        close(cache.snapshot(layer, cache.length - count + row), trace.stored(layer, pos), s"cache $layer at $pos")

  private def run(model: GlmModel, cache: GlmCache, trace: Trace, from: Int, count: Int): Unit =
    val result = model.forward(cache, trace.tokens.slice(from, from + count))
    check(trace, cache, result, from, count)

  test("expanded float64 attention agrees at every layer for the prompt, every split and decoding one token at a time") {
    withModel { model =>
      val n = prompt.tokens.size
      val cache = model.newCache()
      assertEquals(GlmCache.bytes(Seq(cache)), 0L)
      run(model, cache, prompt, 0, n)
      assertEquals(GlmCache.bytes(Seq(cache)), pageBytes)
      for split <- 1 until n do
        cache.truncate(0)
        run(model, cache, prompt, 0, split)
        run(model, cache, prompt, split, n - split)
      cache.truncate(0)
      prompt.tokens.indices.foreach(i => run(model, cache, prompt, i, 1))
    }
  }

  test("a middle cut retains suffix states and advances the prefix rotary keys only") {
    withModel { model =>
      val cache = model.newCache()
      val cut = Trace("cut")
      run(model, cache, prompt, 0, cut.start)
      val before = Vector.tabulate(3, cache.length)((i, j) => cache.snapshot(i, j))
      applyCut(cut, cache)
      assertEquals(cache.length, 3)
      assertEquals(cache.position, 5)
      for i <- before.indices do
        val first = before(i).head
        val kept = cache.snapshot(i, 0)
        assertEquals(kept.take(5).toList, first.take(5).toList)
        for pair <- 0 until 2 do
          val j = 5 + pair * 2
          val angle = if pair == 0 then 2.0 else 0.002
          val a = first(j)
          val b = first(j + 1)
          close(kept.slice(j, j + 2), Array(a * math.cos(angle) - b * math.sin(angle),
            a * math.sin(angle) + b * math.cos(angle)), s"rotated key $i")
        for j <- 1 to 2 do assertEquals(cache.snapshot(i, j).toList, before(i)(j + 2).toList)
      run(model, cache, cut, 5, 3)
      cache.truncate(3)
      (5 until 8).foreach(i => run(model, cache, cut, i, 1))
      cache.truncate(0)
      run(model, cache, prompt, 0, prompt.tokens.size)
    }
  }

  test("sequences with different histories and chunk lengths can change order between passes") {
    withModel { model =>
      val a = model.newCache()
      val b = model.newCache()
      val c = model.newCache()
      run(model, a, prompt, 0, 3)
      run(model, b, other, 0, 1)
      val first = model.together(Vector(GlmInput(b, other.tokens.slice(1, 3)), GlmInput(c, prompt.tokens.take(1)),
        GlmInput(a, prompt.tokens.slice(3, 7))))
      check(other, b, first(0), 1, 2)
      check(prompt, c, first(1), 0, 1)
      check(prompt, a, first(2), 3, 4)
      val last = model.together(Vector(GlmInput(a, prompt.tokens.takeRight(1)), GlmInput(b, other.tokens.takeRight(1))))
      check(prompt, a, last(0), 7, 1)
      check(other, b, last(1), 3, 1)
      run(model, c, prompt, 1, 7)
    }
  }

  test("a shared prefix copies only the page rewritten on rewind or cut") {
    withModel { model =>
      val a = model.newCache()
      val b = model.newCache()
      val c = model.newCache()
      val caches = Seq(a, b, c)
      val fork = Trace("fork")
      val shifted = Trace("shifted")
      model.eval(a, donor.prefix)
      b.shareFrom(a, 128)
      c.shareFrom(a, 128)
      assertEquals(GlmCache.bytes(caches), 2 * pageBytes)
      b.truncate(fork.start)
      run(model, b, fork, fork.start, fork.suffix.size)
      assertEquals(GlmCache.bytes(caches), 3 * pageBytes)
      // Only the first page remains. Rotation and compaction must both leave the donor intact.
      applyCut(shifted, c)
      assertEquals(c.length, 62)
      assertEquals(GlmCache.bytes(caches), 4 * pageBytes)
      val result = model.together(Vector(GlmInput(c, shifted.suffix), GlmInput(a, donor.suffix)))
      check(shifted, c, result(0), shifted.start, shifted.suffix.size)
      check(donor, a, result(1), donor.start, donor.suffix.size)
      assertEquals(GlmCache.bytes(caches), 6 * pageBytes)
      close(model.eval(model.newCache(), donor.tokens), donor.logits(donor.tokens.size - 1), "last logits")
      caches.foreach(_.truncate(0))
      assertEquals(GlmCache.bytes(caches), 0L)
    }
  }

  test("a rejected batch leaves every sequence available for the next pass") {
    withModel { model =>
      val a = model.newCache()
      val b = model.newCache()
      val input = GlmInput(a, prompt.tokens)
      intercept[IllegalArgumentException](model.together(Vector(input, input)))
      intercept[IllegalArgumentException](model.together(Vector(input, GlmInput(b, Vector(13)))))
      intercept[IllegalArgumentException](model.together(Vector(input, GlmInput(b, Vector.fill(257)(1)))))
      assertEquals(GlmCache.bytes(Seq(a, b)), 0L)
      run(model, a, prompt, 0, 8)
      intercept[IllegalArgumentException](b.shareFrom(a, 8))
      intercept[IllegalArgumentException](a.cut(4, 5))
      assertEquals(a.length, 8)
      a.truncate(4)
      run(model, a, prompt, 4, 4)
    }
  }

  test("the trace limit counts rows across sequences before reserving any cache pages") {
    withModel { model =>
      val a = model.newCache()
      val b = model.newCache()
      val first = GlmInput(a, donor.tokens.take(16))
      val second = GlmInput(b, donor.tokens.take(17))
      intercept[IllegalArgumentException](model.together(Vector(first, second)))
      assertEquals(GlmCache.bytes(Seq(a, b)), 0L)
      model.together(Vector(first, second.copy(tokens = second.tokens.tail)))
      assertEquals(a.length, 16)
      assertEquals(b.length, 16)
    }
  }
