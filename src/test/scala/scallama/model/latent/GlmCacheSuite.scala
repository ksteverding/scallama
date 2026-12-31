package scallama.model.latent

import scallama.MadeUpGguf
import scallama.backend.KvPages

class GlmCacheSuite extends munit.FunSuite:
  private def config: GlmConfig = MadeUpGguf.withFile(GlmFixture.metadata, Nil)(GlmConfig.fromGguf)
  private val pageBytes = KvPages.BlockSize * 3 * 9 * 4L

  private def fill(cache: GlmCache, count: Int): Unit =
    cache.prepare(count)
    for
      layer <- 0 until cache.config.layers
      row <- cache.length until cache.length + count
    do
      val values = Array.tabulate(cache.config.rowWidth)(i => (10000 * layer + 10 * row + i).toFloat)
      cache.store(layer, row, values, 0)
    cache.commit(count)

  test("a rotation alone detaches the shared first page before a cut") {
    val c = config
    val a = GlmCache(c, 128)
    val b = GlmCache(c, 128)
    fill(a, 67)
    b.shareFrom(a, 64)
    fill(b, 3)
    val before = a.snapshot(2, 63).toList
    assertEquals(GlmCache.bytes(Seq(a, b)), 3 * pageBytes)
    b.cut(64, 2)
    assertEquals(GlmCache.bytes(Seq(a, b)), 4 * pageBytes)
    assertEquals(b.length, 65)
    assertEquals(b.position, 67)
    assertEquals(a.snapshot(2, 63).toList, before)
    assertEquals(b.snapshot(2, 63).take(c.rank).toList, before.take(c.rank))
    assertNotEquals(b.snapshot(2, 63).toList, before)
    assertEquals(b.snapshot(2, 64).toList, a.snapshot(2, 66).toList)
  }

  test("undoing an append after a cut restores the absolute position, even with no rows left") {
    val cache = GlmCache(config, 128)
    fill(cache, 7)
    cache.cut(0, 7)
    val undo = cache.checkpoint()
    fill(cache, 64)
    cache.prepare(1)
    undo()
    assertEquals(cache.length, 0)
    assertEquals(cache.position, 7)
    assertEquals(GlmCache.bytes(Seq(cache)), 0L)
    cache.truncate(0)
    assertEquals(cache.position, 0)
  }

  test("a rejected share keeps the target pages and the original positions") {
    val c = config
    val a = GlmCache(c, 128)
    val b = GlmCache(c, 128)
    val other = GlmCache(config, 128)
    fill(a, 65)
    fill(b, 1)
    fill(other, 64)
    a.cut(1, 1)
    intercept[IllegalArgumentException](b.shareFrom(a, 64))
    intercept[IllegalArgumentException](b.shareFrom(other, 64))
    assertEquals(b.position, 1)
    assertEquals(b.snapshot(0, 0).toList, List.tabulate(9)(_.toFloat))
  }
