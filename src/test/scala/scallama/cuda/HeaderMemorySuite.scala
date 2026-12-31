package scallama.cuda

import scala.util.Using
import scallama.model.{BigHeaders, Transformer}

class HeaderMemorySuite extends munit.FunSuite:
  private lazy val estimates = BigHeaders.models.map(HeaderMemory.estimate)
  private def entry(id: String) = estimates.find(_.model.id == id).get

  test("no published header in the table has a known obstacle, and Super and Ultra count both latent buffers") {
    val report = HeaderMemory.tables(estimates)
    val blocked = report.linesIterator.filter(_.startsWith("| ")).drop(2).take(estimates.size).flatMap { row =>
      val cells = row.split('|').map(_.trim)
      Option.when(cells(3).nonEmpty)(cells(1) -> cells(3))
    }.toMap
    assertEquals(blocked, Map.empty)
    // Latent Nemotron models keep two latent-width scratch buffers per batch row: 8 MiB for Super, 16 MiB for Ultra.
    assertEquals(entry("super3").scratch, entry("super35").scratch)
    assert(entry("super3").scratch > (256L << 20))
    assert(entry("ultra3").scratch > (480L << 20))
  }

  test("Flash Next counts the output mixer and F32 convolution taps in the fixed weights") {
    // Sum of the decoder matrices by shape and uploaded type. In seven files
    // the 10,240 by 4 taps grow from two bytes to four when they are loaded.
    val expected = Map("next" -> 4138611200L, "nextq4" -> 4637017600L, "nextnl" -> 4614684160L,
      "nvfp4" -> 4792614400L, "nextnv" -> 8755187200L, "ista" -> 3370083840L,
      "next2" -> 4045575680L, "nextbf" -> 8755187200L, "nextq8" -> 5431283200L)
    assertEquals(expected.keysIterator.map(id => id -> entry(id).fixed).toMap, expected)
    for id <- expected.keys do
      assertEquals(entry(id).scratch, 359157776L, id)
      assertEquals(entry(id).longerPass, 240L << 20, id)
  }

  test("Flash Next scratch includes the buffers requested by the decoder for the first pass") {
    BigHeaders.open("nextnv") { file =>
      Using.resource(new HeaderMemory.StreamCounter) { counted =>
        val decoder = Transformer(counted, file)
        assertEquals(decoder.maxPass, Transformer.DefaultBatch)
        assertEquals(decoder.longerPassBytes, 240L << 20)
        assertEquals(entry("nextnv").scratch, counted.scratch.sum())
      }
    }
  }

  test("a partially resident Flash Next lengthens the pass before staging experts") {
    val e = entry("nextq8")
    val s = e.sessions.head
    val initial = e.base(s)
    val longer = initial + (240L << 20)
    assertEquals(e.card(s, longer - 1), "–")
    assertEquals(e.card(s, longer), "C")
    assertEquals(e.card(s, longer + e.stage - 1), "C")
    assertEquals(e.card(s, longer + e.stage), "H")
    assertEquals(e.card(s, initial + e.resident), "A")
  }

  test("each directory gives two estimates and weights fit inside the original parts") {
    assertEquals(estimates.size, 33)
    assertEquals(estimates.map(_.model.id).distinct.size, estimates.size)
    for e <- estimates do
      val bytes = e.model.parts.map(p => p.size - p.header).sum
      assert(e.weights <= bytes, e.model.id)
      assertEquals(e.padded, bytes, e.model.id)
      assert(e.fixed > 0 && e.scratch > 0 && e.embedding > 0, e.model.id)
      assertEquals(e.sessions.size, 2)
      assert(e.sessions.head.withinContext && e.sessions.head.live < e.sessions.last.live, e.model.id)
      assertEquals(e.hostExperts > 0, e.stage > 0, e.model.id)
    val report = HeaderMemory.tables(estimates)
    assertEquals(report.linesIterator.count(_.startsWith("| ")), 2 * (estimates.size + 2))
  }

  test("live bytes include one recurrent state, index keys and the KV cache") {
    def live(id: String) = entry(id).sessions.map(_.live)
    assertEquals(live("flash"), Seq(669925376L, 4897783808L))
    assertEquals(live("flash434"), live("flash"))
    assertEquals(live("ista"), Seq(973694980L, 6963161092L))
    assertEquals(live("q397"), Seq(1202012160L, 8248442880L))
    assertEquals(live("super3"), Seq(441122816L, 2320171008L))
    assertEquals(live("ultra3"), Seq(815923200L, 3634495488L))
    assertEquals(live("llama405b"), HeaderMemory.contexts.map(n => 126L * 1024 * 4 * n))
    assertEquals(live("gptoss"), HeaderMemory.contexts.map(n => 18L * 512 * 4 * (n + 1151)))
  }

  test("the room for conversations is the memory the model leaves, divided by the cache of a token") {
    val q = entry("q32")
    val token = 64L * 1024 * 4
    assertEquals(q.room(1), (HeaderMemory.spark - q.shared(q.sessions.head) + q.sessions.head.live) / token)
    for e <- estimates; count <- Seq(1, 2, 4); (session, tokens) <- e.sessions.zip(HeaderMemory.contexts) do
      assertEquals(e.room(count) >= tokens, e.shared(session) <= count * HeaderMemory.spark, e.model.id)
  }

  test("the n-gram table stays on the host and the prediction layer stays out of expert slots") {
    assertEquals(entry("nextnl").table, 28800138240L)
    for id <- Seq("nextnv", "nextbf", "nextq8") do
      assertEquals(entry(id).table, 51200245764L)
      assertEquals(entry(id).resident, entry("nvfp4").resident)
      assertEquals(entry(id).hostExperts, entry("nextnv").hostExperts)
    assertEquals(entry("nextbf").fixed, entry("nextnv").fixed)
    assertEquals(entry("nvfp4").table, 54400261120L)
    // Three matrices with a factor each, and four bytes to the next boundary of 16.
    assertEquals(entry("nvfp4").resident, 48L * 512 * (3 * (640 * 2560 / 64 * 36 + 4) + 4))
    assertEquals(entry("flash").resident, 36 * 2 * 2994733056L)
    assertEquals(entry("flash434").resident, entry("flash").resident)
    assert(entry("flash434").weights > entry("flash").weights)
    // Each matrix has 2^31 elements. Count blocks of 256 for the actual format mix.
    val blocks = (1L << 31) / 256
    assertEquals(entry("q397").resident, blocks * (120 * 144 + 60 * 176))
    assertEquals(entry("ornith").resident, blocks * (151 * 144 + 29 * 210))
  }

  test("fit changes when a stage or the last slot fits and stops at the trained context") {
    for id <- Seq("ista", "mixiq") do
      val e = entry(id)
      val s = e.sessions.head
      val base = e.base(s)
      val stage = base + e.longerPass + e.stage
      assertEquals(e.card(s, base - 1), "–")
      assertEquals(e.card(s, stage - 1), "C")
      assertEquals(e.card(s, stage), "H")
      assertEquals(e.card(s, base + e.resident), "A")
      assertEquals(e.sparks(s, 1), "Y")
    val short = Set("llama70", "llama405b", "q72", "q32", "mixtral", "mixiq", "large2b", "gptoss")
    assertEquals(estimates.filterNot(_.sessions.last.withinContext).map(_.model.id).toSet, short)
    for id <- short do
      val model = entry(id)
      assertEquals(model.card(model.sessions.last, Long.MaxValue), "x")
      assertEquals(model.sparks(model.sessions.last, 4), "x")
    assertEquals(HeaderMemory.spark, 113557549056L)
    val q = entry("q397")
    assertEquals(q.sparks(q.sessions.head, 2), "–")
    assertEquals(q.sparks(q.sessions.head, 4), "Y")
  }
