package scallama.model

import java.lang.foreign.{MemorySegment, ValueLayout}
import scallama.{CardSuite, Fixtures}
import scallama.backend.{CpuBackend, KvCacheType, KvLayout, KvPages, KvParking, Span}
import scallama.cuda.CudaBackend
import scala.util.Using

/** Keys and values that went out to host memory by pages and came back into another
  * sequence's cache are the keys and values that were read: the logits behind the rest of the
  * prompt, and behind every token after it, are the same bits as those of a sequence that
  * read the whole prompt in the same passes. In float16 and in 8 bits, in a cache in one piece
  * and in shared pages, and from one of those into the other.
  */
class ParkedKvSuite extends CardSuite:
  // Three whole pages and a part of a fourth; the rest of the prompt ends in the fourth.
  private val head  = Input.tokens(Array.tabulate(3 * KvPages.BlockSize)(i => 11 + (i * 7) % 97))
  private val rest  = Input.tokens(Array.tabulate(41)(i => 30 + (i * 5) % 61))
  private val steps = 40

  private def same(got: Seq[Array[Float]], wanted: Seq[Array[Float]], clue: String): Unit =
    assertEquals(got.length, wanted.length)
    assert(wanted.forall(_.forall(_.isFinite)), clue)
    assertEquals(got.indices.find(i => !java.util.Arrays.equals(got(i), wanted(i))), None, s"the first pass whose logits differ, $clue")

  for
    (name, kv) <- Seq("float16" -> KvCacheType.Auto, "8 bits" -> KvCacheType.Q8)
    (from, to) <- Seq((false, false), (true, true), (false, true), (true, false))
  do
    def pieces(paged: Boolean) = if paged then "shared pages" else "one piece"
    test(s"a history brought back gives the logits of one that was read, bit for bit ($name, from ${pieces(from)} into ${pieces(to)})") {
      assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
      // (The card's state said, so that what the engine tries at work does not differ between two runs.)
      Using.resource(CudaBackend(powerThrottled = Some(false), kvCacheType = kv)) { gpu =>
        val model   = Transformer(gpu, Fixtures.quantized.get, maxBatch = 128)
        val rows    = ParkedRows[model.type](model)(model.backend.kvParking(model.config.kvWidths.toIndexedSeq, Some(64L << 20)).fold(fail(_), identity))
        def slot(paged: Boolean) = model.newSession(512, paged, SessionCache.First, cuts = false, pages = false)
        def likeliest(logits: Array[Float]): Int = logits.indices.maxBy(logits(_))
        /** The logits behind the rest of the prompt and behind each of `steps` tokens after it. */
        def goesOn(session: model.Session): Seq[Array[Float]] =
          Iterator.iterate(session.eval(rest).clone())(before => session.eval(Array(Input.token(likeliest(before)))).clone()).take(steps + 1).toSeq

        val read = slot(from)
        assert(rows.parks(read))
        read.eval(head): Unit
        val pages = (0 until 3).map { page =>
          val memory = rows.via.allocate().getOrElse(fail("the host has no memory for a page"))
          rows.out(read, page, memory)
          memory
        }
        val wanted = goesOn(read)

        // Read again in the same passes: what reading itself repeats.
        val again = slot(from)
        again.eval(head): Unit
        same(goesOn(again), wanted, "read again")

        val back = slot(to)
        assertEquals(rows.back(back, head ++ rest, fixed = 2 * KvPages.BlockSize)(() => pages), 3 * KvPages.BlockSize)
        assertEquals(back.position, 3 * KvPages.BlockSize)
        assertEquals(back.commonPrefix(head ++ rest), 3 * KvPages.BlockSize)
        assertEquals(back.fixedPrefix, 2 * KvPages.BlockSize)
        same(goesOn(back), wanted, "brought back")

        // A sequence that holds all three pages takes none, and one in whose cache they do
        // not fit stays as it is.
        assertEquals(back.truncate(3 * KvPages.BlockSize), 3 * KvPages.BlockSize)
        assertEquals(rows.back(back, head ++ rest, fixed = 0)(() => pages), 3 * KvPages.BlockSize)
        same(goesOn(back), wanted, "brought back, rewound and gone on again")
        val small = model.newSession(2 * KvPages.BlockSize, to, SessionCache.First, cuts = false, pages = false)
        assertEquals(rows.back(small, head ++ rest, fixed = 0)(() => pages), 0)

        // Match the partial readers' pass boundary at the end of the first page.
        val (first, tail) = head.splitAt(KvPages.BlockSize)
        assertEquals(read.truncate(0), 0)
        read.eval(first): Unit
        read.eval(tail): Unit
        pages.zipWithIndex.foreach((memory, page) => rows.out(read, page, memory))
        val splitWanted = goesOn(read)
        val partly = slot(to)
        partly.eval(first): Unit
        assertEquals(rows.back(partly, head ++ rest, fixed = 0)(() => pages), 3 * KvPages.BlockSize)
        same(goesOn(partly), splitWanted, "brought back behind a resident page")

        // Pages that are gone by the time the cache has the memory are not brought back.
        val late  = slot(to)
        val asked = new java.util.concurrent.atomic.AtomicInteger(0)
        assertEquals(rows.back(late, head ++ rest, fixed = 0)(() => if asked.getAndIncrement() == 0 then pages else pages.take(1)), KvPages.BlockSize)
        late.eval(tail): Unit
        same(goesOn(late), splitWanted, "brought back after the match shrank")
        pages.foreach(rows.via.free)
      }
    }

  test("restoring touches only reserved pages, uses their final certification and never cuts a sequence") {
    val block = KvPages.BlockSize
    SlidingWindowFixture.modelFile(42, everywhere = true, trained = 4 * block) { file =>
      val model = Transformer(CpuBackend(), file, maxBatch = 8)
      val copied = scala.collection.mutable.ArrayBuffer.empty[Int]
      val rows = ParkedRows[model.type](model)(new KvParking[model.backend.KvCache]:
        type Page = Unit
        val pageBytes = 1L
        val budget = 3L
        def allocate(): Option[Unit] = Some(())
        def free(page: Unit): Unit = ()
        def short: Long = 0L
        def out(cache: model.backend.KvCache, page: Int, to: Unit): Unit = fail("unexpected download")
        def in(cache: model.backend.KvCache, page: Int, from: Unit): Unit = copied += page: Unit
      )
      val prompt = Input.tokens(SlidingWindowFixture.tokens(3 * block, 1))
      val slot = model.newSession(4 * block, paged = true, first = block, cuts = false, pages = false)
      val page = rows.via.allocate().get
      // While reserving one page, a shortage handler could park two more with new flags.
      val matches = Iterator(IndexedSeq(page), IndexedSeq.fill(3)(page))
      def fixed = if copied.isEmpty then block else 0
      assertEquals(rows.back(slot, prompt, fixed)(() => matches.next()), block)
      assertEquals(copied.toList, List(0))
      assertEquals(slot.fixedPrefix, 0)
      assertEquals(slot.commonPrefix(prompt), block)

      val going = model.newSession(2 * block, paged = false, first = block, cuts = true, pages = false)
      assert(going.slides)
      assertEquals(going.cutAway, 0)
      assert(!rows.parks(going))
      intercept[IllegalArgumentException](rows.back(going, prompt, 0)(() => fail("looked up pages for a sequence that cuts")))
      assertEquals(going.position, 0)
    }
  }

  test("restoring into a shared mapping preserves the other cache's parked bytes") {
    assume(Fixtures.hasCuda && Fixtures.parksOnHost, "needs CUDA and host memory to park in")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val (block, width) = (KvPages.BlockSize, 32)
      val widths = Seq(width)
      val layout = KvLayout.dense(block, widths)
      val parking = gpu.kvParking(widths, Some(1L << 20)).fold(fail(_), identity)
      // CudaKvParking uses a pinned MemorySegment for each host page.
      def bytes(page: parking.Page): Array[Byte] = page match
        case segment: MemorySegment => segment.toArray(ValueLayout.JAVA_BYTE)
        case _ => fail("expected a CUDA parking page backed by a memory segment")

      val source = gpu.pagedKvCache(layout)
      val target = gpu.pagedKvCache(layout)
      val replacement = gpu.kvCache(layout)
      val buf = gpu.alloc(block * width)
      def store(cache: gpu.KvCache, value: Float): Unit =
        gpu.write(buf, Array.fill(block * width)(value), block * width)
        gpu.kvStore(cache, 0, Span(0, block, 0), buf, buf)

      gpu.prepareKvAppend(source, 0, block)
      store(source, 1f)
      store(replacement, 2f)
      gpu.shareKvPrefix(source, target, block)
      val snapshot = parking.allocate().getOrElse(fail("needs pinned host memory for the source page"))
      try
        val incoming = parking.allocate().getOrElse(fail("needs pinned host memory for the replacement page"))
        try
          def parkedBytes(cache: gpu.KvCache): Array[Byte] =
            parking.out(cache, 0, snapshot)
            bytes(snapshot)

          val before = parkedBytes(source)
          parking.out(replacement, 0, incoming)
          val restored = bytes(incoming)
          assert(!before.sameElements(restored))
          val accepted = try
            parking.in(target, 0, incoming)
            true
          catch case _: IllegalArgumentException => false
          assert(parkedBytes(source).sameElements(before), "the other cache's stored rows changed")
          assert(parkedBytes(target).sameElements(if accepted then restored else before))
        finally parking.free(incoming)
      finally parking.free(snapshot)
    }
  }

  test("a CUDA sequence that can go past its context is ineligible before and after its first cut") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda && Fixtures.parksOnHost, "needs a model, CUDA and host memory to park in")
    Using.resource(CudaBackend(powerThrottled = Some(false))) { gpu =>
      val model   = Transformer(gpu, Fixtures.quantized.get, maxBatch = 128)
      val rows    = ParkedRows[model.type](model)(model.backend.kvParking(model.config.kvWidths.toIndexedSeq, Some(64L << 20)).fold(fail(_), identity))
      val session = model.newSession(256, paged = false, SessionCache.First, cuts = true, pages = false)
      assert(session.slides && !rows.parks(session))
      session.eval(Input.tokens(Array.tabulate(200)(i => 11 + (i * 7) % 97))): Unit
      assert(!rows.parks(session))
      session.eval(Input.tokens(Array.tabulate(100)(i => 13 + (i * 5) % 89))): Unit
      assert(session.cutAway > 0)
      assert(!rows.parks(session))
    }
  }
