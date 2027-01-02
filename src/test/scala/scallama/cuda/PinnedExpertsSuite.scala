package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import java.util.concurrent.ThreadFactory
import scala.collection.mutable
import scala.util.Using
import scallama.{CardSuite, ExpertFixture}
import scallama.backend.ExpertBias
import scallama.gguf.{Dequant, GgmlType, Recode, TensorInfo}

/** A copy of the experts in host memory gives the card and the processor what the file gives them. One test asks a card's driver. */
class PinnedExpertsSuite extends CardSuite:
  // The first use of a card compiles its kernels.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val (count, dim, hidden) = (3, 512, 256)

  private def tensor(rows: Int, cols: Int, t: GgmlType, seed: Int)(using arena: Arena) =
    ExpertFixture.quantized("expert", IArray(count, rows, cols), t, seed, arena)
  private def vector(n: Int, seed: Int) = scallama.Fixtures.f32Tensor("bias", 1, n, Array.tabulate(n)(i => seed + i / 7f))

  private def layer(id: Int)(using Arena): DevExperts =
    DevExperts(id, tensor(hidden, dim, GgmlType.Q4_K, 1), tensor(hidden, dim, GgmlType.Q4_K, 2), tensor(dim, hidden, GgmlType.Q6_K, 3), 1)

  private def kinds(using Arena): Seq[(String, Boolean, DevExperts)] =
    val bias = ExpertBias(vector(count, 1), vector(count * hidden, 2), vector(count * hidden, 3), vector(count * dim, 4))
    val gateUp = tensor(2 * hidden, dim, GgmlType.Q4_K, 5)
    Seq(
      ("three matrices", true, layer(0)),
      ("biases", true, DevExperts(1, tensor(hidden, dim, GgmlType.MXFP4, 1), tensor(hidden, dim, GgmlType.MXFP4, 2), tensor(dim, hidden, GgmlType.MXFP4, 3), 1, Some(bias))),
      ("biases behind a down matrix that the card writes anew", true,
        DevExperts(4, tensor(hidden, dim, GgmlType.MXFP4, 1), tensor(hidden, dim, GgmlType.MXFP4, 2), tensor(dim, hidden, GgmlType.Q5_0, 3), 1, Some(bias))),
      ("gate and up in one, down as stored", true,
        DevExperts(2, gateUp, gateUp, tensor(dim, hidden, GgmlType.Q5_1, 6), 1, fused = true, downScale = Some(IArray(1f, 0.5f, 2f)))),
      ("a factor in front of each matrix", false,
        DevExperts(3, tensor(hidden, dim, GgmlType.NVFP4, 1), tensor(hidden, dim, GgmlType.NVFP4, 2), tensor(dim, hidden, GgmlType.NVFP4, 3), 1)),
    )

  private def slot(set: DevExperts, e: Int): MemorySegment =
    val bytes = MemorySegment.ofArray(new Array[Byte](set.slotBytes.toInt))
    set.copyTo(e, 0L, bytes)
    bytes
  /** The same slot assembled from the host tensors without `copyTo`, for layers of three plain matrices. */
  private def filedSlot(set: DevExperts, e: Int): MemorySegment =
    val out = MemorySegment.ofArray(new Array[Byte](set.slotBytes.toInt))
    val host = set.onHost
    def part(t: TensorInfo, bytes: Long, at: Long): Unit = MemorySegment.copy(t.data, e * bytes, out, at, bytes)
    part(host.gate, set.gateBytes, 0L)
    part(host.up, set.upBytes, set.upAt)
    part(host.down, set.downBytes, set.downAt)
    out
  private def same(a: MemorySegment, b: MemorySegment) = a.byteSize() == b.byteSize() && a.mismatch(b) == -1

  test("a slot is the same out of pinned memory as out of the file, assembled or in its pieces") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      for (kind, direct, set) <- kinds do
        val filed = (0 until count).map(slot(set, _))
        val host  = set.onHost
        def holds(what: String) = for e <- 0 until count do
          assert(same(slot(set, e), filed(e)), clues(kind, what, e))
          // A grant of a background copy may begin and end anywhere in a matrix.
          val part = MemorySegment.ofArray(new Array[Byte](1000))
          set.copyTo(e, set.downAt + 77, part)
          assert(same(part, filed(e).asSlice(set.downAt + 77, 1000)), clues(kind, what, e))
          for pieces <- set.pieces(e) do
            val built = MemorySegment.ofArray(new Array[Byte](set.slotBytes.toInt))
            pieces.foreach(p => MemorySegment.copy(p.data, 0L, built, p.at, p.data.byteSize()))
            assert(same(built, filed(e)), clues(kind, what, e))
        val taken = mutable.ArrayBuffer.empty[Long]
        set.pin { data => taken += data.byteSize(); arena.allocate(data.byteSize()).copyFrom(data) }
        assertEquals(taken.toSeq, set.direct.map(_.data.byteSize()), kind)
        assertEquals(set.pieces(0).isDefined, direct, kind)
        assertEquals(set.slotBytes % DevExperts.LoadBoundary, 0L, kind)
        holds("pinned")
        // The processor reads the same matrices, those of the down product as the file stores them.
        for (now, before) <- set.onHost.matrices.zip(host.matrices) do
          assertEquals(now.tpe, before.tpe, kind)
          assert(same(now.data, before.data), clues(kind))
        assert(set.onHost.gate.data.address() != host.gate.data.address(), "it still reads the file")
    }
  }

  test("a down matrix whose decoder needs codebook tables is written on the processor") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val scales = IArray(1f, -2f, 0.8f)
      val gateUp = ExpertFixture.quantized("gate_up", IArray(3, 512, 256), GgmlType.Q4_K, 7, arena)
      for tpe <- DownRewrite.Hosted do
        val stored = ExpertFixture.quantized("down", IArray(3, 256, 256), tpe, 20 + tpe.id, arena)
        val set = DevExperts(0, gateUp, gateUp, stored, 1, fused = true, downScale = Some(scales))
        for e <- Seq(0, 1, 2) do
          val values = new Array[Float](Math.toIntExact(stored.elems / stored.shape(0)))
          Dequant.range(stored, e.toLong * values.length, values.length, values, 0)
          val expected = MemorySegment.ofArray(new Array[Byte](GgmlType.Q8_0.byteSize(values.length.toLong).toInt))
          Recode.eightBit(values, scales(e), expected)
          val got = slot(set, e).asSlice(set.downAt, set.downBytes)
          assertEquals(got.mismatch(expected), -1L, clues(tpe, e))
    }
  }

  test("a rewritten down matrix's slot holds the larger of its stored and Q8_0 forms") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val gateUp = ExpertFixture.quantized("gate_up", IArray(3, 512, 256), GgmlType.Q4_K, 8, arena)
      for (tpe, larger) <- Seq(GgmlType.F16 -> true, GgmlType.Q4_K -> false, GgmlType.IQ1_M -> false, GgmlType.Q2_0 -> false) do
        val down = ExpertFixture.quantized("down", IArray(3, 256, 256), tpe, 30 + tpe.id, arena)
        val set = DevExperts(0, gateUp, gateUp, down, 1, fused = true, downScale = Some(IArray(1f, 1f, 1f)))
        val (file, q8) = (tpe.byteSize(256L * 256), GgmlType.Q8_0.byteSize(256L * 256))
        assert((file > q8) == larger, clues(tpe))
        assert(set.slotBytes >= set.downAt + file.max(q8), clues(tpe))
    }
  }

  test("an expert with a copy goes to the card straight from it, and one without through the ring") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val (copied, filed) = (layer(0), layer(1))
      val expected = slot(filed, 1)
      copied.pin(data => arena.allocate(data.byteSize()).copyFrom(data))
      val rings = mutable.ArrayBuffer.empty[Long]
      val card  = arena.allocate(2 * copied.slotBytes)
      val link  = ExpertUploads.Link.direct((to, from) => MemorySegment.copy(from, 0L, card, to.address, from.byteSize()): Unit)
      Using.resource(ExpertUploads(ExpertCache.PinnedBuffer({ bytes => rings += bytes; arena.allocate(bytes) }, _ => ()), link)) { uploads =>
        uploads.send(Seq(ExpertUploads.Item(copied, 1, DevPtr(0L))))
        assertEquals(rings.toSeq, Nil)
        uploads.send(Seq(ExpertUploads.Item(filed, 1, DevPtr(copied.slotBytes)), ExpertUploads.Item(copied, 1, DevPtr(0L))))
        assertEquals(rings.size, 1)
        for at <- Seq(0L, copied.slotBytes) do assert(same(card.asSlice(at, copied.slotBytes), expected))
      }
    }
  }

  test("an expert sent through the ring brings every byte that comes in pieces from a copy") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      for ((kind, direct, filed), (_, _, copied)) <- kinds.zip(kinds) if direct do
        copied.pin(data => arena.allocate(data.byteSize()).copyFrom(data))
        val card = arena.allocate(filed.slotBytes)
        val link = ExpertUploads.Link.direct((to, from) => MemorySegment.copy(from, 0L, card, to.address, from.byteSize()): Unit)
        Using.resource(ExpertUploads(ExpertCache.PinnedBuffer(arena.allocate(_), _ => ()), link))(_.send(Seq(ExpertUploads.Item(filed, 1, DevPtr(0L)))))
        for piece <- copied.pieces(1).get do
          assert(same(card.asSlice(piece.at, piece.data.byteSize()), piece.data), clues(kind, piece.at))
    }
  }

  private def wait(done: => Boolean): Unit =
    val limit = System.nanoTime() + 10_000_000_000L
    while !done && System.nanoTime() < limit do Thread.sleep(1)
    assert(done)

  /** A host with room for `room` bytes that locks pages, or that does not. */
  private class Host(arena: Arena, room: Long, locks: Boolean, refuseAfter: Int = Int.MaxValue) extends PinnedExperts.Host:
    val live   = mutable.Map.empty[Long, Long]
    val pinned = mutable.LinkedHashMap.empty[Long, MemorySegment]
    val locked = mutable.Set.empty[(Long, Long)]
    val spareCalls = mutable.ArrayBuffer.empty[(Long, Long)]
    def spare(bytes: Long, pinned: Long): Boolean =
      spareCalls += bytes -> pinned
      live.values.sum + bytes <= room
    val read = java.util.concurrent.atomic.AtomicReference(Option.empty[Long])
    def reading(pinned: Option[Long]): Unit = read.set(pinned)
    def lock(pages: MemorySegment): Boolean =
      if locks then locked += pages.address() -> pages.byteSize()
      locks
    def unlock(pages: MemorySegment): Unit = assert(locked.remove(pages.address() -> pages.byteSize()))
    def allocate(bytes: Long): MemorySegment =
      val segment = arena.allocate(bytes)
      live(segment.address()) = bytes
      segment
    def free(segment: MemorySegment): Unit =
      assert(!pinned.contains(segment.address()), "freed while the driver has it")
      assert(live.remove(segment.address()).isDefined)
    // What is pinned is read here, as it is at that moment.
    def pin(segment: MemorySegment): Unit =
      if pinned.size == refuseAfter then throw CudaError("cuMemHostRegister failed", outOfMemory = true)
      pinned(segment.address()) = MemorySegment.ofArray(segment.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE))
    def unpin(segment: MemorySegment): Unit = assert(pinned.remove(segment.address()).isDefined)

  /** What is said of `layers`, once it is, and then what `holds` while they are pinned by an engine that serves. */
  private def pinning(layers: Seq[DevExperts], host: Host, writer: ThreadFactory = Thread.ofPlatform().daemon().factory())(holds: (PinnedExperts, String) => Unit): Unit =
    val said = java.util.concurrent.LinkedBlockingQueue[String]()
    Using.resource(PinnedExperts(layers, host, workers = 2, said.add(_): Unit, writer)) { pinned =>
      pinned.serving()
      holds(pinned, Option(said.poll(20, java.util.concurrent.TimeUnit.SECONDS)).getOrElse(fail("nothing was said")))
    }
    assertEquals((host.live.size, host.pinned.size, host.locked.size, host.read.get()), (0, 0, 0, None), "not all of it was given back")

  test("where pages cannot be locked, layers are copied while the host has memory to spare") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = (0 until 4).map(layer)
      val host   = Host(arena, room = 2 * layers.head.storedBytes, locks = false)
      pinning(layers, host) { (pinned, said) =>
        assertEquals(layers.map(_.pieces(0).isDefined), Seq(true, true, false, false))
        assert(said.contains("2 of 4 layers are gathered from the file: the host keeps"), said)
        assertEquals((pinned.finished(), pinned.finished()), (true, false), "told once")
        assertEquals(host.read.get(), Some(2 * layers.head.storedBytes), "read from the file no more")
        val stored = layers.head.storedBytes
        assertEquals(host.spareCalls.takeRight(3).toSeq, Seq((stored, stored), (stored, 2 * stored), (stored, 3 * stored)))
      }
    }
  }

  test("memory is pinned in one piece a tensor, once all of it is filled") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      // Two and a half of the parts that the threads copy at a time.
      val large = DevExperts(0, tensor(5120, 2048, GgmlType.Q8_0, 1), tensor(5120, 2048, GgmlType.Q8_0, 2), tensor(2048, 5120, GgmlType.Q8_0, 3), 1)
      assert(large.gate.data.byteSize() > 2 * (4L << 20))
      val sources = large.direct.map(_.data)
      val host    = Host(arena, room = Long.MaxValue, locks = false)
      pinning(Seq(large), host) { (_, _) =>
        assertEquals(host.pinned.size, sources.size)
        for (at, source) <- host.pinned.values.zip(sources) do assert(same(at, source), "pinned before it was filled")
      }
    }
  }

  test("beside passes the thread rests after each piece it pins, not for the copying, and without them it does not") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      def millis(passing: Boolean): Long =
        val said  = java.util.concurrent.CountDownLatch(1)
        val start = System.nanoTime()
        val slow = new Host(arena, room = Long.MaxValue, locks = false):
          override def pin(segment: MemorySegment): Unit = { Thread.sleep(10); super.pin(segment) }
          override def allocate(bytes: Long): MemorySegment = { Thread.sleep(30); super.allocate(bytes) }
        Using.resource(PinnedExperts(Seq(layer(0), layer(1)), slow, workers = 1, _ => said.countDown())) { pinned =>
          while !said.await(1, java.util.concurrent.TimeUnit.MILLISECONDS) do if passing then pinned.finished(): Unit
        }
        (System.nanoTime() - start) / 1_000_000
      // Six matrices of 40 ms each, 10 of them pinning, and four times those as a rest after all but maybe the first.
      val (beside, alone) = (millis(passing = true), millis(passing = false))
      assert(beside >= 6 * 40 + 5 * 40 && alone < beside, clues(beside, alone))
      assert(beside < 6 * 40 + 5 * 4 * 40, clues(beside, "it rested for the copying too"))
    }
  }

  test("a host that refuses to pin more leaves the other layers as they are") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = (0 until 2).map(layer)
      val before = layers.map(slot(_, 2))
      val host = Host(arena, room = Long.MaxValue, locks = false, refuseAfter = 4)
      pinning(layers, host) { (_, said) =>
        assert(said.contains("1 of 2 layers are gathered from the file: cuMemHostRegister failed"), said)
        assertEquals((host.pinned.size, host.live.size), (4, 4), "memory that the driver refused is given back at once")
        assertEquals(layers.map(_.pieces(0).isDefined), Seq(true, false))
        for (set, expected) <- layers.zip(before) do
          assert(same(slot(set, 2), expected))
          assert(same(slot(set, 2), filedSlot(set, 2)))
      }
    }
  }

  test("a layer that cannot be read whole is not served from its copy, and the reason is said") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = filed(2, cut = true)
      val host   = Host(arena, room = Long.MaxValue, locks = false)
      pinning(layers, host) { (_, said) =>
        assertEquals(layers.map(_.isPinned), Seq(true, false))
        assert(said.contains("1 of 2 layers are gathered from the file: a fault occurred"), said)
      }
    }
  }

  test("where the system starts no more threads, those that write have ended before their memory is given back") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val writing = java.util.concurrent.atomic.AtomicInteger()
      val made    = java.util.concurrent.atomic.AtomicInteger()
      val writer: ThreadFactory = work =>
        if made.incrementAndGet() == 1 then Thread(() => { Thread.sleep(50); work.run(); writing.decrementAndGet(): Unit })
        else new Thread(work):
          override def start(): Unit = throw OutOfMemoryError("no more threads")
      var freed = Seq.empty[Int]
      val host = new Host(arena, room = Long.MaxValue, locks = false):
        override def allocate(bytes: Long): MemorySegment = { writing.set(1); super.allocate(bytes) }
        override def free(segment: MemorySegment): Unit = { freed :+= writing.get(); super.free(segment) }
      val layers = Seq(layer(0))
      pinning(layers, host, writer) { (_, said) =>
        assertEquals((freed, layers.head.isPinned), (Seq(0), false))
        assert(said.contains("1 of 1 layers are gathered from the file: no more threads"), said)
      }
    }
  }

  // WSL2 locks little memory, and may lock none.
  test("where the driver pins nothing at all, every expert comes from the file as before, and nothing fails") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = Seq(layer(0), kinds(2)(2))
      val before = layers.map(slot(_, 1))
      val host = Host(arena, room = Long.MaxValue, locks = false, refuseAfter = 0)
      pinning(layers, host) { (pinned, said) =>
        assert(said.contains("0.0 GB of host memory") && said.contains("2 of 2 layers are gathered from the file: cuMemHostRegister failed"), said)
        assertEquals(host.live.size, 0)
        assert(!pinned.finished(), "uploads take as long as they did")
        assert(layers.forall(set => !set.isPinned && set.pieces(0).isEmpty))
        for (set, expected) <- layers.zip(before) do assert(same(slot(set, 1), expected))
      }
    }
  }

  test("the driver pins the memory of the engine's host, copies whole tensors out of it to the card, and gives it back") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resources(Arena.ofShared(), Driver()) { (arena, driver) =>
      given Arena = arena
      val source = tensor(1024, 2048, GgmlType.Q8_0, 7).data
      val host   = PinnedExperts.Host(driver, PinnedExperts.Read(FileBytes(0L), FileBytes(1L), FileBytes(0L)))
      val memory = host.allocate(source.byteSize())
      assertEquals(memory.address() % 4096, 0L)
      memory.copyFrom(source)
      host.pin(memory)
      try
        val card = driver.alloc(source.byteSize())
        val back = arena.allocate(source.byteSize())
        Using.resource(driver.copyStream(0)) { stream =>
          stream.upload(card, memory)
          stream.finish()
        }
        driver.download(card, back)
        driver.free(card)
        assert(same(back, source))
      finally
        host.unpin(memory)
        host.free(memory)
      intercept[CudaError](host.unpin(memory))
    }
  }

  /** The matrices of layers as they lie in a file: one behind the other, out of step with its pages.
    * With `cut` the file ends within the last matrix by the time they are read.
    */
  private def filed(n: Int, cut: Boolean = false)(using arena: Arena): Seq[DevExperts] =
    val made  = (0 until n).map(layer)
    val sizes = made.flatMap(_.direct).map(_.data.byteSize())
    val path  = java.nio.file.Files.createTempFile("experts", ".bin")
    try
      val data = Using.resource(java.nio.channels.FileChannel.open(path, java.nio.file.StandardOpenOption.READ, java.nio.file.StandardOpenOption.WRITE)) { channel =>
        val out = channel.map(java.nio.channels.FileChannel.MapMode.READ_WRITE, 0L, 100L + sizes.sum, arena)
        made.flatMap(_.direct).zip(sizes.scanLeft(100L)(_ + _)).foreach((t, at) => MemorySegment.copy(t.data, 0L, out, at, t.data.byteSize()))
        val in = channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0L, 100L + sizes.sum, arena)
        if cut then channel.truncate(100L + sizes.sum - sizes.last / 2): Unit
        in
      }
      val tensors = made.flatMap(_.direct).zip(sizes.scanLeft(100L)(_ + _)).map((t, at) => t.copy(data = data.asSlice(at, t.data.byteSize())))
      tensors.grouped(3).zipWithIndex.map((t, id) => DevExperts(id, t(0), t(1), t(2), 1)).toSeq
    finally java.nio.file.Files.delete(path)

  test("where they can be, the pages of the layers the host has room for are locked, and nothing is copied") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = filed(3)
      val before = slot(layers(1), 2)
      val host   = Host(arena, room = 2 * layers.head.storedBytes, locks = true)
      pinning(layers, host) { (_, said) =>
        assertEquals(layers.map(_.pieces(0).isDefined), Seq(true, true, false))
        assertEquals(host.live.size, 0)
        val (from, bytes) = host.locked.head
        assertEquals(host.locked.size, 1, "matrices that follow on each other are one stretch")
        assert(from % 4096 == 0 && bytes % 4096 == 0 && bytes >= 2 * layers.head.storedBytes, clues(from, bytes))
        assertEquals(layers(1).pieces(2).get.head.data.address(), layers(1).gate.data.address() + 2 * layers(1).gate.data.byteSize() / count)
        assert(same(slot(layers(1), 2), before))
        assert(said.contains("1 of 3 layers"), said)
      }
    }
  }

  test("a driver that fails at the page tried first leaves the experts to be copied, and the page is given back") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = filed(2)
      val fails  = java.util.concurrent.atomic.AtomicBoolean(true)
      val host   = new Host(arena, room = Long.MaxValue, locks = true):
        override def unlock(pages: MemorySegment): Unit =
          if fails.getAndSet(false) then throw CudaError("cuMemHostUnregister failed")
          super.unlock(pages)
      pinning(layers, host) { (_, said) =>
        assert(layers.forall(_.isPinned), said)
        assertEquals(host.live.size, 6)
      }
    }
  }

  test("a driver that is lost at the page tried first is reported, and no thread ends without a word") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = filed(2)
      val host   = new Host(arena, room = Long.MaxValue, locks = true):
        override def lock(pages: MemorySegment): Boolean = throw CudaError("cuMemHostRegister failed: the device is lost", terminal = true)
      pinning(layers, host) { (_, said) =>
        assertEquals(layers.map(_.isPinned), Seq(false, false))
        assert(said.contains("the device is lost"), said)
      }
    }
  }

  test("when giving back locked pages fails partway, close retries only the pages the driver still holds") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      // Leave a gap between layers so that the driver sees three separate stretches.
      val layers = filed(5).grouped(2).map(_.head).toSeq
      val attempts = java.util.concurrent.atomic.AtomicInteger()
      val host = new Host(arena, room = Long.MaxValue, locks = true):
        override def lock(pages: MemorySegment): Boolean = locked.size < 2 && super.lock(pages)
        override def unlock(pages: MemorySegment): Unit =
          // The probe and the first stretch go back, the second fails once.
          if attempts.incrementAndGet() == 3 then throw CudaError("cuMemHostUnregister failed")
          super.unlock(pages)
      pinning(layers, host) { (_, said) =>
        assert(said.contains("cuMemHostUnregister failed"), said)
        assertEquals(host.locked.size, 1)
      }
      assertEquals(attempts.get(), 4)
    }
  }

  test("copies begin during the load, and locking, which holds the driver, waits until the load has ended") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val said = java.util.concurrent.LinkedBlockingQueue[String]()
      def soon(millis: Long) = Option(said.poll(millis, java.util.concurrent.TimeUnit.MILLISECONDS))
      val copied = Seq(layer(0))
      Using.resource(PinnedExperts(copied, Host(arena, room = Long.MaxValue, locks = false), workers = 2, said.add(_): Unit)) { _ =>
        assert(soon(20_000).isDefined && copied.forall(_.isPinned))
      }
      val (layers, host) = (filed(2), Host(arena, room = Long.MaxValue, locks = true))
      Using.resource(PinnedExperts(layers, host, workers = 2, said.add(_): Unit)) { pinned =>
        assertEquals((soon(200), host.locked.size, layers.count(_.isPinned)), (None, 0, 0))
        pinned.serving()
        assert(soon(20_000).isDefined && host.locked.size == 1 && layers.forall(_.isPinned))
      }
      // An engine that closes before it has served.
      Using.resource(PinnedExperts(filed(1), host, workers = 2, said.add(_): Unit))(_ => ())
      assertEquals((host.locked.size, soon(0)), (0, None))
    }
  }

  test("a host pins only what leaves room for what the model still reads from its files and an eighth of its memory") {
    val gib = 1L << 30
    // Qwen4: files of 36 GB, 20 of them experts, of which 8 are on the card.
    val read = PinnedExperts.Read(files = FileBytes(36 * gib), experts = FileBytes(20 * gib), onCard = FileBytes(8 * gib))
    assertEquals((read.after(0L), read.after(20 * gib)), (28 * gib, 16 * gib))
    def all(available: Long, total: Long) = PinnedExperts.spare(20 * gib, read.after(20 * gib), Some(available * gib), Some(total * gib))
    assert(all(available = 60, total = 64) && all(available = 46, total = 50))
    assert(!all(available = 40, total = 64))
    assert(!PinnedExperts.spare(gib / 2, read.after(gib / 2), Some(28 * gib), Some(32 * gib)), "a host of 32 GB pins none of it")
    assert(!PinnedExperts.spare(1L, 0L, None, None), "a host that does not say what it has")
  }

  test("pinning takes at most half of the card's free memory for the driver's tables") {
    val mib = 1L << 20
    // Measured on an RTX 4080: 19.5 GB took 36 MiB and 16.8 GB took 28 MiB of 119 and 125 MiB.
    assertEquals(Seq(19_500_000_000L, 16_800_000_000L, 1L).map(PinnedExperts.cardBytes(_) / mib), Seq(38L, 32L, 2L))
    assert(PinnedExperts.cardSpares(19_500_000_000L, 119 * mib))
    assert(!PinnedExperts.cardSpares(65_000_000_000L, 119 * mib), "a large model's experts would take all of it")
    assert(PinnedExperts.cardSpares(8_000_000_000L, 32 * mib) && !PinnedExperts.cardSpares(9_000_000_000L, 32 * mib))
  }

  test("once the experts have their memory, no more is pinned than what the card has left allows") {
    assume(scallama.Fixtures.hasCuda, "requires CUDA")
    Using.resource(Driver()) { driver =>
      val page = 4096L
      val read = PinnedExperts.Read(files = FileBytes(page), experts = FileBytes(page), onCard = FileBytes(0L))
      /** Whether a page can be pinned before the card was planned and after, where the plan leaves `left` bytes. */
      def spares(left: Long): Seq[Boolean] =
        val host   = PinnedExperts.Host(driver, read, libraryCode = driver.memory.free - left)
        val before = host.spare(page, page)
        host.cardPlanned()
        Seq(before, host.spare(page, page))
      // The driver's tables grow by 2 MiB at a time and may take half of what is left.
      assertEquals(spares(left = 8L << 20), Seq(true, true))
      assertEquals(spares(left = 2L << 20), Seq(true, false))
    }
  }

  test("the rows of a conversation wait in host memory only where they leave the pinned model that same room") {
    val gib = 1L << 30
    val reserve = scallama.backend.HostMemory.total.get / 8
    def leaves(bytes: Long, room: Long) = PinnedExperts.leaves(bytes, Some(reserve + room))
    assert(leaves(gib, 0L), "no model has pinned anything")
    scallama.backend.HostMemory.reading(Some(16 * gib))
    try assertEquals((leaves(gib, 17 * gib), leaves(gib, 17 * gib - 1)), (true, false))
    finally scallama.backend.HostMemory.reading(None)
  }
