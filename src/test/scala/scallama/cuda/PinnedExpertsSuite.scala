package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment}
import scala.collection.mutable
import scala.util.Using
import scallama.ExpertFixture
import scallama.backend.ExpertBias
import scallama.gguf.{GgmlType, TensorInfo}

/** A copy of the experts in host memory gives the card and the processor what the file gives them. No card. */
class PinnedExpertsSuite extends munit.FunSuite:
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
      ("gate and up in one, down written anew", true,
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

  private def threads(work: () => Unit): Unit = (0 until 3).map(_ => Thread.ofPlatform().start(() => work())).foreach(_.join())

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
        if set.rewrites then
          set.write(arena.allocate(set.writtenBytes), threads, stopped = false)
          assert(!set.rewrites && set.pieces(0).isEmpty, "gate and up are in the file yet")
          holds("written")
        val taken = mutable.ArrayBuffer.empty[Long]
        set.pin { data => taken += data.byteSize(); arena.allocate(data.byteSize()).copyFrom(data) }
        assertEquals(taken.toSeq, set.direct.map(_.data.byteSize()), kind)
        assertEquals(set.pieces(0).isDefined, direct, kind)
        holds("pinned")
        // The processor reads the same matrices, those of the down product as the file stores them.
        for (now, before) <- set.onHost.matrices.zip(host.matrices) do
          assertEquals(now.tpe, before.tpe, kind)
          assert(same(now.data, before.data), clues(kind))
        assert(set.onHost.gate.data.address() != host.gate.data.address(), "it still reads the file")
    }
  }

  test("matrices whose writing was stopped are not taken") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val (_, _, set) = kinds(2)
      val before = slot(set, 1)
      set.write(arena.allocate(set.writtenBytes), threads, stopped = true)
      assert(set.rewrites && same(slot(set, 1), before))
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

  private def wait(done: => Boolean): Unit =
    val limit = System.nanoTime() + 10_000_000_000L
    while !done && System.nanoTime() < limit do Thread.sleep(1)
    assert(done)

  /** A host with room for `room` bytes that locks pages, or that does not. */
  private class Host(arena: Arena, room: Long, locks: Boolean, refuseAfter: Int = Int.MaxValue) extends PinnedExperts.Host:
    val live   = mutable.Map.empty[Long, Long]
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
      if live.size == refuseAfter then throw CudaError("cuMemAllocHost failed", outOfMemory = true)
      val segment = arena.allocate(bytes)
      live(segment.address()) = bytes
      segment
    def release(segment: MemorySegment): Unit = assert(live.remove(segment.address()).isDefined)

  /** What is said of `layers`, once it is, and then what `holds` while they are pinned. */
  private def pinning(layers: Seq[DevExperts], host: Host)(holds: (PinnedExperts, String) => Unit): Unit =
    val said = java.util.concurrent.LinkedBlockingQueue[String]()
    Using.resource(PinnedExperts(layers, host, workers = 2, said.add(_): Unit)) { pinned =>
      holds(pinned, Option(said.poll(20, java.util.concurrent.TimeUnit.SECONDS)).getOrElse(fail("nothing was said")))
    }
    assertEquals((host.live.size, host.locked.size, host.read.get()), (0, 0, None), "not all of it was given back")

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

  test("beside passes the thread rests after each piece it pins, and without them it does not") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      def millis(passing: Boolean): Long =
        val said  = java.util.concurrent.CountDownLatch(1)
        val start = System.nanoTime()
        val slow = new Host(arena, room = Long.MaxValue, locks = false):
          override def allocate(bytes: Long): MemorySegment = { Thread.sleep(10); super.allocate(bytes) }
        Using.resource(PinnedExperts(Seq(layer(0), layer(1)), slow, workers = 1, _ => said.countDown())) { pinned =>
          while !said.await(1, java.util.concurrent.TimeUnit.MILLISECONDS) do if passing then pinned.finished(): Unit
        }
        (System.nanoTime() - start) / 1_000_000
      // Six matrices of ten milliseconds each, and four times as long a rest after all but maybe the first.
      val (beside, alone) = (millis(passing = true), millis(passing = false))
      assert(beside >= 6 * 10 + 5 * 40 && alone < beside, clues(beside, alone))
    }
  }

  test("a host that refuses to pin more leaves the other layers as they are") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = (0 until 2).map(layer)
      val before = layers.map(slot(_, 2))
      pinning(layers, Host(arena, room = Long.MaxValue, locks = false, refuseAfter = 4)) { (_, said) =>
        assert(said.contains("1 of 2 layers are gathered from the file: cuMemAllocHost failed"), said)
        assertEquals(layers.map(_.pieces(0).isDefined), Seq(true, false))
        for (set, expected) <- layers.zip(before) do
          assert(same(slot(set, 2), expected))
          assert(same(slot(set, 2), filedSlot(set, 2)))
      }
    }
  }

  // WSL2 locks little memory, and may lock none.
  test("where the driver pins nothing at all, every expert comes from the file as before, and nothing fails") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val layers = Seq(layer(0), kinds(2)(2))
      val before = layers.map(slot(_, 1))
      pinning(layers, Host(arena, room = Long.MaxValue, locks = false, refuseAfter = 0)) { (pinned, said) =>
        assert(said.contains("0.0 GB of host memory") && said.contains("2 of 2 layers are gathered from the file: cuMemAllocHost failed"), said)
        assert(!pinned.finished(), "uploads take as long as they did")
        assert(layers.forall(set => !set.isPinned && set.pieces(0).isEmpty) && layers(1).rewrites)
        for (set, expected) <- layers.zip(before) do assert(same(slot(set, 1), expected))
      }
    }
  }

  /** The matrices of layers as they lie in a file: one behind the other, out of step with its pages. */
  private def filed(n: Int)(using arena: Arena): Seq[DevExperts] =
    val made  = (0 until n).map(layer)
    val sizes = made.flatMap(_.direct).map(_.data.byteSize())
    val path  = java.nio.file.Files.createTempFile("experts", ".bin")
    try
      val data = Using.resource(java.nio.channels.FileChannel.open(path, java.nio.file.StandardOpenOption.READ, java.nio.file.StandardOpenOption.WRITE)) { channel =>
        val out = channel.map(java.nio.channels.FileChannel.MapMode.READ_WRITE, 0L, 100L + sizes.sum, arena)
        made.flatMap(_.direct).zip(sizes.scanLeft(100L)(_ + _)).foreach((t, at) => MemorySegment.copy(t.data, 0L, out, at, t.data.byteSize()))
        channel.map(java.nio.channels.FileChannel.MapMode.READ_ONLY, 0L, 100L + sizes.sum, arena)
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

  test("down matrices that are written anew come first, and all of them are given back") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val plain = layer(0)
      val (_, _, anew) = kinds(2)
      val (_, _, again) = kinds(2)
      val host = Host(arena, room = 2 * anew.writtenBytes, locks = false)
      pinning(Seq(plain, anew, again), host) { (_, _) =>
        assertEquals((plain.isPinned, anew.isPinned, anew.rewrites, again.rewrites), (false, false, false, false))
        assertEquals(host.spareCalls.take(2).toSeq,
          Seq(anew.writtenBytes -> anew.storedDownBytes, again.writtenBytes -> (anew.storedDownBytes + again.storedDownBytes)))
      }
    }
  }

  test("a writer that fails leaves the down matrices as they are in the file, and the log says why") {
    Using.resource(Arena.ofShared()) { arena =>
      given Arena = arena
      val (_, _, anew) = kinds(2)
      val before = (0 until count).map(slot(anew, _))
      // The last expert has no room: one writer ends with an exception, the others finish.
      val host = new Host(arena, room = Long.MaxValue, locks = false):
        override def allocate(bytes: Long): MemorySegment =
          val whole = super.allocate(bytes)
          if bytes == anew.writtenBytes then whole.asSlice(0L, bytes - 1) else whole
      pinning(Seq(anew), host) { (pinned, said) =>
        assert(said.contains("1 of 1 layers are gathered from the file"), said)
        assert(anew.rewrites && !pinned.finished(), "the layer counts as written")
        for e <- 0 until count do assert(same(slot(anew, e), before(e)), clues(e))
      }
      // The same where nobody hears of the exception but the thread that had it.
      anew.write(arena.allocate(anew.writtenBytes).asSlice(0L, anew.writtenBytes - 1), work => threads(() => try work() catch case _: IndexOutOfBoundsException => ()), stopped = false)
      assert(anew.rewrites)
    }
  }

  test("a host pins only what leaves room for what the model still reads from its files and an eighth of its memory") {
    val gib = 1L << 30
    // Qwen4: files of 36 GB, 20 of them experts, of which 8 are on the card.
    val read = PinnedExperts.Read(files = 36 * gib, experts = 20 * gib, onCard = 8 * gib)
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

  test("the rows of a conversation wait in host memory only where they leave the pinned model that same room") {
    val gib = 1L << 30
    val reserve = scallama.backend.HostMemory.total.get / 8
    def leaves(bytes: Long, room: Long) = PinnedExperts.leaves(bytes, Some(reserve + room))
    assert(leaves(gib, 0L), "no model has pinned anything")
    scallama.backend.HostMemory.reading(Some(16 * gib))
    try assertEquals((leaves(gib, 17 * gib), leaves(gib, 17 * gib - 1)), (true, false))
    finally scallama.backend.HostMemory.reading(None)
  }
