package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import java.util.concurrent.atomic.AtomicBoolean
import scallama.Fixtures
import scallama.backend.{Closing, GrownKv, KvLayout, KvLost}
import scallama.cuda.CudaBackend.DevKv
import scala.util.Using

/** A cache that waits in host memory as it is made larger gives its old memory back first:
  * another program can take that memory while the rows wait, and what it leaves decides
  * what the sequence goes on with: the old cache again, a larger one, or none at all.
  */
class GrowWhileParkedSuite extends CudaKvFixture:

  test("a cache grown through host memory goes on with what another program leaves, and is lost where nothing is") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val budget = DeviceBudget(slack = 32L << 20)
      val memory = DeviceMemory(budget.on(driver))
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val plain = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        val (old, large, rows) = (KvLayout.dense(512, Seq(1024)), KvLayout.dense(1024, Seq(1024)), 64)
        val oldBytes = plain.bytes(old)
        val plane = rows.toLong * 2L * old.layers.head.width // one plane's written rows, fp16 (exact = false)
        /** Every byte of a plane's rows telling where it lies. */
        def filled(base: Int) = Array.tabulate(plane.toInt)(at => (base + at * 31).toByte)
        val (keys, values) = (filled(11), filled(57))
        /** The rows a grown cache kept, as they are again on the device. */
        def keptRows(cache: DevKv) =
          def rowsOf(at: DevPtr) =
            Using.resource(Arena.ofConfined()) { scope =>
              val read = scope.allocate(plane, 64L)
              driver.download(at + cache.offsets.head, read)
              read.toArray(ValueLayout.JAVA_BYTE).toSeq
            }
          (rowsOf(cache.k), rowsOf(cache.v))
        /** One cache with `rows` distinctive rows, grown while another program leaves `leave`
          * bytes of the device's memory free as the rows wait in host memory. The memory each
          * phase takes is given back in its own `finally`, and the phases leave one another alone.
          */
        def grownLeaving(leave: Long): GrownKv[DevKv] =
          val initial = budget.used
          try
            val short = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false,
              whileParked = () => {
                assertEquals(budget.used, initial, "a plane survived the failed allocation or retirement")
                budget.leave(leave)
              })
            val cache = short.allocate(old)
            Using.resource(Arena.ofConfined()) { scope =>
              for (to, bytes) <- Seq(cache.k -> keys, cache.v -> values) do
                val host = scope.allocate(plane, 64L)
                host.copyFrom(MemorySegment.ofArray(bytes))
                driver.upload(to + cache.offsets.head, host)
            }
            // Beside the old cache there is no memory for a larger one: its rows wait in host
            // memory, where another program takes what it leaves of the device's memory.
            // The first larger plane fits. The second one must fail and unwind it.
            budget.leave(3 * oldBytes / 2)
            short.grow(cache, Seq(large), rows)
          finally budget.lift()

        val initial = budget.used
        val oldOnly = grownLeaving(oldBytes + oldBytes / 4)
        try
          assertEquals(oldOnly.layout, None) // nothing for more: it is as large as it was
          assertEquals(oldOnly.cache.layout.positions, old.positions)
          assertEquals(keptRows(oldOnly.cache), (keys.toSeq, values.toSeq))
        finally plain.release(oldOnly.cache)

        val lost = intercept[KvLost](grownLeaving(oldBytes / 4))
        lost.getCause match
          case error: CudaError => assert(error.outOfMemory, "the loss carries the failure of the last allocation")
          case other => fail(s"the loss carries another cause: $other")
        assertEquals(budget.used, initial, "the lost cache left outstanding allocations")
        plain.release(plain.allocate(large))

        val larger = grownLeaving(2 * oldBytes + oldBytes / 4)
        try
          assertEquals(larger.layout.map(_.positions), Some(large.positions))
          assertEquals(larger.cache.layout.positions, large.positions)
          assertEquals(keptRows(larger.cache), (keys.toSeq, values.toSeq))
        finally plain.release(larger.cache)
        assertEquals(budget.used, initial)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("a growth takes a smaller size or the way through host memory before it asks for what is given for good") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val budget = DeviceBudget()
      val memory = DeviceMemory(budget.on(driver))
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        def layout(positions: Int) = KvLayout.dense(positions, Seq(1024))
        val old = storage.bytes(layout(512))
        var layer = Option.empty[DevPtr]
        def release(): Boolean =
          val held = layer
          layer = None
          held.foreach(memory.release)
          held.nonEmpty
        memory.onShortage(() => release(), last = true)
        /** What a cache of 512 positions grows to with `room` bytes free, and whether that took what is given for good. */
        def grown(room: Long): (Option[Int], Boolean) =
          val cache = storage.allocate(layout(512))
          layer = Some(memory.alloc(old))
          budget.leave(room)
          val result = try storage.grow(cache, Seq(1024, 768, 576, 640).map(layout), 64) finally budget.lift()
          storage.release(result.cache)
          (result.layout.map(_.positions), !release())
        assertEquals(grown(room = 2 * old), (Some(1024), false))
        assertEquals(grown(room = old / 4 * 5), (Some(576), false)) // beside the old one
        assertEquals(grown(room = old / 2), (Some(768), false)) // in its place
        assertEquals(grown(room = old / 16), (Some(576), true)) // no more than is needed
        assertEquals(grown(room = old / 16 - old), (None, true))
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("the idle operands of the passes are lent to the only cache that grows, and kept from a cache that grows beside another") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        val operand = memory.scratch()
        val bytes = 8L << 20
        // More than any card has: the driver refuses it, and the arena asks what can give memory back.
        val (small, never) = (KvLayout.dense(256, Seq(1024)), KvLayout.dense(Int.MaxValue, Seq(1024)))
        /** A pass leaves its operand idle, and `cache` asks for a growth that no card has: it stays as large as it was. */
        def refusedGrowth(cache: DevKv): DevKv =
          memory.pass(operand(bytes): Unit)
          val grown = storage.grow(cache, Seq(never), 0)
          assertEquals(grown.layout, None)
          grown.cache
        val beside = storage.allocate(small)
        val first = refusedGrowth(storage.allocate(small))
        assertEquals(operand.capacity, bytes, "the growth took what the sequence beside it computes its next pass with")
        storage.release(beside)
        val alone = refusedGrowth(first)
        assertEquals(operand.capacity, 0L, "the only sequence there is was not lent its own idle operands")
        // A sequence whose state fails to build after its cache gives the cache's planes back
        // with the rest: that cache is none, and the one that is left is alone as before.
        val failure = IllegalStateException("the state behind the cache was not made")
        assertEquals(intercept[IllegalStateException](memory.allocatingState { storage.allocate(small); throw failure }), failure)
        val still = refusedGrowth(alone)
        assertEquals(operand.capacity, 0L, "a cache that was rolled back counted as a sequence beside the only one")
        // Where no sequence is left the operands are nobody's, and a new cache is lent them.
        storage.release(still)
        memory.pass(operand(bytes): Unit)
        assert(intercept[CudaError](storage.allocate(never)).outOfMemory)
        assertEquals(operand.capacity, 0L)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("a cache that was given back for its own growth is not another one that keeps the idle operands from it") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val budget = DeviceBudget()
      val memory = DeviceMemory(budget.on(driver))
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        def layout(positions: Int) = KvLayout.dense(positions, Seq(1024))
        val old = storage.bytes(layout(512))
        val cache = storage.allocate(layout(512))
        var conversation = Option(storage.allocate(layout(128)))
        memory.onShortage { () =>
          val held = conversation
          conversation = None
          held.foreach(storage.release)
          held.nonEmpty
        }
        val operand = memory.scratch()
        memory.pass(operand(old): Unit)
        // The first plane of the larger cache finds no room beside the old one, also with the conversation's memory.
        // In the old one's place the second plane needs what the operand holds, and no other cache is there by then.
        budget.leave(old / 4)
        val grown = try storage.grow(cache, Seq(layout(1024)), 64) finally budget.lift()
        assertEquals((grown.layout.map(_.positions), conversation, operand.capacity), (Some(1024), None, 0L))
        storage.release(grown.cache)
      finally
        kernels.unload()
        memory.release()
    }
  }

  /** A cache storage on the card, its arena, and one operand of the passes. */
  private def lending(body: (DeviceMemory, CacheStorage, DeviceMemory#Scratch) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try body(memory, CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false), memory.scratch())
      finally
        kernels.unload()
        memory.release()
    }

  private val (wideBytes, plainBytes) = (8L << 20, 2L << 20)
  private val slim = KvLayout.dense(256, Seq(1024))
  // One page of this is more than any card has: the driver refuses it, and the arena asks what can give memory back.
  private val beyond = KvLayout.dense(256, Seq(1 << 30))
  private val late = DeviceMemory.Late

  /** `cache` asks for its first page, which no card has; `optional`, for rows that it can do without. */
  private def refusedPage(storage: CacheStorage, cache: DevKv, optional: Boolean = false): Unit =
    assert(intercept[CudaError](storage.prepareAppend(cache, 0, 1, optional)).outOfMemory)

  test("the only paged cache is lent the idle operands of the passes for its pages") {
    lending { (memory, storage, operand) =>
      val paged = storage.paged(beyond)
      memory.pass(operand(wideBytes): Unit)
      refusedPage(storage, paged)
      assertEquals(operand.capacity, 0L, "the only sequence there is was not lent its own idle operands")
    }
  }

  test("the only paged cache is not lent the idle operands whole for rows that it can do without") {
    lending { (memory, storage, operand) =>
      val paged = storage.paged(beyond)
      memory.pass(operand(wideBytes): Unit)
      // The rows of a draft: the pass that checks them fails without the operands, and the
      // plain pass after it would have to make them again out of what the pages left.
      refusedPage(storage, paged, optional = true)
      assertEquals(operand.capacity, wideBytes, "the pages of a draft took what the plain pass computes with")
      // What the operand holds above the passes of late goes to them as to anything.
      for _ <- 0 until late do memory.pass(operand(plainBytes): Unit)
      refusedPage(storage, paged, optional = true)
      assertEquals(operand.capacity, plainBytes)
      // The rows it must write take the operands whole, as before.
      refusedPage(storage, paged)
      assertEquals(operand.capacity, 0L)
    }
  }

  test("a paged cache beside another is lent what the idle operands hold above the passes of late, and no more") {
    lending { (memory, storage, operand) =>
      val (paged, beside) = (storage.paged(beyond), storage.paged(slim))
      storage.prepareAppend(beside, 0, 1)
      memory.pass(operand(wideBytes): Unit)
      refusedPage(storage, paged)
      assertEquals(operand.capacity, wideBytes, "the pages took what the sequence beside them computed its last pass with")
      // Passes that ask less: while the wide one is among the last, a sequence may ask as much again.
      for _ <- 1 until late do memory.pass(operand(plainBytes): Unit)
      refusedPage(storage, paged)
      assertEquals(operand.capacity, wideBytes, "the pages took what a pass of late computed with")
      // Once it is none of them, what the passes of late asked stays and the rest is given back.
      memory.pass(operand(plainBytes): Unit)
      refusedPage(storage, paged)
      assertEquals(operand.capacity, plainBytes)
      memory.pass(operand(plainBytes): Unit) // the next pass of the sequence beside them
      assertEquals(operand.capacity, plainBytes)
    }
  }

  test("a paged cache whose state failed to build is no sequence beside the only one") {
    lending { (memory, storage, operand) =>
      val paged = storage.paged(beyond)
      val failure = IllegalStateException("the state behind the cache was not made")
      assertEquals(intercept[IllegalStateException](memory.allocatingState { storage.paged(slim); throw failure }), failure)
      memory.pass(operand(wideBytes): Unit)
      refusedPage(storage, paged)
      assertEquals(operand.capacity, 0L, "a cache that was rolled back counted as a sequence beside the only one")
    }
  }

  test("a growth whose retirement of the old cache fails hands over the larger cache or reports the loss") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      // The arena's next synchronize fails once: it frees the block all the same, then throws.
      val failNext = java.util.concurrent.atomic.AtomicBoolean(false)
      val blocks = new DeviceBlocks {
        def memory = driver.memory
        def alloc(bytes: Long): DevPtr = driver.alloc(bytes)
        def free(ptr: DevPtr): Unit = driver.free(ptr)
        def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)
        def synchronize(): Unit =
          driver.synchronize()
          if failNext.getAndSet(false) then throw CudaError("injected synchronize failure")
      }
      val memory = DeviceMemory(blocks)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        val cache = storage.allocate(KvLayout.dense(256, Seq(64)))
        failNext.set(true)
        scala.util.Try(storage.grow(cache, Seq(KvLayout.dense(512, Seq(64))), 64)) match
          case scala.util.Success(grown) => storage.release(grown.cache)
          case scala.util.Failure(_: KvLost) => ()
          case scala.util.Failure(other) => fail(s"the growth neither handed over a cache nor reported the loss: $other")
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("a growth whose row copy fails gives the larger cache back") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val budget = DeviceBudget()
      val memory = DeviceMemory(budget.on(driver))
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = false, q8 = false, direct = false)
        val (old, large) = (KvLayout.dense(512, Seq(1024)), KvLayout.dense(1024, Seq(1024)))
        val cache = storage.allocate(old)
        try
          // Report a copy failure while both planes are live. The larger cache must unwind.
          val before = budget.used
          failingCopy(driver, call = 1) { storage.grow(cache, Seq(large), 64): Unit }
          assertEquals(budget.used, before, "failed growth left a plane behind")
        finally storage.release(cache)
      finally
        kernels.unload()
        memory.release()
    }
  }

  test("parked growth restores the dense prefix and the wrapped ring at its new offset") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val mustPark = AtomicBoolean(false)
      val blocks = new DeviceBlocks:
        def memory = driver.memory
        def alloc(bytes: Long): DevPtr =
          if mustPark.get() then throw CudaError("no room beside the old cache", outOfMemory = true)
          driver.alloc(bytes)
        def free(ptr: DevPtr): Unit = driver.free(ptr)
        def synchronize(): Unit = driver.synchronize()
        def upload(dst: DevPtr, src: Array[Long] | Array[Int] | Array[Double]): Unit = driver.upload(dst, src)

      val memory = DeviceMemory(blocks)
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = true, q8 = false, direct = false,
          whileParked = () => mustPark.set(false))
        def layout(n: Int) = KvLayout.windowed(n, Vector(5, 3), Vector(Int.MaxValue, 7))(_ => 4)
        val (old, large, rows) = (layout(64), layout(128), 37)
        val cache = storage.allocate(old)
        val contents = for
          l <- old.layers.indices
          plane <- 0 until 2
        yield
          val layer = old.layers(l)
          val floats = Array.tabulate(rows.min(layer.capacity) * layer.width)(i => (1000 * (1 + 2 * l + plane) + i).toFloat)
          val to = if plane == 0 then cache.k else cache.v
          driver.upload(to + cache.offsets(l), floats, floats.length)
          (l, plane, floats)

        mustPark.set(true)
        val grown = storage.grow(cache, Seq(large), rows)
        try
          assert(!mustPark.get(), "the old cache was parked")
          assertEquals(grown.layout, Some(large))
          assert(grown.cache.offsets(1) > cache.offsets(1))
          for (l, plane, expected) <- contents do
            val from = if plane == 0 then grown.cache.k else grown.cache.v
            val got = new Array[Float](expected.length)
            driver.download(from + grown.cache.offsets(l), got)
            assertEquals(got.toList, expected.toList, s"layer $l plane $plane")
        finally storage.release(grown.cache)
      finally Closing.inOrder(kernels.unload, () => memory.release())
    }
  }

  test("a split can still use spare device memory when the host cannot park the old cache") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = true, q8 = false, direct = false, hostRoom = _ => false)
        val full = KvLayout.dense(1024, Seq(64))
        val warnings = scala.collection.mutable.ArrayBuffer.empty[String]
        memory.reserveExperts(256 + storage.bytes(full))
        val cache = storage.allocate(KvLayout.dense(512, Seq(64)))
        memory.ready(false, warnings += _)
        val grown = storage.grow(cache, Seq(full), 1)
        storage.release(grown.cache)
        assertEquals((grown.layout, warnings.size), (Some(full), 1))
      finally Closing.inOrder(kernels.unload, () => memory.release())
    }
  }
