package scallama.cuda

import java.lang.foreign.{MemorySegment, ValueLayout}
import java.lang.invoke.{MethodHandle, MethodHandles, MethodType}
import java.util.function.{BooleanSupplier, IntUnaryOperator, ToIntBiFunction}
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Closing, KvLayout, KvPool}
import scala.util.Using

private[cuda] trait CudaKvFixture extends CardSuite:
  protected def withOutPages(width: Int, device: Driver => DeviceBlocks)(test: (Driver, CudaBackend.DevKv, CudaKvOut) => Unit): Unit =
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(device(driver))
      val kernels = Kernels(driver, exact = true, FileStore.byDefault, memory)
      try
        val storage = CacheStorage(driver, memory, kernels, exact = true, q8 = false, direct = false)
        val layout = KvLayout.dense(2 * KvPool.Rows, Seq(width))
        val cache = storage.allocate(layout)
        driver.zero(cache.k, cache.offsets.last)
        driver.zero(cache.v, cache.offsets.last)
        storage.pool(cache, Some(KvPool.inPlace(layout, 0, 2)))
        test(driver, cache, storage.out(layout))
      finally Closing.inOrder(kernels.unload, () => memory.release())
    }

  // Driver is final. Wrap the downcalls of this test's driver and restore the original handles.
  private def wrapDriverCall(driver: Driver, name: String)(wrap: MethodHandle => MethodHandle): AutoCloseable =
    val context = classOf[Driver].getDeclaredFields.find(_.getType == classOf[DriverContext])
      .getOrElse(fail("missing DriverContext on Driver"))
    context.setAccessible(true)
    val api = classOf[DriverContext].cast(context.get(driver)).api
    val field = api.getClass.getDeclaredField(name)
    field.setAccessible(true)
    val original = classOf[MethodHandle].cast(field.get(api))
    field.set(api, wrap(original))
    () => field.set(api, original)

  /** Reject the specified device copy before submitting it. All other transfers use the real planes. */
  protected def failingCopy(driver: Driver, call: Int)(operation: => Unit): Unit =
    val calls = new java.util.concurrent.atomic.AtomicInteger
    val reject: BooleanSupplier = () => calls.incrementAndGet() == call
    val fault = wrapDriverCall(driver, "memcpyDtoD") { original =>
      val check = MethodHandles.lookup().findVirtual(classOf[BooleanSupplier], "getAsBoolean",
        MethodType.methodType(java.lang.Boolean.TYPE)).bindTo(reject)
      val invalid = MethodHandles.constant(java.lang.Integer.TYPE, Int.box(1))
      MethodHandles.guardWithTest(check, MethodHandles.dropArguments(invalid, 0, original.`type`().parameterList()), original)
    }
    Using.resource(fault) { _ =>
      val error = intercept[CudaError](operation)
      assertEquals(error, CudaError.driver("cuMemcpyDtoD", "CUDA_ERROR_INVALID_VALUE", 1))
      assert(calls.get() >= call, "the operation reached the injected copy failure")
    }

  protected def filterDriverResult(driver: Driver, name: String)(filter: IntUnaryOperator): AutoCloseable =
    wrapDriverCall(driver, name) { original =>
      val int = java.lang.Integer.TYPE
      val handle = MethodHandles.lookup().findVirtual(classOf[IntUnaryOperator], "applyAsInt", MethodType.methodType(int, int)).bindTo(filter)
      MethodHandles.filterReturnValue(original, handle)
    }

  protected def watchPinned(driver: Driver)(allocated: MemorySegment => Unit): AutoCloseable =
    wrapDriverCall(driver, "memAllocHost") { original =>
      val watch: ToIntBiFunction[MemorySegment, java.lang.Long] = (out, bytes) =>
        val result = original.invokeExact(out, bytes.longValue()): Int
        if result == 0 then allocated(out.get(ValueLayout.ADDRESS, 0L))
        result
      val signature = MethodType.methodType(java.lang.Integer.TYPE, classOf[Object], classOf[Object])
      MethodHandles.lookup().findVirtual(classOf[ToIntBiFunction[?, ?]], "applyAsInt", signature).bindTo(watch).asType(original.`type`())
    }
