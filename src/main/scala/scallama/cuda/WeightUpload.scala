package scallama.cuda

import scallama.backend.StartProgress
import scallama.cuda.CudaBackend.DevWeight
import scallama.gguf.{GgmlType, Recode, TensorInfo}
import scallama.model.DeviceNeeds
import java.lang.foreign.{Arena, MemorySegment, ValueLayout}
import scala.util.Using

/** Uploads a weight to the device and counts its bytes as weights loaded. */
private object WeightUpload:
  /** Bytes left free after a weight's data. Kernels read unaligned blocks in aligned words, so
    * they can read up to one word past the end.
    */
  private[cuda] val Padding = 16L

  /** Bytes placed in front of a matrix's blocks on the card: the factor of an NVFP4 matrix,
    * which its kernels read there (`kernels/mxfp4.cuh`). A weight has room for them in its
    * `Padding`.
    */
  def head(tpe: GgmlType): Long = if tpe == GgmlType.NVFP4 then 4L else 0L

  /** Writes a whole weight to the card at `ptr`, as its kernels read it. */
  def write(t: TensorInfo, ptr: DevPtr, driver: Driver): Unit =
    if head(t.tpe) > 0 then driver.upload(ptr, Array(t.factor(0)), 1)
    driver.upload(ptr + head(t.tpe), t.data)

  /** Writes a whole weight into `dst` from `at` on, as `write` lays it out. */
  def copy(t: TensorInfo, dst: MemorySegment, at: Long): Unit =
    if head(t.tpe) > 0 then dst.set(ValueLayout.JAVA_FLOAT_UNALIGNED, at, t.factor(0))
    MemorySegment.copy(t.data, 0, dst, at + head(t.tpe), t.data.byteSize())

  def requireKernel(t: TensorInfo): Unit =
    require(DeviceNeeds.nativeFormats(t.tpe), s"${t.name}: no CUDA kernel for ${t.tpe}")
    require(t.cols % t.tpe.blockElems == 0, s"${t.name}: row width ${t.cols} is not a multiple of the ${t.tpe} block size")

  def checked(stored: TensorInfo, kernels: Kernels, driver: Driver, slabs: WeightSlabs, preparing: StartProgress, destination: Option[DevPtr]): DevWeight =
    Using.resource(Arena.ofConfined()) { scope =>
      val t = Recode(stored, DeviceNeeds.readable(stored, kernels.matmul.contains), scope)
      requireKernel(t)
      apply(t, driver, slabs, preparing, destination)
    }

  /** Uploads into a planned layer allocation when one is supplied. Otherwise the general
    * allocator is used: small weights share slabs and larger weights take a block of the arena.
    */
  def apply(t: TensorInfo, driver: Driver, slabs: WeightSlabs, preparing: StartProgress, destination: Option[DevPtr]): DevWeight =
    val ptr = destination.getOrElse(slabs.place(t.data.byteSize() + Padding))
    write(t, ptr, driver)
    preparing.advanced(StartProgress.Step.Weights, t.data.byteSize())
    DevWeight(ptr, t.tpe, t.rows, t.cols)

  /** The encoder consumes one product at a time, always on the default stream. BF16 is
    * converted in place, with one two-byte read and write per thread. The address is marked as
    * staged, so Products makes no plan for a fixed weight.
    */
  def imageStage(bytes: Long, kernels: Kernels, driver: Driver, slabs: WeightSlabs, temporary: Boolean): TensorInfo => DevWeight =
    val buffer = slabs.staging(bytes + Padding, temporary)
    t =>
      require(t.shape.length == 2 && (t.tpe == GgmlType.F16 || t.tpe == GgmlType.BF16), s"cannot stage ${t.name} as half precision")
      require(t.data.byteSize() == 2 * t.elems && t.data.byteSize() <= bytes, s"${t.name} does not fit the vision buffer")
      val ptr = buffer()
      driver.uploadWeight(ptr, t.data)
      if t.tpe == GgmlType.BF16 then kernels.convert(kernels.dequant(t.tpe).kernel, ptr, ptr, t.elems)
      DevWeight(ptr, GgmlType.F16, t.rows, t.cols, staged = true)
