package scallama.cpu

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, SymbolLookup}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_BYTE, JAVA_FLOAT, JAVA_INT, JAVA_LONG, JAVA_SHORT}
import java.nio.file.Path
import scala.collection.mutable
import scallama.gguf.{GgmlType, TensorInfo}

/** FFM binding for the single-row x86 ggml CPU ABI. ggml installs a process-wide
  * terminate handler on load, so unloading and reopening its DSO is unsafe.
  */
private[cpu] final class GgmlExpertRows private(path: Path):
  require(sys.props("os.arch") == "amd64" && ADDRESS.byteSize() == 8, "ggml expert rows require x86-64")
  private val linker = Linker.nativeLinker()
  private val library = SymbolLookup.libraryLookup(path, Arena.global())
  private def bind(name: String, layout: FunctionDescriptor) =
    linker.downcallHandle(library.find(name).orElseThrow(() => UnsatisfiedLinkError(name)), layout)

  // ggml's plugin score is compiled for baseline x86 and checks the CPU before any
  // instruction from the specialized translation units is executed.
  private val score = bind("ggml_backend_score", FunctionDescriptor.of(JAVA_INT)).invokeExact(): Int
  require(score > 0, s"the CPU does not support $path")
  private val version = bind("ggml_version", FunctionDescriptor.of(ADDRESS)).invokeExact(): MemorySegment
  private val abi = version.reinterpret(32).getString(0)
  require(Set("0.29.0", "1.0.0", "1.2.0")(abi), s"unsupported ggml row ABI $abi")
  private val typeSize = bind("ggml_type_size", FunctionDescriptor.of(JAVA_LONG, JAVA_INT))
  private val blockSize = bind("ggml_blck_size", FunctionDescriptor.of(JAVA_LONG, JAVA_INT))
  for (id, bytes) <- Seq(GgmlType.Q4_K.id -> 144L, GgmlType.Q6_K.id -> 210L, 15 -> 292L) do
    val size = typeSize.invokeExact(id): Long
    val elements = blockSize.invokeExact(id): Long
    require(size == bytes && elements == 256, s"unsupported ggml block layout for type $id")
  bind("ggml_cpu_init", FunctionDescriptor.ofVoid()).invokeExact(): Unit
  private val signature = FunctionDescriptor.ofVoid(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG, JAVA_INT)
  private lazy val fp16 = bind("ggml_vec_dot_f16", signature)
  private lazy val mxDot =
    for t <- Seq(GgmlType.MXFP4, GgmlType.Q8_0) do
      val size = typeSize.invokeExact(t.id): Long
      val elems = blockSize.invokeExact(t.id): Long
      require(size == t.blockBytes && elems == t.blockElems, s"unsupported ggml block layout for $t")
    bind("ggml_vec_dot_mxfp4_q8_0", signature)
  private lazy val mxQuant = bind("quantize_row_q8_0", FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_LONG))
  private val q4 = bind("ggml_vec_dot_q4_K_q8_K", signature)
  private val q6 = bind("ggml_vec_dot_q6_K_q8_K", signature)
  def inputs(width: Int, threads: Int, mapped: Boolean, half: Boolean, mx: Boolean): Int => QuantizedInput =
    // A downcall acquires each closeable shared scope. Eight workers acquiring the
    // mapping on every row contend on the same counter. Copy one packed row into
    // each worker's hot buffer. Automatic scopes stay live across the entire call.
    val arena = Arena.ofAuto()
    val staging = Option.unless(mapped)(Array.fill(threads)(arena.allocate(if half then 2L * width else if mx then GgmlType.MXFP4.byteSize(width) else GgmlType.Q6_K.byteSize(width), 64)))
    val results = Array.fill(threads)(arena.allocate(JAVA_FLOAT.byteSize(), 64))
    val group = if half then 1 else if mx then GgmlType.Q8_0.blockElems else GgmlType.Q4_K.blockElems
    cols => new QuantizedInput:
      require(cols > 0 && cols <= width && cols % group == 0, s"ggml needs whole groups of $group columns within $width, got $cols")
      private val data = arena.allocate(if half then 2L * cols else if mx then GgmlType.Q8_0.byteSize(cols) else cols / 256 * 292L, 64)

      private val floatInput = Option.when(mx)(arena.allocate(4L * cols, 64))
      def pack(x: Array[Float], at: Int): Unit =
        if half then scallama.loop(cols)(i => data.setAtIndex(JAVA_SHORT, i, java.lang.Float.floatToFloat16(x(at + i))))
        else if mx then
          val src = floatInput.get
          MemorySegment.copy(x, at, src, JAVA_FLOAT, 0, cols)
          mxQuant.invokeExact(src, data, cols.toLong): Unit
        else GgmlExpertRows.pack(data, x, at, cols)

      def dot(tensor: TensorInfo, row: Long, worker: Int): Float =
        val stride = tensor.tpe.byteSize(cols)
        // The dense bench joins the team before closing the GGUF. The raw address
        // lets ggml read the mapped row directly without acquiring its arena per dot.
        val weights = staging.fold(MemorySegment.ofAddress(tensor.data.address() + row * stride)) { pages =>
          MemorySegment.copy(tensor.data, row * stride, pages(worker), 0, stride)
          pages(worker)
        }
        val dst = results(worker)
        val handle = if half then fp16 else if mx then mxDot else if tensor.tpe == GgmlType.Q4_K then q4 else q6
        handle.invokeExact(cols, dst, 0L, weights, 0L, data, 0L, 1): Unit
        dst.get(JAVA_FLOAT, 0)

private[cpu] object GgmlExpertRows:
  private val loaded = mutable.Map.empty[Path, GgmlExpertRows]

  def pack(data: MemorySegment, x: Array[Float], at: Int, cols: Int): Unit =
    QuantizedInput.pack(x, at, cols, 256)(
      (b, d) => data.set(JAVA_FLOAT, b * 292L, d),
      (i, q) => data.set(JAVA_BYTE, i / 256 * 292L + 4 + i % 256, q.toByte),
      (g, total) => data.set(JAVA_SHORT, g / 16 * 292L + 260 + 2 * (g % 16), total.toShort))

  def inputs(path: Path, width: Int, threads: Int, mapped: Boolean = false, half: Boolean = false, mx: Boolean = false): Int => QuantizedInput = synchronized {
    val file = path.toRealPath()
    loaded.getOrElseUpdate(file, new GgmlExpertRows(file)).inputs(width, threads, mapped, half, mx)
  }
