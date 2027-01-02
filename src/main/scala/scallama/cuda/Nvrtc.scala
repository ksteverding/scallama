package scallama.cuda

import java.lang.foreign.{Arena, MemorySegment, SymbolLookup, ValueLayout}
import java.lang.foreign.ValueLayout.{ADDRESS, JAVA_INT, JAVA_LONG}
import java.lang.invoke.MethodHandle
import java.nio.file.Path
import scala.util.{Try, Using}
import java.util.concurrent.atomic.AtomicReference

/** Runtime compilation of CUDA C++ to PTX and device code. Programs are independent, so
  * several threads can each compile one at the same time ("Thread Safety" in the NVRTC
  * documentation).
  */
object Nvrtc:
  private val arena = Arena.ofAuto()

  // (The versioned names are tried too: the name without a version comes only with the development packages.)
  private val names = Seq("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2")

  /** Every NVRTC that loads and binds, as found by `Libraries.loadAll`. It is lazy, so a
    * missing library says only which library is missing instead of an
    * ExceptionInInitializerError with a stack trace.
    */
  private lazy val installed: LazyList[Api] =
    Libraries.loadAll(arena, names*).flatMap((where, lookup) => Try(Api(where, lookup)).toOption)

  /** The compiler chosen for the card and driver (`target`). Before a compiler is chosen, this
    * is the first one found.
    */
  private val chosen = AtomicReference(Option.empty[Api])

  private def api: Api =
    chosen.get.orElse(installed.headOption).getOrElse(throw CudaError(
      s"could not load any of: ${names.mkString(", ")} (NVRTC comes with the CUDA toolkit)"))

  private final class Api(val where: String, lookup: SymbolLookup) extends Bindings(lookup):
    lazy val headers: Option[Path] = Libraries.includeDir(where, version)
    val create: MethodHandle  = fn("nvrtcCreateProgram", ADDRESS, ADDRESS, ADDRESS, JAVA_INT, ADDRESS, ADDRESS)
    val compile: MethodHandle = fn("nvrtcCompileProgram", ADDRESS, JAVA_INT, ADDRESS)
    val ptxSize: MethodHandle = fn("nvrtcGetPTXSize", ADDRESS, ADDRESS)
    val ptx: MethodHandle     = fn("nvrtcGetPTX", ADDRESS, ADDRESS)
    // Device code came with CUDA 11.1; an older compiler makes PTX only.
    lazy val cubin: Option[(MethodHandle, MethodHandle)] =
      Try((fn("nvrtcGetCUBINSize", ADDRESS, ADDRESS), fn("nvrtcGetCUBIN", ADDRESS, ADDRESS))).toOption
    val logSize: MethodHandle = fn("nvrtcGetProgramLogSize", ADDRESS, ADDRESS)
    val log: MethodHandle     = fn("nvrtcGetProgramLog", ADDRESS, ADDRESS)
    val destroy: MethodHandle = fn("nvrtcDestroyProgram", ADDRESS)
    private val versionOf: MethodHandle = fn("nvrtcVersion", ADDRESS, ADDRESS)
    // The list of targets came with CUDA 11.2; an older compiler cannot say.
    private lazy val targetsOf: Option[(MethodHandle, MethodHandle)] =
      Try((fn("nvrtcGetNumSupportedArchs", ADDRESS), fn("nvrtcGetSupportedArchs", ADDRESS))).toOption

    /** The targets it has, numbered as the compiler numbers them (75 for `sm_75`), oldest
      * first; `None` where it cannot say.
      */
    lazy val supportedArchs: Option[Seq[Int]] =
      targetsOf.map { (count, list) =>
        Using.resource(Arena.ofConfined()) { scope =>
          val n       = scope.allocate(JAVA_INT)
          val counted = count.invokeExact(n): Int
          if counted != 0 then throw CudaError(s"nvrtcGetNumSupportedArchs failed with NVRTC error $counted")
          val archs  = scope.allocate(JAVA_INT, n.get(JAVA_INT, 0).toLong.max(1L))
          val listed = list.invokeExact(archs): Int
          if listed != 0 then throw CudaError(s"nvrtcGetSupportedArchs failed with NVRTC error $listed")
          Seq.tabulate(n.get(JAVA_INT, 0))(i => archs.getAtIndex(JAVA_INT, i.toLong))
        }
      }

    lazy val version: (Int, Int) =
      Using.resource(Arena.ofConfined()) { scope =>
        val (major, minor) = (scope.allocate(JAVA_INT), scope.allocate(JAVA_INT))
        val rc             = versionOf.invokeExact(major, minor): Int
        if rc != 0 then throw CudaError(s"nvrtcVersion failed with NVRTC error $rc")
        (major.get(JAVA_INT, 0), minor.get(JAVA_INT, 0))
      }

  /** The targets the compiler has, numbered as the compiler numbers them (75 for `sm_75`),
    * oldest first. It is `None` where the compiler cannot say.
    */
  def supportedArchs: Option[Seq[Int]] = api.supportedArchs

  /** What to compile for a card of compute capability `card` with a driver of CUDA version
    * `driver`, and which installed compiler to use (`CompilerChoice`). The compiler chosen for
    * the first card stays for the process, and a later card it does not fit is refused.
    */
  def target(card: CardCapability, driver: (Int, Int)): CompileTarget = synchronized {
    val candidates = chosen.get.fold(installed)(LazyList(_))
    if candidates.isEmpty then throw CudaError(s"could not load any of: ${names.mkString(", ")} (NVRTC comes with the CUDA toolkit)")
    val compilers = candidates.flatMap(a => Try(Compiler(a, CudaVersion(a.version(0), a.version(1)), a.supportedArchs)).toOption).toList
    CompilerChoice.pick(compilers.map(c => c.copy(library = c.library.where)), card, CudaVersion(driver(0), driver(1))) match
      case Left(reason) => throw CudaError(reason)
      case Right(fit) =>
        chosen.set(compilers.find(_.library.where == fit.compiler.library).map(_.library))
        fit.target
  }

  /** The compiler's version, as major.minor: what it makes of a source may change with it. */
  def version: String = s"${api.version(0)}.${api.version(1)}"

  private[cuda] def selectedMajor: Option[Int] = chosen.get.map(_.version(0))
  private[cuda] def selectedHome: Option[Path] = chosen.get.flatMap(a => Libraries.toolkit(a.where))
  private[cuda] def includeDir: Option[Path] = api.headers

  /** The options of every compilation apart from its target, include path and defines. Kept
    * binaries are found by them too. The sources hold device code only: a lambda in a kernel
    * is device code as well (tensor.cu).
    */
  val Options: Seq[String] = Seq("--std=c++17", "-default-device")

  /** Compiles `source` for `target` to PTX, and with `device` also to device code for a card of
    * the target's capability. NVRTC makes device code with the assembler that the driver would
    * otherwise run on the PTX as it loads it. That takes as long as the rest of the compiling
    * (3.6 of 7.1 s for `kernels.cu` on the A4000). Without `device`, the assembler is not run,
    * and the PTX is the same text.
    */
  def compile(source: String, name: String, target: CompileTarget, defines: Map[String, String] = Map.empty, device: Boolean = false): Compiled =
    val compiler = api
    val scope = Arena.ofConfined()
    try
      val slot = scope.allocate(ADDRESS)
      val size = scope.allocate(JAVA_LONG)
      def must(what: String, rc: Int): Unit = if rc != 0 then throw CudaError(s"$what failed with NVRTC error $rc")

      must("nvrtcCreateProgram",
        compiler.create.invokeExact(slot, scope.allocateFrom(source), scope.allocateFrom(name), 0, MemorySegment.NULL, MemorySegment.NULL): Int)
      val program = slot.get(ADDRESS, 0)
      try
        val options = Seq(s"--gpu-architecture=${if device then target.arch else target.virtualArch}") ++ Options ++
          compiler.headers.map(d => s"--include-path=$d") ++ defines.map((k, v) => s"-D$k=$v")
        val argv = scope.allocate(ADDRESS, options.length)
        options.zipWithIndex.foreach((o, i) => argv.setAtIndex(ADDRESS, i, scope.allocateFrom(o)))
        val rc = compiler.compile.invokeExact(program, options.length, argv): Int
        if rc != 0 then
          must("nvrtcGetProgramLogSize", compiler.logSize.invokeExact(program, size): Int)
          val log = scope.allocate(size.get(JAVA_LONG, 0))
          must("nvrtcGetProgramLog", compiler.log.invokeExact(program, log): Int)
          val hint = if compiler.headers.isEmpty then "\n(the CUDA toolkit's headers were not found: CUDA_HOME names its directory)" else ""
          throw CudaError(s"compiling $name failed:\n${log.getString(0)}$hint")
        must("nvrtcGetPTXSize", compiler.ptxSize.invokeExact(program, size): Int)
        val ptx = scope.allocate(size.get(JAVA_LONG, 0))
        must("nvrtcGetPTX", compiler.ptx.invokeExact(program, ptx): Int)
        val code = compiler.cubin.filter(_ => device).flatMap { (cubinSize, cubin) =>
          must("nvrtcGetCUBINSize", cubinSize.invokeExact(program, size): Int)
          Option.when(size.get(JAVA_LONG, 0) > 0) {
            val image = scope.allocate(size.get(JAVA_LONG, 0))
            must("nvrtcGetCUBIN", cubin.invokeExact(program, image): Int)
            IArray.unsafeFromArray(image.toArray(ValueLayout.JAVA_BYTE))
          }
        }
        Compiled(ptx.getString(0), code)
      finally
        val _ = compiler.destroy.invokeExact(slot): Int
    finally scope.close()
