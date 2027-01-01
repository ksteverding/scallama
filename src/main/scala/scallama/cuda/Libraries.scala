package scallama.cuda

import java.lang.foreign.{Arena, FunctionDescriptor, Linker, MemorySegment, SymbolLookup, ValueLayout}
import java.lang.foreign.ValueLayout.JAVA_INT
import java.lang.invoke.MethodHandle
import java.nio.file.{Files, Path}
import scala.io.Source
import scala.util.{Try, Using}

/** Locates the NVIDIA shared libraries and the toolkit's headers. */
private object Libraries:
  private val cudaHomes: Seq[Path] =
    (sys.env.get("CUDA_HOME") ++ sys.env.get("CUDA_PATH") ++ Seq("/usr/local/cuda", "/opt/cuda")).map(Path.of(_)).toSeq

  /** Where a distribution's packages put the headers: the libraries are then on the loader's paths. */
  private val systemIncludes: Seq[Path] = Seq("/usr/include", "/usr/include/cuda").map(Path.of(_))

  /** An explicit library path has a toolkit root above lib or lib64. */
  def toolkit(file: String): Option[Path] =
    Option(Path.of(file).getParent).flatMap(dir => Option(dir.getParent))

  private val cudaVersion = raw"""\s*#define\s+CUDA_VERSION\s+(\d+)\s*""".r

  private def version(dir: Path): Option[Int] =
    Using(Source.fromFile(dir.resolve("cuda.h").toFile)) { source =>
      source.getLines().take(512).collectFirst { case cudaVersion(number) => number.toInt }
    }.toOption.flatten

  /** Split installations can have several sets of headers. A small runtime can ship only
    * `cuda_fp16.h` and its companion, without the driver header.
    */
  def headers(dirs: Seq[Path], compiler: (Int, Int)): Option[Path] =
    val (major, minor) = compiler
    val wanted = major * 1000 + minor * 10
    dirs.distinct.filter(p => Files.isRegularFile(p.resolve("cuda_fp16.h"))).minByOption { dir =>
      version(dir) match
        case Some(n) if n == wanted       => 0
        case Some(n) if n / 1000 == major => 1
        case None                         => 2
        case _                            => 3
    }

  def includeDir(file: String, compiler: (Int, Int)): Option[Path] =
    val own = toolkit(file).toSeq
    // For a bare soname use the loader path only as a hint for headers.
    val loader = if own.nonEmpty then Nil else
      sys.env.get("LD_LIBRARY_PATH").toSeq.flatMap(_.split(":")).filter(_.nonEmpty)
        .map(Path.of(_)).filter(dir => Files.isRegularFile(dir.resolve(file))).flatMap(dir => Option(dir.getParent))
    val homes = (own ++ loader ++ cudaHomes).flatMap { home =>
      home +: Option.when(home.endsWith("cuda_nvrtc"))(home.resolveSibling("cuda_runtime")).toSeq
    }
    headers(homes.map(_.resolve("include")) ++ systemIncludes, compiler)

  def load(arena: Arena, names: String*): SymbolLookup = loadNear(arena, None, names*)

  def loadNear(arena: Arena, home: Option[Path], names: String*): SymbolLookup =
    search(arena, home.toSeq ++ cudaHomes, names).headOption.map(_._2).getOrElse {
      val detail = s"could not load any of: ${names.mkString(", ")}"
      if names.exists(_.startsWith("libcuda.so")) then throw CudaError.NoDevice(s"$detail (the NVIDIA driver library)")
      throw CudaError(s"$detail (libcuda is the NVIDIA driver's; NVRTC and cuBLAS come with the CUDA toolkit)")
    }

  /** Every one of `names` that loads, with where it was found. The toolkit directories come
    * first, with each file once, and then the names are tried on the loader's paths. Libraries
    * load as they are asked for. A name that the loader resolves to a toolkit file already
    * listed appears again.
    */
  def loadAll(arena: Arena, names: String*): LazyList[(String, SymbolLookup)] =
    search(arena, cudaHomes, names)

  private def search(arena: Arena, homes: Seq[Path], names: Seq[String]): LazyList[(String, SymbolLookup)] =
    val files = for
      home <- homes.distinct
      dir <- Seq("lib64", "lib")
      name <- names
      path = home.resolve(dir).resolve(name)
      if Files.isRegularFile(path)
    yield path
    val distinct = files.distinctBy(f => Try(f.toRealPath()).getOrElse(f)).map(_.toString)
    LazyList.from(distinct ++ names).flatMap(c => Try(SymbolLookup.libraryLookup(c, arena)).toOption.map(c -> _))

/** Downcall-handle construction shared by the bindings. */
private trait Bindings(lookup: SymbolLookup):
  private val linker = Linker.nativeLinker()

  protected def fn(name: String, args: ValueLayout*): MethodHandle =
    linker.downcallHandle(symbol(name), FunctionDescriptor.of(JAVA_INT, args*))

  private def symbol(name: String): MemorySegment =
    lookup.find(name).orElseThrow(() => CudaError(s"symbol $name not found"))
