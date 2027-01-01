package scallama

import scallama.backend.Backend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.ModelStore
import java.lang.foreign.Arena
import java.io.File
import java.net.URLClassLoader
import java.nio.file.Path
import scala.util.{Random, Try, Using}

/** Shared test inputs. Tests that need a model or a GPU are skipped when it is unavailable. */
object Fixtures:
  /** A small quantized model from the local Ollama store, if present. */
  lazy val quantized: Option[GgufFile] =
    ModelStore.resolve(sys.env.getOrElse("SCALLAMA_TEST_MODEL", "qwen3:0.6b")).toOption.map(GgufFile.open)

  /** The same model in half precision, if present. */
  lazy val half: Option[GgufFile] =
    ModelStore.resolve("qwen3:0.6b-fp16").toOption.map(GgufFile.open)

  /** The tag of the Qwen4 model the reference checks were recorded with. */
  val Qwen4 = "qwen4:latest"

  /** That model's file, where the model store has it. */
  lazy val qwen4Model: Option[Path] = ModelStore.resolve(Qwen4).toOption

  /** The reference tokenizer and metadata checks only need the header: `SCALLAMA_TEST_QWEN4`
    * names one, the model in the store has it, and without both a copy of the header alone
    * is looked for in the cache.
    */
  lazy val qwen4Header: Path =
    sys.env.get("SCALLAMA_TEST_QWEN4").map(Path.of(_)).orElse(qwen4Model).getOrElse {
      val cache = sys.env.get("XDG_CACHE_HOME").map(Path.of(_)).getOrElse(Path.of(sys.props("user.home"), ".cache"))
      cache.resolve("scallama/models/qwen4-35b-a3b-header.gguf")
    }

  /** Whether a CUDA device can be used. Suites that need a backend create their own and close
    * it when they are done, so that the next suite finds the device's memory free.
    *
    * Where there is a device, a backend that does not start is an error and not a reason to
    * skip: a kernel that does not compile would otherwise pass every test by running none.
    */
  lazy val hasCuda: Boolean =
    (SoftCard.present || scallama.cuda.CudaDevices.present) && { scallama.cuda.CudaBackend().close(); true }

  /** Why a test that fills the device or compares its free memory exactly skips where the
    * device shares the host's memory: there free memory moves with everything on the host.
    */
  val SharedMemoryReason = "the device shares the host's memory, whose free part moves with the host"

  /** Whether the CUDA device has memory of its own. A device that shares the host's (a GB10)
    * reports the host's memory as its own, so a test that fills the device to see the engine
    * short of memory fills the host instead, and the test process is killed for it (11 Dec).
    */
  lazy val ownDeviceMemory: Boolean = hasCuda && Try(Using.resource(scallama.cuda.Driver())(!_.integrated)).getOrElse(false)

  /** Whether the host can spare a GiB for parked pages beyond the eighth of its memory the store
    * leaves free. A host short of it is right to park nothing, so its parking cases skip: the
    * full suite on a GTX TITAN X with 16 GB of host memory had none to spare (11 Dec).
    */
  def parksOnHost: Boolean =
    scallama.backend.HostMemory.total.zip(scallama.backend.HostMemory.available)
      .exists((total, free) => free - total / 8 >= (1L << 30))

  extension [E, A](result: Either[E, A])
    /** The value of a result that a test expects to be one. */
    def ok: A = result.fold(
      {
        case rejection: Rejection => throw AssertionError(s"rejected: ${rejection.message}")
        case other                => throw AssertionError(s"failed: $other")
      },
      identity,
    )

  def randomVector(n: Int, seed: Long, scale: Float = 1f): Array[Float] =
    val rng = new Random(seed)
    Array.fill(n)(rng.nextGaussian().toFloat * scale)

  def upload(b: Backend, values: Array[Float]): b.Buf =
    val buf = b.alloc(values.length)
    b.write(buf, values, values.length)
    buf

  /** An F32 tensor backed by native memory that lives as long as the JVM. */
  def f32Tensor(name: String, rows: Int, cols: Int, values: Array[Float]): TensorInfo =
    val seg = Arena.global().allocate(values.length * 4L, 64)
    seg.copyFrom(java.lang.foreign.MemorySegment.ofArray(values))
    TensorInfo(name, if rows == 1 then IArray(cols) else IArray(rows, cols), GgmlType.F32, seg)

  /** Largest absolute difference relative to the largest reference magnitude. */
  def relativeError(actual: Array[Float], expected: Array[Float]): Double =
    require(actual.length == expected.length)
    val scale = expected.iterator.map(v => Math.abs(v.toDouble)).max.max(1e-30)
    actual.indices.iterator.map(i => Math.abs(actual(i).toDouble - expected(i))).max / scale

  def testJvm(main: String, args: String*): ProcessBuilder =
    val executable = Path.of(sys.props("java.home"), "bin", "java").toString
    // sbt loads the application through a child loader of the forked test runner.
    val loaders = Iterator.unfold(Option(getClass.getClassLoader))(_.map(loader => loader -> Option(loader.getParent)))
    val urls = loaders.collect { case loader: URLClassLoader => loader.getURLs }.flatten
    val classpath = (urls.filter(_.getProtocol == "file").map(url => Path.of(url.toURI).toString) ++
      sys.props("java.class.path").split(File.pathSeparator)).toVector.distinct.mkString(File.pathSeparator)
    ProcessBuilder((Seq(executable, "-Xmx512m", "-XX:ActiveProcessorCount=2", "--enable-native-access=ALL-UNNAMED",
      "-cp", classpath, main) ++ args)*).redirectErrorStream(true)
