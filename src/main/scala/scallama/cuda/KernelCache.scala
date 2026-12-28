package scallama.cuda

import java.nio.file.Path
import java.util.concurrent.{ExecutionException, ExecutorCompletionService, Executors}
import scallama.backend.{Activation, Preparing}
import scala.io.Source
import scala.util.Using

/** The name a compiled kernel file is kept under. The name includes everything that decides
  * what NVRTC makes of the file, including the toolkit's header directory (NVRTC reads
  * `cuda_fp16.h` from there).
  */
private[cuda] object KernelCache:
  /** Two builds of the same file can serve different layouts, such as linear and paged attention. */
  final case class Input(file: String, defines: Map[String, String] = Map.empty)

  private val Compilers = Thread.ofPlatform().daemon().name("scallama-nvrtc-", 0).factory()

  /** Compile independent inputs together. Only the calling thread owns the CUDA context. */
  def start[M](inputs: Seq[Input], progress: Preparing)(compile: Input => Prepared)(install: Prepared => M): Map[Input, M] =
    val files = inputs.distinct
    progress.during(Preparing.Step.Kernels, Some(files.size.toLong)) {
      val workers = files.size.min(Runtime.getRuntime.availableProcessors())
      Using.resource(Executors.newFixedThreadPool(workers, Compilers)) { threads =>
        val ready = ExecutorCompletionService[(Input, Prepared)](threads)
        files.foreach(file => ready.submit(() => file -> compile(file)))
        Seq.fill(files.size) {
          val (file, prepared) = try ready.take().get()
          catch case failed: ExecutionException => throw Option(failed.getCause).getOrElse(failed)
          file -> install(prepared)
        }.toMap
      }
    }

  /** A kernel file before the driver receives it. It holds the key the file is kept under,
    * the compiled code found under that key, and a function that gives what NVRTC makes of
    * the file. Where nothing was kept, NVRTC's result was made already.
    */
  final case class Prepared(file: String, name: String, kept: Option[KernelCode], compiled: () => Compiled)

  /** A kernel file, either as it was kept or as NVRTC makes it now. This asks nothing of the
    * driver, so the files can be compiled side by side. NVRTC's result for a source is kept
    * and found again by the source, the target it was compiled for (named as a compute
    * capability), the compiler and its options, the toolkit's header directory it reads,
    * and whether device code was asked for. (PTX has the name it had before device code was
    * kept: the text is the same.) A file compiled with `defines` is kept under them as well.
    */
  def prepare(file: String, defines: Map[String, String], target: CompileTarget, device: Boolean, kept: Kept): Prepared =
    val source  = sourceOf(file)
    val name    = keptName(source, target, Nvrtc.version, device, defines, Nvrtc.includeDir)
    def compile() = Nvrtc.compile(source, file, target, defines, device = device)
    kept.bytes("kernels", name).map(KernelCode.of) match
      case found @ Some(_) => Prepared(file, name, found, () => compile())
      case None =>
        val compiled = compile()
        Prepared(file, name, None, () => compiled)

  def keptName(source: String, target: CompileTarget, version: String, device: Boolean,
               defines: Map[String, String], headers: Option[Path]): String =
    val named = defines.toSeq.sorted.map((k, v) => s"-D$k=$v")
    Kept.key(Seq(source, target.capability.toString, version) ++ Option.when(device)("device code") ++ headers.map(_.toString) ++ named ++
      Nvrtc.Options*)

  /** The files whose kernels turn queries and keys into attention scores. This includes the
    * file that estimates which pages of a pool to choose.
    */
  private val ScoringFiles = Set("kernels.cu", "attention.cu", "attention_paged.cu", "attention_q8.cu", "kv_q8.cu", "kv_q8_paged.cu", "kv_q8_heads.cu", "kv_pool.cu")

  /** What a kernel file is compiled with for a model that soft-caps its attention scores at
    * `cap` (`CAPPED` in common.cu): the cap for the files that compute scores, and nothing
    * for the others. This define in the file's key keeps a file compiled this way apart from
    * the same file without the cap.
    */
  def softCap(file: String, cap: Option[Float]): Map[String, String] =
    cap.filter(_ => ScoringFiles(file)).map(bound => "SOFT_CAP" -> s"${bound}f").toMap

  /** What a kernel file is compiled with for a model whose experts use Inkling 2's gate: the
    * model's two bounds of the gate (`SITU_BETA` in common.cu), for the file that does the
    * gating.
    */
  def situ(file: String, bounds: Option[Activation.Situ]): Map[String, String] =
    bounds.filter(_ => file == "kernels.cu").fold(Map.empty)(b => Map("SITU_BETA" -> s"${b.beta}f", "SITU_LINEAR" -> s"${b.linear}f"))

  /** The sources of only the modules used in the product and attention trials. Each compiled
    * module has its own key over its full source and defines. The defines of `KernelRows.Added`
    * are not part of this key: they add kernels to a module and leave the others as they are,
    * so a time measured for a model without them holds for a model with them.
    */
  def trialSources(wide: Boolean)(read: String => String): String =
    val files = Seq("kernels.cu", "tensor.cu", "rows_stacked.cu", "attention.cu", "attention_q8.cu")
    Kept.key(files.map(read) ++ Option.when(wide)("WIDE_INPUT") ++ Nvrtc.Options*)

  def decoderKey(key: String, cap: Option[Float]): String = key + cap.fold("")(x => s"|cap=$x")

  private[cuda] def sourceOf(file: String): String =
    def read(name: String): String = Using.resource(Source.fromResource(s"kernels/$name", getClass.getClassLoader))(_.mkString)
    // NVRTC reads a string and has no include directory for files inside the jar. Inline the
    // shared resource headers so the module key and the calibration key both cover their
    // contents.
    read("common.cu") + LocalHeader.replaceAllIn(read(file), m => java.util.regex.Matcher.quoteReplacement(read(m.group(1))))

  private val LocalHeader = """(?m)^#include "([a-z0-9_]+\.cuh)"$""".r
