package scallama.cuda

import java.nio.file.Path
import java.util.concurrent.{ExecutionException, ExecutorCompletionService, Executors}
import scallama.backend.{Activation, Preparing}
import scala.io.Source
import scala.util.Using

/** The name a compiled kernel file is kept under: everything that decides what NVRTC makes
  * of it, the toolkit's header directory included (its `cuda_fp16.h` is read from there).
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

  /** A kernel file before the driver has it: under what it is kept, what was kept of it, and
    * what NVRTC makes of it, which was made already where nothing was kept.
    */
  final case class Prepared(file: String, name: String, kept: Option[KernelCode], compiled: () => Compiled)

  /** A kernel file as it was kept, or as NVRTC makes it now; this asks nothing of the driver,
    * so that the files can be compiled side by side. What NVRTC makes of a source is kept and
    * found again by the source, the target it was compiled for (named as a compute capability
    * is), the compiler and its options, the toolkit's header directory it reads, and whether
    * device code was asked for. (PTX has the name it had before device code was kept: the text is the same.)
    * A file compiled with `defines` is kept under them as well.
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

  /** The files whose kernels turn queries and keys into attention scores, the estimate that
    * chooses the pages of a pool among them.
    */
  private val ScoringFiles = Set("kernels.cu", "attention.cu", "attention_paged.cu", "attention_q8.cu", "kv_q8.cu", "kv_q8_paged.cu", "kv_q8_heads.cu", "kv_pool.cu")

  /** What a kernel file is compiled with for a model that soft-caps its attention scores at
    * `cap` (`CAPPED` in common.cu): the cap, for the files that score, and nothing else. A
    * file compiled so is kept apart from the same file without, by this define in its name.
    */
  def softCap(file: String, cap: Option[Float]): Map[String, String] =
    cap.filter(_ => ScoringFiles(file)).map(bound => "SOFT_CAP" -> s"${bound}f").toMap

  /** What a kernel file is compiled with for a model whose experts go through Inkling 2's
    * gate: the model's two bounds of it (`SITU_BETA` in common.cu), for the file that gates.
    */
  def situ(file: String, bounds: Option[Activation.Situ]): Map[String, String] =
    bounds.filter(_ => file == "kernels.cu").fold(Map.empty)(b => Map("SITU_BETA" -> s"${b.beta}f", "SITU_LINEAR" -> s"${b.linear}f"))

  /** Only modules used in the product and attention trials. Each compiled
    * module has its own key over its full source and defines. The defines of
    * `KernelRows.Added` are no part of this one: they add kernels to a module and leave the
    * others as they are, so what was timed for a model without them holds for a model with them.
    */
  def trialSources(wide: Boolean)(read: String => String): String =
    val files = Seq("kernels.cu", "tensor.cu", "rows_stacked.cu", "attention.cu", "attention_q8.cu")
    Kept.key(files.map(read) ++ Option.when(wide)("WIDE_INPUT") ++ Nvrtc.Options*)

  def decoderKey(key: String, cap: Option[Float]): String = key + cap.fold("")(x => s"|cap=$x")

  private[cuda] def sourceOf(file: String): String =
    def read(name: String): String = Using.resource(Source.fromResource(s"kernels/$name", getClass.getClassLoader))(_.mkString)
    // NVRTC reads a string, with no include directory for files inside the jar. Inline the
    // shared resource headers so both the module and calibration keys cover their contents.
    read("common.cu") + LocalHeader.replaceAllIn(read(file), m => java.util.regex.Matcher.quoteReplacement(read(m.group(1))))

  private val LocalHeader = """(?m)^#include "([a-z0-9_]+\.cuh)"$""".r
