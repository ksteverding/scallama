package scallama.cpu

import java.nio.file.Path
import scallama.backend.CpuBackend.ExpertSet

/** Each comparison shares the layer schedule and the combine order. Only this
  * benchmark knows how to construct rows backed by an installed CPU library.
  */
private[cpu] enum BenchProduct:
  case Float32, Q8, Q8Per32, Packed256, Packed32, Read, PackedRead
  case Ggml(path: Path)

  def kernel(set: ExpertSet, rows: Int, used: Int, workers: Int): ExpertKernel = this match
    case Ggml(path) => new ExpertKernel(set, rows, used, workers, true,
      Some(GgmlExpertRows.inputs(path, set.dim.max(set.hidden), workers, mx = ExpertTrial.mx(set))), 0)
    case Packed256 | Packed32 => ExpertKernel(set, rows, used, workers, arithmetic = if this == Packed256 then ExpertArithmetic.Q8 else ExpertArithmetic.Q8Per32)
    case Float32 => ExpertKernel(set, rows, used, workers)
    case Q8 => ExpertKernel(set, rows, used, workers, arithmetic = ExpertArithmetic.Q8)
    case Q8Per32 => ExpertKernel(set, rows, used, workers, arithmetic = ExpertArithmetic.Q8Per32)
    case Read | PackedRead => throw IllegalArgumentException("read control has no FFN")

private[cpu] object BenchProduct:
  def library: Option[BenchProduct] = sys.env.get("SCALLAMA_GGML_CPU").filter(_.nonEmpty).map(p => Ggml(Path.of(p)))
