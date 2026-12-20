package scallama

import java.lang.foreign.MemorySegment
import java.nio.file.Path
import scallama.backend.{CpuBackend, ExpertBias, KvCacheType, Preparing}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.Architecture

/** The engine's side of the vector-module check in a child JVM without the module, for
  * [[VectorModuleSuite]]. Each mode is a real first use of the module: a load that computes
  * on the processor asks for it, and one that does not stays quiet.
  */
object VectorModuleProbe:
  def main(args: Array[String]): Unit = VectorModule.atBoundary {
    args.headOption.getOrElse("processor-layers") match
      case "cpu-server" | "one-shot" => VectorModule.cpuServer()
      case "cpu-server-close" =>
        try VectorModule.cpuServer()
        catch case retry: VectorModule.CpuServer =>
          retry.addSuppressed(IllegalStateException("close failed"))
          throw retry
      case "processor-layers" =>
        VectorModule.demand(VectorModule.Place.ProcessorLayers, "probe")
      case "host-experts" =>
        VectorModule.demand(VectorModule.Place.HostExperts, "probe")
      case "requirement-caught" =>
        // A live engine, such as the processor fallback of an encoder, catches the requirement
        // and turns it into a failed request: no retry follows, so no record may be kept.
        try VectorModule.demand(VectorModule.Place.ProcessorLayers, "probe")
        catch case _: VectorModule.Requirement => println("caught")
      case "requirement-again" =>
        throw VectorModule.Requirement("probe", again = true)
      case "requirement-refused" =>
        throw VectorModule.Requirement("probe", again = false)
      case "processor-products" =>
        // Before `DenseProducts.mapped` is constructed, as `CpuBackend.forModel` checks it.
        CpuBackend.forModel(Architecture.GptOss, Iterable.empty, KvCacheType.Auto, Preparing.Silent).close()
      case "split-vision" =>
        LoadParts.visionProducts(Iterable.empty, 3): Unit
      case "processor-dense" =>
        CpuBackend.forModel(Architecture.Gemma4, Iterable.empty, KvCacheType.Auto, Preparing.Silent).close()
      case "processor-experts" =>
        val backend = CpuBackend()
        try
          val gate = TensorInfo("gate", IArray(1, 1, 1), GgmlType.F32, MemorySegment.NULL)
          val bias = ExpertBias(CpuBackend.Matrix(Array.empty[Float], 1, 1), CpuBackend.Matrix(Array.empty[Float], 1, 1),
            CpuBackend.Matrix(Array.empty[Float], 1, 1), CpuBackend.Matrix(Array.empty[Float], 1, 1))
          backend.experts(gate, gate, gate, 1, Some(bias))
        finally backend.close()
      case "processor-mxfp4" =>
        val backend = CpuBackend()
        try
          val gate = TensorInfo("gate", IArray(1, 1, 1), GgmlType.MXFP4, MemorySegment.NULL)
          backend.experts(gate, gate, gate)
        finally backend.close()
      case "dense-history" =>
        scala.util.Using.resource(GgufFile.open(Path.of(args(1)))) { file =>
          scallama.cuda.DenseHistory(file, "probe", "device"): Unit
        }
      case "dense-boundary" =>
        scala.util.Using.resource(GgufFile.open(Path.of(args(1)))) { file =>
          scallama.cuda.DenseBoundary(file, "identity", "device", again = false): Unit
        }
      case other => throw IllegalArgumentException(s"unknown probe mode '$other'")
    println("no restart")
  }
