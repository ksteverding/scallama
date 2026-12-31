package scallama.model

import java.nio.file.Path
import scala.util.Using
import scallama.backend.{Backend, CpuBackend, KvCacheType, StartProgress}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile

/** Developer command, run from the test classpath. */
object LayerCompare:
  private val usage = """LayerCompare capture cpu|cpu-layers|cpu-residuals|cuda|exact MODEL.gguf TRACE TOKEN...
    |LayerCompare compare LEFT RIGHT [ABSOLUTE RELATIVE]""".stripMargin

  private def open(mode: String, file: GgufFile): Backend =
    val config = ModelConfig.fromGguf(file)
    mode match
      case "cpu" | "cpu-layers" | "cpu-residuals" =>
        CpuBackend.forModel(config.architecture, file, KvCacheType.Native, StartProgress.Silent)
      case "cuda" | "exact" =>
        CudaBackend(exact = mode == "exact", kvCacheType = KvCacheType.Native, foresight = false,
          scoreCap = config.attentionSoftCap, situ = config.looping.map(_.activation))
      case _ => throw IllegalArgumentException(usage)

  def main(args: Array[String]): Unit = args match
    case Array("capture", mode, model, path, ids*) if ids.nonEmpty =>
      val tokens = ids.map(_.toInt).toArray
      Using.resource(GgufFile.open(Path.of(model))) { file =>
        Using.resource(open(mode, file)) { backend =>
          val config = ModelConfig.fromGguf(file)
          def last(at: LayerTrace.Point): Boolean =
            at.layer >= 0 && (config.lightning.isDefined || at.block == "ffn" || at.block == "experts" ||
              config.nemo.exists(n => n.dense(at.layer) == 0 && n.routed(at.layer) == 0))
          LayerTrace.write(Path.of(path)) { emit =>
            LayerCapture.run(backend, file, tokens, residualsOnly = mode != "cpu") { row =>
              if mode != "cpu-layers" then emit(row)
              else if row.at.state == "residual" && last(row.at) then
                emit(row.copy(at = row.at.copy(block = "layer")))
            }
          }
        }
      }
      println(s"Wrote ${tokens.length} tokens to $path")
    case Array("compare", left, right, bounds*) =>
      val limits = bounds.toList match
        case Nil => LayerTrace.Limits()
        case Seq(absolute, relative) => LayerTrace.Limits(absolute.toDouble, relative.toDouble)
        case _ => throw IllegalArgumentException(usage)
      println(s"Absolute limit ${limits.absolute}, relative limit ${limits.relative}")
      LayerTrace.compare(Path.of(left), Path.of(right), limits) match
        case None => println("All records agree within the limits.")
        case Some(why) =>
          System.err.println(s"First difference at $why")
          sys.exit(1)
    case _ => throw IllegalArgumentException(usage)
