package scallama.gguf

import java.nio.file.Path
import scala.concurrent.duration.Duration
import scala.util.Using
import scallama.{CompletionRequest, Device, Engine, EngineOptions, MadeUpGguf, Prompt}
import scallama.MadeUpGguf.Meta
import scallama.sampling.SamplingParams
import scallama.simulation.Family

/** Every entry of a model file in turn missing, of another kind or at an edge, and every tensor missing or
  * of another shape. The engine serves such a file or says what is wrong with it; it never stops
  * with an error of the language, which tells a user nothing.
  */
class ModelFileMatrixSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")
  private val request = CompletionRequest(Prompt.Raw("abc"), SamplingParams.Greedy, maxTokens = 3, pastEnd = true)

  private def odd(value: Meta): Seq[Meta] = value match
    case Meta.Num(n)      => Seq(0, -1, 1, n + 1, Int.MaxValue).filter(_ != n).map(Meta.Num(_)) :+ Meta.Str("x") :+ Meta.Ints(Nil)
    case Meta.Unsigned(_) => Seq(Meta.Num(0), Meta.Num(-1), Meta.Str("x"))
    case Meta.Real(_) | Meta.Real64(_) => Seq(0f, -1f, Float.NaN, Float.PositiveInfinity).map(Meta.Real(_)) :+ Meta.Str("x")
    case Meta.Bool(b)     => Seq(Meta.Bool(!b), Meta.Str("x"))
    case Meta.Str(_)      => Seq(Meta.Str(""), Meta.Str("x"), Meta.Num(1))
    case Meta.Bools(v)    => Seq(Meta.Bools(Nil), Meta.Bools(v.drop(1)), Meta.Num(1))
    case Meta.Strings(v)  => Seq(Meta.Strings(Nil), Meta.Strings(v.drop(1)), Meta.Num(1))
    case Meta.Ints(v)     => Seq(Meta.Ints(Nil), Meta.Ints(v.drop(1)), Meta.Ints(v.map(_ => -1)), Meta.Ints(v.map(_ => Int.MaxValue)), Meta.Str("x"))
    case Meta.Floats(v)   => Seq(Meta.Floats(Nil), Meta.Floats(v.drop(1)), Meta.Str("x"))
    case Meta.Wides(v)    => Seq(Meta.Wides(Nil), Meta.Wides(v.drop(1)), Meta.Str("x"))

  private def shown(value: Meta): String = value.toString.take(60)

  /** What is wrong with how a file was taken, if something is. */
  private def taken(path: Path): Option[String] =
    try
      Using.resource(Engine.load(path.toString, EngineOptions(device = Device.Cpu, contextSize = 32, parallel = 1)))(_.complete(request)()): Unit
      None
    catch
      case refused: (IllegalArgumentException | GgufError | java.io.IOException) =>
        val said = Option(refused.getMessage).getOrElse("")
        Option.when(said.length < 12 || said.trim == "requirement failed")(s"refused with '$said'")
      // The exact products of the engine refuse a size that no array has; only a damaged file has one.
      case huge: ArithmeticException if huge.getMessage.endsWith("overflow") => None
      case error: Throwable => Some(s"$error at ${error.getStackTrace.find(_.getClassName.startsWith("scallama")).getOrElse("?")}")

  for family <- Family.everyFamily do
    test(s"a file with one thing wrong is served or refused by name: ${family.name}") {
      family.open { path =>
        val (metadata, tensors) = MadeUpGguf.parts(path)
        val entries = metadata.zipWithIndex.iterator.flatMap { case ((key, value), i) =>
          odd(value).iterator.map(other => (s"$key = ${shown(other)}", metadata.updated(i, key -> other), tensors)) ++
            Iterator((s"no $key", metadata.patch(i, Nil, 1), tensors))
        }
        // One tensor stands for those of the same name in the other layers.
        val kinds = tensors.zipWithIndex.distinctBy((t, _) => t.name.replaceAll("\\d+", "N"))
        val shapes = kinds.iterator.flatMap { (t, i) =>
          val row = t.raw.size / t.dims.head
          Iterator((s"no ${t.name}", metadata, tensors.patch(i, Nil, 1))) ++
            Option.when(t.dims.head > 1 && t.raw.size % t.dims.head == 0)((s"${t.name} without its last row", metadata,
              tensors.updated(i, t.copy(dims = t.dims.updated(0, t.dims.head - 1), raw = t.raw.dropRight(row))))) ++
            Option.when(t.dims.distinct.size > 1)((s"${t.name} turned over", metadata, tensors.updated(i, t.copy(dims = t.dims.reverse))))
        }
        val wrong = (entries ++ shapes).flatMap { (what, meta, own) =>
          val file = java.nio.file.Files.createTempFile("matrix", ".gguf")
          try
            java.nio.file.Files.write(file, MadeUpGguf.bytes(meta, own))
            taken(file).map(why => s"$what: $why")
          finally java.nio.file.Files.delete(file)
        }.toSeq
        assert(wrong.isEmpty, s"${wrong.size} files:\n${wrong.take(200).mkString("\n")}")
      }
    }
