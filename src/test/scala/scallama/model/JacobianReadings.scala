package scallama.model

import scallama.{Device, Engine, EngineOptions, LensCommand, Prompt}
import java.nio.file.{Files, Path}
import scala.util.Using

/** Reads every prompt of a list with the logit lens and with each lens file named, and saves each reading
  * as the JSON of `scallama lens`. `between.py` and `published.py` in `tools/jacobian` count in them.
  * The prompt is the second column of the list, with `\n` for a line break.
  */
object JacobianReadings:
  def main(args: Array[String]): Unit = args.toList match
    case device :: model :: questions :: layers :: positions :: folder :: files =>
      val prompts = Files.readString(Path.of(questions)).linesIterator.map(_.split('\t')(1).replace("\\n", "\n")).toVector
      val ask     = LensAsk(LensLayers.parse(layers), if positions == "last" then LensPositions.Last else LensPositions.All, top = 10)
      val out     = Files.createDirectory(Path.of(folder))
      Using.resource(Engine.load(model, EngineOptions(device = Device.valueOf(device.capitalize), contextSize = 128, prefixSharing = Some(false)))) { engine =>
        def save(name: String, ask: LensAsk): Unit =
          for (prompt, i) <- prompts.zipWithIndex do
            val reading = engine.lens(Prompt.Raw(prompt), ask).fold(rejection => sys.error(rejection.message), identity)
            Files.writeString(out.resolve(s"$name-$i.json"), ujson.write(LensCommand.json(engine.modelName, engine.tokenizer, reading))): Unit
          Console.err.println(s"$name: ${prompts.length} prompts read")
        save("logit", ask)
        for file <- files.map(Path.of(_)) do
          Using.resource(JacobianLens.open(file).fold(sys.error, identity)) { lens =>
            save(file.getFileName.toString.stripSuffix(".gguf"), ask.copy(matrices = Some(lens)))
          }
      }
    case _ => sys.error("usage: JacobianReadings cpu|auto MODEL QUESTIONS.tsv LAYERS last|all NEW_DIR [LENS.gguf ...]")
