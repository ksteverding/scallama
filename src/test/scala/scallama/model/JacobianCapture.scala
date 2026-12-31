package scallama.model

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path, StandardOpenOption}
import scala.util.Using
import scallama.backend.{CpuBackend, KvCacheType, StartProgress}
import scallama.gguf.{Dequant, GgufFile, TensorInfo}
import scallama.tokenizer.Tokenizer

/** Saves the last token's residual after each layer, before the final normalization.
  * The model's own logits let the reader check its projection of the last layer.
  */
object JacobianCapture:
  private val Layers = 24
  private val Width = 1024
  private val Vocabulary = 248320
  private val Chunk = 256 * Width

  private final class Floats(path: Path) extends AutoCloseable:
    private val bytes = ByteBuffer.allocate(4 * Chunk.max(Vocabulary)).order(ByteOrder.LITTLE_ENDIAN)
    private val out = Files.newOutputStream(path, StandardOpenOption.CREATE_NEW)
    def write(values: Array[Float], count: Int): Unit =
      bytes.asFloatBuffer().put(values, 0, count)
      out.write(bytes.array(), 0, 4 * count)
    def close(): Unit = out.close()

  // Read the output matrix a few rows at a time so the capture needs no second copy of it.
  private def save(path: Path, tensor: TensorInfo): Unit =
    val size = Math.toIntExact(tensor.elems)
    val values = new Array[Float](Chunk.min(size))
    Using.resource(Floats(path)) { out =>
      for start <- 0 until size by Chunk do
        val count = Chunk.min(size - start)
        Dequant.range(tensor, start.toLong, count, values, 0)
        out.write(values, count)
    }

  private def capture(file: GgufFile, ids: Array[Int], states: Floats, logits: Floats): Unit =
    val last = ids.length - 1
    val rows = Vector.newBuilder[LayerTrace.Record]
    Using.resource(CpuBackend.forModel(Architecture.Qwen35, file, KvCacheType.Native, StartProgress.Silent)) { cpu =>
      LayerCapture.run(cpu, file, ids, residualsOnly = true) { row =>
        if row.at.position == last && (row.at.block == "ffn" || row.at.block == "output") then rows += row: Unit
      }
    }
    val kept = rows.result()
    require(kept.size == Layers + 1, s"expected $Layers residuals and the output, got ${kept.size} rows")
    def checked(row: LayerTrace.Record, point: LayerTrace.Point, width: Int): Array[Float] =
      require(row.at == point, s"expected $point, got ${row.at}")
      require(row.values.length == width && row.values.forall(_.isFinite), s"expected $width finite values at $point")
      row.values
    for i <- 0 until Layers do
      val point = LayerTrace.Point(last, ids.last, i, i, "ffn", "residual")
      states.write(checked(kept(i), point, Width), Width)
    val output = LayerTrace.Point(last, ids.last, -1, -1, "output", "logits")
    logits.write(checked(kept.last, output, Vocabulary), Vocabulary)

  def main(args: Array[String]): Unit =
    require(args.length == 3, "usage: JacobianCapture MODEL.gguf PROMPTS.txt NEW_DIR")
    Using.resource(GgufFile.open(Path.of(args(0)))) { file =>
      val config = ModelConfig.fromGguf(file)
      require(config.architecture == Architecture.Qwen35 && file[String]("general.name") == "Qwen3.5-0.8B",
        "capture needs Qwen3.5-0.8B")
      require(config.layers == Layers && config.dim == Width && config.vocabSize == Vocabulary,
        s"expected $Layers layers of width $Width and a vocabulary of $Vocabulary")
      require(config.normEps == 1e-6f && config.logitScale == 1f && config.logitSoftCap.isEmpty,
        "expected RMS epsilon 1e-6 and unscaled logits without a soft cap")
      val gain = file.tensor("output_norm.weight")
      val head = file.tensorOpt("output.weight").getOrElse(file.tensor("token_embd.weight"))
      require(gain.shape.sameElements(Seq(Width)) && head.shape.sameElements(Seq(Vocabulary, Width)),
        s"unexpected output tensors $gain and $head")
      val tokenizer = Tokenizer.fromGguf(file)
      require(tokenizer.vocabSize == Vocabulary, s"the tokenizer needs $Vocabulary tokens")
      val prompts = Files.readString(Path.of(args(1))).linesIterator.map(line => tokenizer.encode(line)).toVector
      require(prompts.nonEmpty && prompts.forall(ids => ids.nonEmpty && ids.length <= config.trainedContext),
        "give one or more prompts, each with at least one token and within the trained context")
      val dir = Files.createDirectory(Path.of(args(2)))
      Using.resources(Floats(dir.resolve("states.f32")), Floats(dir.resolve("logits.f32"))) { (states, logits) =>
        prompts.foreach(ids => capture(file, ids, states, logits))
      }
      save(dir.resolve("gain.f32"), gain)
      save(dir.resolve("head.f32"), head)
      val vocab = ujson.Arr.from((0 until Vocabulary).map(id => tokenizer.decode(Seq(id))))
      Files.writeString(dir.resolve("vocab.json"), vocab.render(), StandardOpenOption.CREATE_NEW)
      val ids = ujson.Arr.from(prompts.map(tokens => ujson.Arr.from(tokens)))
      Files.writeString(dir.resolve("ids.json"), ids.render(), StandardOpenOption.CREATE_NEW): Unit
    }
