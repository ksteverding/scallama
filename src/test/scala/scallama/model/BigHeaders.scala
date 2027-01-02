package scallama.model

import scallama.audio.AudioInput
import java.io.RandomAccessFile
import java.lang.foreign.MemorySegment
import java.nio.file.{Files, Path}
import java.security.MessageDigest
import java.util.HexFormat
import java.util.zip.ZipInputStream
import scala.io.Source
import scala.util.Using
import scallama.backend.CpuBackend
import scallama.cpu.DenseProducts
import scallama.gguf.{GgmlType, GgufFile, SplitParts}
import scallama.vision.ImageInput

/** GGUF directories without the weights. Each part keeps its own offsets and exactly
  * the original number of bytes after its header. The ZIP entries omit long lists of
  * tokens and the chat template. The full headers can be read separately for those.
  */
private[scallama] object BigHeaders:
  final case class Part(size: Long, header: Int, digest: String)
  final case class Model(id: String, label: String, parts: Seq[Part])

  val models: Seq[Model] = Using.resource(Source.fromResource("big-headers/sources.tsv")) { source =>
    source.getLines().map { line =>
      val fields = line.split("\t")
      val sizes = fields(4).split(",")
      val headers = fields(5).split(",")
      val hashes = fields(6).split(",")
      require(sizes.length == headers.length && sizes.length == hashes.length)
      Model(fields(0), fields(1), sizes.indices.map(i => Part(sizes(i).toLong, headers(i).toInt, hashes(i))))
    }.toVector
  }

  def open[A](id: String)(run: GgufFile => A): A =
    fixture(id)(paths => Using.resource(GgufFile.open(paths.head))(run))

  /** Shortened headers and sparse data, removed when the check finishes. */
  def fixture[A](id: String)(run: Seq[Path] => A): A = zipped("big-headers", models.find(_.id == id).get)(run)

  private def zipped[A](folder: String, model: Model)(run: Seq[Path] => A): A =
    Using.resource(new ZipInputStream(getClass.getResourceAsStream(s"/$folder/${model.id}.zip"))) { zip =>
      sparse(model) { i =>
        require(zip.getNextEntry.getName == s"${i + 1}.header")
        zip.readAllBytes()
      }(run)
    }

  /** Encoders for pictures and sound in the same way, for tests that read their settings and no weight. */
  private val projectors = Map(
    "lfm3-omni:2b" -> Part(size = 949841248L, header = 32064, digest = ""),
    "gemma4:e2b"   -> Part(size = 986833664L, header = 84608, digest = ""),
  )
  def projector[A](model: String)(run: GgufFile => A): A =
    zipped("projector-headers", Model(model.replace(':', '-'), model, Seq(projectors(model))))(paths => Using.resource(GgufFile.open(paths.head))(run))
  /** What a model takes of pictures and, where it hears, of sound. */
  def inputs(model: String): (ImageInput, Option[AudioInput]) =
    projector(model)(file => ImageInput.open(file, 1024, 4096, 8).getOrElse(throw AssertionError(s"$model has no eyes")) -> AudioInput.open(file))

  def full[A](model: Model, directory: Path)(run: GgufFile => A): A =
    sparse(model) { i =>
      val path = directory.resolve(s"${model.id}-${i + 1}")
      val part = model.parts(i)
      val header = Using.resource(Files.newInputStream(path))(_.readNBytes(part.header + 1))
      require(header.length == part.header && HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(header)) == part.digest,
        s"$path differs from the published header")
      header
    }(paths => Using.resource(GgufFile.open(paths.head))(run))

  private def sparse[A](model: Model)(header: Int => Array[Byte])(run: Seq[Path] => A): A =
    val folder = Files.createTempDirectory(Path.of("target"), "headers")
    val paths = model.parts.indices.map(i => folder.resolve(model.id + SplitParts.ending(i + 1, model.parts.size)))
    try
      for i <- paths.indices do
        val part = model.parts(i)
        Using.resource(new RandomAccessFile(paths(i).toFile, "rw")) { out =>
          out.write(header(i))
          out.setLength(out.length() + part.size - part.header)
        }
      run(paths)
    finally
      paths.foreach(path => Files.deleteIfExists(path))
      Files.delete(folder)

  /** Map every matrix even for families whose default CPU backend expands them.
    * The sparse tail contains zeros. Llama checks that its rotary divisors are positive,
    * so supply ones for this shape check. The file's actual factors are unknown.
    */
  def weights(file: GgufFile, config: ModelConfig)(check: Weights[? <: CpuBackend & Singleton] => Unit): Unit =
    val source = file.tensorOpt("rope_freqs.weight").fold(file) { t =>
      require(t.tpe == GgmlType.F32 && t.shape.sameElements(Seq(64)))
      val synthetic = t.copy(data = MemorySegment.ofArray(Array.fill(64)(1f)))
      file.presented(file.metadata, file.tensors.updated(t.name, synthetic))
    }
    Using.resource(CpuBackend(products = Some(DenseProducts.mapped(source.tensors.values)))) { cpu =>
      val weights = Weights[cpu.type](cpu, source, config)
      require(weights.output.rows == config.vocabSize)
      require(weights.lightningWeights.map(_.layers.length).orElse(weights.nano.map(_.layers.length)).getOrElse(weights.blocks.length) == config.layers)
      check(weights)
    }

  def mapWeights(file: GgufFile, config: ModelConfig): Unit =
    weights(file, config)(w => require(w.embedding.cols == config.dim))
