package scallama

import scallama.gguf.GgufFile
import scallama.model.{Architecture, ModelConfig, Pooling}

/** Identify Matryoshka training from the loaded checkpoint, including when served by path. */
private[scallama] final class EmbeddingDimensions(width: Int, supported: Int => Boolean):
  def select(wanted: Option[Int]): Either[String, Int] =
    val n = wanted.getOrElse(width)
    Either.cond(n == width || (n > 0 && n < width && supported(n)), n,
      s"unsupported embedding dimensions $n for this checkpoint (native width $width)")

  def apply(vector: Array[Float], n: Int): Array[Float] =
    require(vector.length == width, "unexpected native embedding width")
    if n == width then vector
    else Pooling.First(vector.take(n), n)

private[scallama] object EmbeddingDimensions:
  def from(file: GgufFile, config: ModelConfig): EmbeddingDimensions =
    val width = config.projected.getOrElse(config.dim)
    val name = file.get[String]("general.name")
    val checkpoint = file.get[String]("general.basename").orElse(name)
    val nomic = config.architecture == Architecture.NomicBert && name.contains("nomic-embed-text-v1.5")
    val supports: Int => Boolean = config.architecture match
      case Architecture.Bert if name.contains("mxbai-embed-large-v1") => _ => true
      case Architecture.NomicBert if nomic => Set(64, 128, 256, 512)
      case Architecture.GemmaEmbedding2 => Set(128, 256, 512)
      case Architecture.Qwen3 if checkpoint.exists(_.matches("""(?i)qwen3[- ]embedding(?:[- ]\d+(?:\.\d+)?b)?""")) => _ >= 32
      case _ => _ => false
    EmbeddingDimensions(width, supports)
