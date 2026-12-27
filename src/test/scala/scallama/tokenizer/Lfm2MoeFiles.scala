package scallama.tokenizer

import java.nio.file.{Files, Path}

private[scallama] object Lfm2MoeFiles:
  def resolve(size: String): Option[Path] =
    val local = Path.of(s"target/lfm2.5-$size.gguf")
    Option.when(Files.isRegularFile(local))(local)
