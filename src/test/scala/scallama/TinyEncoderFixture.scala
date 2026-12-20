package scallama

import java.nio.file.{Files, Path}

private[scallama] trait TinyEncoderFixture:
  protected def fixture[A](context: Int = 8, pool: Int = 1, lower: Boolean = true, strip: Boolean = true)(run: Path => A): A =
    val path = Files.createTempFile("scallama-tiny-encoder", ".gguf")
    try
      TinyEncoder.write(path, context, pool, lower, strip)
      run(path)
    finally Files.delete(path)

