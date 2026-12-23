package scallama.model

import java.nio.file.{Files, StandardCopyOption}
import scallama.gguf.GgufFile
import scala.util.Using

/** The small Qwen4 of the test resources, as a file. */
private[scallama] object Qwen4File:
  def apply[A](run: GgufFile => A): A =
    val copy = Files.createTempFile("qwen4", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy))(run)
    finally Files.deleteIfExists(copy): Unit
