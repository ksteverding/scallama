package scallama.model

import scallama.CardSuite
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.gguf.GgufFile

/** Small models with recurrent state for a suite: Qwen4 with every part it has (`qwen4/tiny.gguf`), and one of each other kind. */
trait TinyRecurrentFiles extends CardSuite:
  protected lazy val tiny: Path =
    val copy = Files.createTempFile("qwen4-tiny", ".gguf")
    Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
    copy
  override def afterAll(): Unit = Files.deleteIfExists(tiny): Unit

  protected val files = Seq[(String, (GgufFile => Unit) => Unit)](
    "Qwen4"             -> (run => Using.resource(GgufFile.open(tiny))(run)),
    "the delta rule"    -> (run => RecurrentModelFile.file(delta = true, context = 256)(run)),
    "short convolution" -> (run => RecurrentModelFile.file(delta = false, context = 256)(run)),
  )

  protected def said(seed: Int, n: Int): Array[Input] = Array.tabulate(n)(i => Input.token(1 + (seed * 7 + i * (3 + seed % 5) + i / 11) % 29))

  /** Reads `inputs` in passes that end at `ends`, and says what follows each. */
  protected def read(session: Transformer#Session, inputs: Array[Input], sources: Sources = Sources.none)(ends: Int*): Seq[List[Float]] =
    (0 +: ends).zip(ends).map((from, until) => session.eval(inputs.slice(from, until), sources).toList)
