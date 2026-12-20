package scallama

import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scala.util.Using

trait GptOssFixture extends munit.FunSuite:
  protected def with20b[A](body: GgufFile => A): A =
    val path = ModelStore.resolve(sys.env.getOrElse("SCALLAMA_TEST_GPT_OSS", "gpt-oss:20b"))
    assume(path.isRight, "the gpt-oss:20b GGUF is unavailable")
    Using.resource(GgufFile.open(path.toOption.get))(body)
