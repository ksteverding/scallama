package scallama.tokenizer

import java.nio.file.Files
import scallama.Fixtures
import scala.util.Using
import scallama.gguf.GgufFile

/** Qwen4's vocabulary against llama.cpp's tokenizer (b12969, `llama-tokenize --ids --no-bos`
  * on qwen4:35b-a3b): the type `qwen4` splits as Qwen3.5 and takes whole words before merges.
  */
class Qwen4TokenizerSuite extends munit.FunSuite:
  private val reference: Seq[(String, Seq[Int])] = Seq(
    "Hello, world! It's 2026 and we've got 1234567 tokens." ->
      Seq(9419, 11, 1814, 0, 1049, 579, 220, 17, 15, 17, 21, 321, 567, 2908, 2597, 220, 16, 17, 18, 19, 20, 21, 22, 10885, 13),
    "def f(x):\n    return x ** 2  # square\n\n\nprint(f(3.14159))" ->
      Seq(727, 281, 2007, 1590, 198, 262, 460, 830, 2972, 220, 17, 220, 653, 9057, 1358, 1302, 925, 7, 18, 13, 16, 19, 16, 20, 24, 578),
    "Der Flu\u00df flie\u00dft \u00fcber die Br\u00fccke; na\u00efve caf\u00e9 d\u00e9j\u00e0 vu, e\u0301 combining." ->
      Seq(21483, 58488, 7746, 1274, 187887, 83, 13389, 2659, 3135, 175866, 26, 91603, 571, 50203, 44311, 31441, 11, 378, 52033, 33041, 13),
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3068\u4e2d\u6587\u6587\u672c\uff0c\ud55c\uad6d\uc5b4 \ud14d\uc2a4\ud2b8\u3002" ->
      Seq(247359, 15303, 210342, 18602, 99986, 109120, 3709, 174675, 30061, 225287, 1710),
    "emoji \ud83d\ude42\ud83d\udc4d\ud83c\udffd and symbols \u00b1\u00d7\u00f7 \u2192 \u2211 \t tabs   spaces  \n\n" ->
      Seq(36280, 26594, 9008, 239, 235, 9008, 237, 121, 321, 17210, 19671, 17044, 169814, 11069, 11654, 239, 6800, 21700, 256, 12258, 18050),
    "<|im_start|>user\nWhat is <think>this</think>?<|im_end|>\n<|im_start|>assistant\n<think></think>" ->
      Seq(248045, 846, 198, 3710, 369, 220, 248068, 559, 248069, 30, 248046, 198, 248045, 74455, 198, 248068, 248069),
    "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>" ->
      Seq(248058, 198, 27, 1628, 27362, 67017, 29, 198, 27, 15704, 28, 8656, 29, 198, 57590, 198, 510, 15704, 29, 198, 510, 1628, 29, 198, 248059),
    " internationalization antidisestablishmentarianism the The THE  the" ->
      Seq(6286, 1954, 3094, 81333, 32294, 468, 8555, 2074, 279, 561, 3067, 220, 279),
  )

  test("texts of several scripts, code, markers and tool calls get the reference's tokens") {
    val path = Fixtures.qwen4Header
    assume(Files.isRegularFile(path), s"$path is not here")
    Using.resource(GgufFile.open(path)) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      for (text, tokens) <- reference do assertEquals(tokenizer.encode(text).toSeq, tokens, clues(text))
    }
  }
