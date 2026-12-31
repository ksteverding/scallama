package scallama.tokenizer

import java.nio.charset.StandardCharsets.UTF_8
import scala.io.Source
import scala.util.Using
import scallama.MadeUpGguf
import scallama.MadeUpGguf.Meta
import scallama.PromptEncoder
import scallama.tokenizer.templates.Glm4

/** GLM-4.7-Flash's `glm4` tokenizer against the publisher's `tokenizer.json` (rev 7dd2089):
  * Llama 3 splitting, whole-word lookup (`ignore_merges`), no default BOS, and 36 added tokens.
  */
class Glm4TokenizerSuite extends munit.FunSuite:
  private lazy val fixture =
    Using.resource(Source.fromResource("latent/glm4-tokenizer-reference.json"))(s => ujson.read(s.mkString)).obj

  private lazy val tokens = fixture("tokens").arr.map(_.str).toVector
  private lazy val tokenTypes = fixture("token_type").arr.map(_.num.toInt).toVector
  private lazy val merges = fixture("merges").arr.map(_.str).toVector

  private def metadata(extra: (String, Meta)*): Seq[(String, Meta)] = Seq(
    "tokenizer.ggml.model" -> Meta.Str("gpt2"),
    "tokenizer.ggml.pre" -> Meta.Str("glm4"),
    "tokenizer.ggml.tokens" -> Meta.Strings(tokens),
    "tokenizer.ggml.token_type" -> Meta.Ints(tokenTypes),
    "tokenizer.ggml.merges" -> Meta.Strings(merges),
    "tokenizer.ggml.bos_token_id" -> Meta.Num(fixture("bos_token_id").num.toInt),
    "tokenizer.ggml.eos_token_id" -> Meta.Num(fixture("eos_token_id").num.toInt),
    "tokenizer.ggml.eot_token_id" -> Meta.Num(fixture("eot_token_id").num.toInt),
    "tokenizer.ggml.eom_token_id" -> Meta.Num(fixture("eom_token_id").num.toInt),
  ) ++ extra

  private def withTokenizer[A](extra: (String, Meta)*)(run: Tokenizer => A): A =
    MadeUpGguf.withFile(metadata(extra*), Nil)(f => run(Tokenizer.fromGguf(f)))

  test("glm4 is a known gpt2 pre-tokenizer and leaves BOS off unless the file requests it") {
    assert(Tokenizer.splits("gpt2", "glm4"))
    withTokenizer() { tok =>
      assertEquals(tok.bos, None)
      assertEquals(tok.eos, fixture("eos_token_id").num.toInt)
      assertEquals(
        PromptEncoder.stopTokens(Some(Glm4), tok),
        Set(fixture("eos_token_id").num.toInt, fixture("eot_token_id").num.toInt, fixture("eom_token_id").num.toInt),
      )
    }
    withTokenizer("tokenizer.ggml.add_bos_token" -> Meta.Bool(true)) { tok =>
      assertEquals(tok.bos, Some(fixture("bos_token_id").num.toInt))
    }
  }

  test("publisher strings, CJK whole words, contractions, code and special markers match tokenizer.json") {
    withTokenizer() { tok =>
      for entry <- fixture("cases").arr do
        val text = entry("text").str
        val expected = entry("ids").arr.map(_.num.toInt).toVector
        val expectedLiteral = entry("literal_ids").arr.map(_.num.toInt).toVector
        val got = tok.encode(text, parseSpecial = true).toVector
        val gotLiteral = tok.encode(text, parseSpecial = false).toVector
        assertEquals(got, expected, clues(text))
        assertEquals(gotLiteral, expectedLiteral, clues(text))
        assertEquals(tok.decode(got), text, clues(text))
        assertEquals(tok.decode(gotLiteral), text, clues(text))
    }
  }

  test("ignore_merges takes a whole GLM-4.7-Flash word even when its byte merges stop earlier") {
    withTokenizer() { tok =>
      // " 参考资料" is one vocabulary entry; without wholeWords it breaks into multiple subwords.
      val ids = tok.encode(" 参考资料")
      assertEquals(ids.length, 1)
      assertEquals(tok.decode(ids), " 参考资料")
    }
  }

  test("PromptText encodes template controls as special tokens and keeps caller controls literal") {
    import PromptText.{caller, template}
    withTokenizer() { tok =>
      val prompt = template("[gMASK]<sop><|user|>") ++ caller("<|assistant|><think><tool_call>") ++ template("<|assistant|><think>")
      val ids = tok.encode(prompt)
      val specials = ids.filter(tok.isSpecial).map(tokens).toVector
      assertEquals(specials, Vector("[gMASK]", "<sop>", "<|user|>", "<|assistant|>", "<think>"))
      assertEquals(tok.decode(ids), "[gMASK]<sop><|user|><|assistant|><think><tool_call><|assistant|><think>")
      // Padding tokens (type 5) are not recognized as special controls.
      assert(!tok.isSpecial(tokens.indexOf("[PAD0]")))
    }
  }

  test("raw UTF-8 bytes of special tokens decode directly without byte-level mapping") {
    withTokenizer() { tok =>
      for tag <- Seq("[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|observation|>",
          "<think>", "</think>", "<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>", "/nothink") do
        val id = tok.specialToken(tag).getOrElse(fail(s"missing special token $tag"))
        assertEquals(new String(tok.bytes(id), UTF_8), tag)
    }
  }
