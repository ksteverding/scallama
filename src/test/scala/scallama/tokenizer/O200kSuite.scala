package scallama.tokenizer

import scallama.PromptEncoder

class O200kSuite extends scallama.GptOssFixture:
  test("the real vocabulary agrees with the Ollama runner on o200k boundaries and control tokens") {
    with20b { file =>
      val tok = Tokenizer.fromGguf(file)
      val samples = Seq("12345" -> Seq(7633, 2548), "Hello'S" -> Seq(13225, 31233),
        "e\u0301" -> Seq(68, 13430), "東京の空" -> Seq(108713, 3385, 16207), "camelCASE42" -> Seq(178067, 76384, 4689))
      for (text, ids) <- samples do assertEquals(tok.encode(text).toSeq, ids)
      for (name, id) <- Seq("return" -> 200002, "constrain" -> 200003, "channel" -> 200005, "start" -> 200006,
          "end" -> 200007, "message" -> 200008, "call" -> 200012) do
        assertEquals(tok.encode(s"<|$name|>").toSeq, Seq(id))
        assert(tok.isSpecial(id))
      assertEquals(tok.bos, None)
      val raw = PromptEncoder("oss", tok, None, None, None, false, 0)
      assertEquals(raw.stopTokens, Set(199999, 200002, 200012))
    }
  }
