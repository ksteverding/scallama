package scallama

import scallama.model.{ModelConfig, SlidingWindowFixture}

class DraftVocabularySuite extends munit.FunSuite:
  test("a changed token at the same ID is refused before choosing a backend or layout") {
    SlidingWindowFixture.modelFile(1, everywhere = true, assistant = true) { target =>
      SlidingWindowFixture.modelFile(2, everywhere = true, assistant = true, firstToken = "z") { draft =>
        def decoder(options: EngineOptions) = LoadParts.Decoder(Some(draft), target, options, ModelConfig.fromGguf(target))
        for slots <- Seq(1, 4) do
          val error = intercept[IllegalArgumentException](decoder(EngineOptions(draftModel = Some("draft"), parallel = slots)))
          assert(error.getMessage.contains("same vocabulary"), error.getMessage)
        val automatic = decoder(EngineOptions(assistantAsComes = true))
        assert(automatic.invalid.exists(_.contains("same vocabulary")))
        assertEquals(automatic.small, None)
      }
    }
  }

  import MadeUpGguf.{Meta, decoderMetadata, denseDecoder, withFile}
  import Meta.*
  import gguf.GgufFile
  import scala.util.Using

  private val words = Seq("a", "bc", "Ġ", "é", "<eot>", "<eos>", " ", "<pad>")
  private val types = Seq(1, 1, 1, 1, 3, 3, 4, 3)
  private val fields = decoderMetadata("llama", 4, 1,
    "tokenizer.ggml.model" -> Str("gpt2"), "tokenizer.ggml.token_type" -> Ints(types),
    "tokenizer.ggml.tokens" -> Strings(words), "tokenizer.ggml.eos_token_id" -> Num(5),
    "tokenizer.ggml.eos_token_ids" -> Ints(Seq(4)))

  test("the header and load agree on bytes, token boundaries and the end token, and on nothing the draft leaves to the target") {
    withFile(fields, denseDecoder(4)) { target =>
      val config = ModelConfig.fromGguf(target)
      val signature = DraftVocabulary.fingerprint(target, config)
      def check(matches: Boolean, changes: (String, Meta)*): Unit =
        withFile(fields ++ changes, denseDecoder(4)) { draft =>
          Using.resource(GgufFile.draftHeader(draft.path)) { header =>
            assertEquals(header.tensor("token_embd.weight").data.byteSize(), 0L)
            assertEquals(header.metadata.keySet.intersect(Set("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.scores")), Set.empty[String])
            assertEquals(DraftVocabulary.fingerprint(header, config) == signature, matches, clues(changes))
          }
          assertEquals(scala.util.Try(DraftVocabulary.check(target, config, draft, config)).isSuccess, matches, clues(changes))
        }
      check(false, "tokenizer.ggml.tokens" -> Strings(Seq("ab", "c") ++ words.drop(2)))
      check(false, "tokenizer.ggml.tokens" -> Strings(words.updated(2, "ġ")))
      check(false, "tokenizer.ggml.eos_token_id" -> Num(4))
      // Conversions of one model differ in these, and the draft's own are never read.
      check(true, "tokenizer.ggml.tokens" -> Strings(words.updated(4, "<reserved>")))
      check(true, "tokenizer.ggml.padding_token_id" -> Num(7), "tokenizer.ggml.bos_token_id" -> Num(4))
      check(true, "tokenizer.ggml.eos_token_ids" -> Ints(Seq(7)))
      check(true, "tokenizer.ggml.eos_token_ids" -> Ints(Seq(5, 4, 4)), "tokenizer.ggml.token_type" -> Ints(types :+ 3),
        "tokenizer.ggml.merges" -> Strings(Seq("b c")), "tokenizer.ggml.scores" -> Floats(Seq(2f)), "tokenizer.chat_template" -> Str("other"))
    }
  }

  test("an incomplete named tokenizer can omit details but cannot contradict the target") {
    withFile(fields, denseDecoder(4)) { target =>
      val config = ModelConfig.fromGguf(target)
      def check(compatible: Boolean, entries: (String, Meta)*): Unit =
        withFile(decoderMetadata("llama", 4, 1, entries*), denseDecoder(4)) { draft =>
          assertEquals(scala.util.Try(DraftVocabulary.check(target, config, draft, config)).isSuccess, compatible, clues(entries))
        }
      check(true)
      check(false, "tokenizer.ggml.model" -> Str("llama"))
      check(false, "tokenizer.ggml.eos_token_id" -> Num(4))
      check(false, "tokenizer.ggml.tokens" -> Strings(words.reverse))
      check(true, "tokenizer.ggml.tokens" -> Strings(words.take(4)))
    }
  }

  test("a named draft can leave BOS unused, as in the split host draft") {
    SlidingWindowFixture.modelFile(1, everywhere = true, family = "llama", assistant = true, bos = Some(1)) { target =>
      SlidingWindowFixture.modelFile(2, everywhere = true, family = "llama", assistant = true, bos = Some(-1)) { draft =>
        val config = ModelConfig.fromGguf(target)
        val decoder = LoadParts.Decoder(Some(draft), target, EngineOptions(draftModel = Some("draft")), config)
        assert(decoder.standalone.isDefined)
        assertEquals(DraftVocabulary.fingerprint(target, config), DraftVocabulary.fingerprint(draft, config))
      }
    }
  }
