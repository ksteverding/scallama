package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}
import java.nio.charset.StandardCharsets.UTF_8
import scala.util.Using
import scallama.{Device, Engine, EngineOptions, ExpertFixture, MadeUpGguf, WorkQueue}
import scallama.gguf.Dequant
import scallama.model.{Qwen4File, SlidingWindowFixture}

class LensServerSuite extends munit.FunSuite:
  private def postRaw(routes: OpenAiRoutes, path: String, body: ujson.Obj): (Int, String) =
    val bytes = body.render().getBytes(UTF_8)
    val out   = ByteArrayOutputStream()
    val ex    = new HttpIngressSuite.Exchange(path, ByteArrayInputStream(bytes), out)
    routes.route(ex)
    (ex.status, new String(out.toByteArray, UTF_8))

  private def post(routes: OpenAiRoutes, path: String, body: ujson.Obj): (Int, ujson.Value) =
    val (status, text) = postRaw(routes, path, body)
    (status, ujson.read(text))

  private def sseData(raw: String): Vector[String] =
    raw.linesIterator.filter(_.startsWith("data: ")).map(_.stripPrefix("data: ")).toVector

  private def chat(fields: (String, ujson.Value)*): ujson.Obj =
    ujson.Obj.from(Seq(
      "model" -> ujson.Str("test"),
      "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "rainy")),
      "max_tokens" -> ujson.Num(3),
      "temperature" -> ujson.Num(0),
    ) ++ fields)

  private def withRoutes(path: String, context: Int = 128)(run: (Engine, OpenAiRoutes) => Unit): Unit =
    val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = 1)
    Using.resource(Engine.load(path, options)) { engine =>
      val routes = OpenAiRoutes(engine, None, HttpIngress(engine.servingLimits), WorkQueue(engine.servingLimits))
      run(engine, routes)
    }

  test("generated lens positions match chat logprobs at the last layer on Qwen4 behind the scheduler") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (engine, routes) =>
        val lastLayer = engine.config.layers - 1
        val (status, body) = post(routes, "/v1/chat/completions", chat(
          "logprobs" -> true,
          "top_logprobs" -> 5,
          "lens" -> ujson.Obj(
            "layers" -> ujson.Arr(0, lastLayer),
            "positions" -> "generated",
            "top" -> 5,
          ),
        ))
        assertEquals(status, 200, body.render())
        val choice = body("choices")(0)
        val lpContent = choice("logprobs")("content").arr
        val lensContent = choice("lens")("content").arr
        assert(lpContent.nonEmpty)
        assertEquals(lensContent.length, lpContent.length)
        val promptTokens = body("usage")("prompt_tokens").num.toInt
        for j <- lpContent.indices do
          val entry = lensContent(j)
          assertEquals(entry("position").num.toInt, promptTokens + j)
          assertEquals(entry("token").str, lpContent(j)("token").str)
          assertEquals(entry("bytes"), lpContent(j)("bytes"))
          val layers = entry("layers").arr
          assertEquals(layers.map(_("layer").num.toInt).toSeq, Seq(0, lastLayer))
          assertEquals(layers.last("top_logprobs"), lpContent(j)("top_logprobs"))

        // An ordinary request without lens omits the lens field completely.
        val (plainStatus, plainBody) = post(routes, "/v1/chat/completions", chat())
        assertEquals(plainStatus, 200, plainBody.render())
        assert(!plainBody("choices")(0).obj.contains("lens"))
      }
    }
  }

  test("prompt positions and layer selectors work through /v1/chat/completions") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (engine, routes) =>
        val (s1, b1) = post(routes, "/v1/chat/completions", chat(
          "max_tokens" -> 1,
          "lens" -> ujson.Obj("layers" -> "every:2", "positions" -> ujson.Arr(0, 2), "top" -> 3),
        ))
        assertEquals(s1, 200, b1.render())
        val content = b1("choices")(0)("lens")("content").arr
        assertEquals(content.map(_("position").num.toInt).toSeq, Seq(0, 2))
        for entry <- content do
          assertEquals(entry("layers").arr.map(_("layer").num.toInt).toSeq, (0 until engine.config.layers by 2).toSeq)
          for layer <- entry("layers").arr do
            assertEquals(layer("top_logprobs").arr.length, 3)

        val (s2, b2) = post(routes, "/v1/chat/completions", chat(
          "max_tokens" -> 1,
          "lens" -> ujson.Obj("layers" -> "1-2", "positions" -> "last", "top" -> 2),
        ))
        assertEquals(s2, 200, b2.render())
        val lastContent = b2("choices")(0)("lens")("content").arr
        assertEquals(lastContent.length, 1)
        assertEquals(lastContent.head("position").num.toInt, b2("usage")("prompt_tokens").num.toInt - 1)
        assertEquals(lastContent.head("layers").arr.map(_("layer").num.toInt).toSeq, Seq(1, 2))

        val (s3, b3) = post(routes, "/v1/chat/completions", chat("max_tokens" -> 1, "lens" -> ujson.Obj("layers" -> 1, "positions" -> "last:3")))
        assertEquals(s3, 200, b3.render())
        val end = b3("usage")("prompt_tokens").num.toInt
        assertEquals(b3("choices")(0)("lens")("content").arr.map(_("position").num.toInt).toSeq, end - 3 until end)
      }
    }
  }

  test("a numeric lens position asks for that position alone") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (_, routes) =>
        val (status, body) = post(routes, "/v1/chat/completions", chat(
          "max_tokens" -> 1,
          "lens" -> ujson.Obj("layers" -> 1, "positions" -> 3, "top" -> 2),
        ))
        assertEquals(status, 200, body.render())
        val content = body("choices")(0)("lens")("content").arr
        assertEquals(content.length, 1)
        assertEquals(content.head("position").num.toInt, 3)
      }
    }
  }

  test("mask_punctuation hides punctuation, whitespace and special tokens while keeping unmasked logprobs") {
    val vocab = 40
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = vocab, trained = 128) { base =>
      val tokens = IndexedSeq("<eos>") ++ ('a' to 'z').map(_.toString) ++
        IndexedSeq(".", ",", "!", "?", ":", ";", "Ġ", "Ċ", "Paris", "France", "Rome", "Berlin", "2026")
      assertEquals(tokens.length, vocab)
      val tokenTypes = IndexedSeq(3) ++ Seq.fill(vocab - 1)(1)
      val meta = base.metadata.toSeq.map((k, v) => k -> MadeUpGguf.meta(v)).filterNot((k, _) => k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.token_type") ++ Seq(
        "tokenizer.ggml.tokens" -> MadeUpGguf.Meta.Strings(tokens),
        "tokenizer.ggml.token_type" -> MadeUpGguf.Meta.Ints(tokenTypes),
      )
      // Scale word rows down and put +/-10 basis vectors on punctuation/whitespace rows 27..34
      // so half of the punctuation/whitespace rows are guaranteed to dominate unmasked top-5.
      val dim = base.tensor("token_embd.weight").cols
      val tensors = base.tensors.values.toSeq.flatMap { t =>
        if t.name == "output.weight" then
          val values = Dequant.all(t).map(_ * 0.05f)
          for (row, idx) <- (27 to 34).zipWithIndex do
            for c <- 0 until dim do values(row * dim + c) = 0f
            values(row * dim + (idx / 2) % dim) = if idx % 2 == 0 then 10f else -10f
          Seq(MadeUpGguf.Tensor(t.name, t.shape.toSeq, f32 = values.toSeq))
        else ExpertFixture.stored(t)
      }
      MadeUpGguf.withFile(meta, tensors) { file =>
        withRoutes(file.path.toString) { (engine, routes) =>
          val promptMsg = ujson.Obj("role" -> "user", "content" -> "abc")
          def ask(mask: Boolean) = post(routes, "/v1/chat/completions", ujson.Obj(
            "model" -> "test",
            "messages" -> ujson.Arr(promptMsg),
            "max_tokens" -> 1,
            "temperature" -> 0,
            "lens" -> ujson.Obj("layers" -> ujson.Arr(engine.config.layers - 1), "positions" -> "last", "top" -> 5, "mask_punctuation" -> mask),
          ))
          val (sRaw, bRaw) = ask(mask = false)
          assertEquals(sRaw, 200, bRaw.render())
          val rawTop = bRaw("choices")(0)("lens")("content")(0)("layers")(0)("top_logprobs").arr
          assert(rawTop.exists(t => !t("token").str.exists(_.isLetterOrDigit)), rawTop.render())

          val (sMasked, bMasked) = ask(mask = true)
          assertEquals(sMasked, 200, bMasked.render())
          val maskedTop = bMasked("choices")(0)("lens")("content")(0)("layers")(0)("top_logprobs").arr
          assertEquals(maskedTop.length, 5)
          val askWords = scallama.model.LensAsk(maskPunctuation = true, watch = Seq(".", ",", "!"))
          val masked = engine.lens(scallama.Prompt.Raw("abc"), askWords).fold(r => fail(r.message), identity)
          assertEquals(masked.cells.last.outputRank, Some(1))
          assert(masked.watch.get.findings.forall(f => f.best.isEmpty && f.hits.isEmpty))
          assert(bMasked("choices")(0)("lens")("mask_punctuation").bool)
          for entry <- maskedTop do
            val tok = entry("token").str
            assert(tok.exists(_.isLetterOrDigit) && !tok.startsWith("<"), tok)

          // Unmasked full-vocab logprobs must match the model's exact distribution for the same tokens.
          val (sFull, bFull) = post(routes, "/v1/chat/completions", ujson.Obj(
            "model" -> "test",
            "messages" -> ujson.Arr(promptMsg),
            "max_tokens" -> 1,
            "temperature" -> 0,
            "logprobs" -> true,
            "top_logprobs" -> 20,
          ))
          assertEquals(sFull, 200, bFull.render())
          val fullByToken = bFull("choices")(0)("logprobs")("content")(0)("top_logprobs").arr
            .map(e => e("token").str -> e("logprob").num).toMap
          assert(maskedTop.exists(e => fullByToken.contains(e("token").str)), clues(maskedTop.render(), fullByToken))
          for entry <- maskedTop if fullByToken.contains(entry("token").str) do
            assertEqualsDouble(entry("logprob").num, fullByToken(entry("token").str), 1e-12)
        }
      }
    }
  }

  test("invalid lens options, oversized requests and unsupported models are refused with 400") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (engine, routes) =>
        val bad = Seq(
          "/v1/completions" -> ujson.Obj("model" -> "test", "prompt" -> "rainy", "max_tokens" -> 1, "lens" -> ujson.Bool(false)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Str("all")),
          "/v1/chat/completions" -> chat("stream" -> true, "lens" -> ujson.Obj("unknown" -> 1)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("unknown" -> 1)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("top" -> 0)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("top" -> 21)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("layers" -> ujson.Arr())),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("layers" -> ujson.Arr(0, 0))),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("layers" -> ujson.Arr(engine.config.layers))),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("layers" -> "every:0")),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("positions" -> ujson.Arr())),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("positions" -> ujson.Arr(1, 1))),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("positions" -> 999)),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("positions" -> "last:0")),
          "/v1/chat/completions" -> chat("lens" -> ujson.Obj("mask_punctuation" -> "yes")),
          "/v1/chat/completions" -> chat("stream" -> true, "lens" -> ujson.Obj("positions" -> 999)),
          "/v1/completions" -> ujson.Obj("model" -> "test", "prompt" -> "rainy", "stream" -> true, "lens" -> ujson.Obj("layers" -> ujson.Arr(engine.config.layers))),
        )
        for (path, payload) <- bad do
          val (status, body) = post(routes, path, payload)
          assertEquals(status, 400, clues(path, payload.render(), body.render()))
      }
    }

    // An embedding model refuses lens with a one-sentence unsupported error, streamed or whole.
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, pooling = Some(3), trained = 128) { file =>
      withRoutes(file.path.toString) { (_, routes) =>
        for stream <- Seq(false, true) do
          val (status, body) = post(routes, "/v1/chat/completions", chat("stream" -> stream, "lens" -> ujson.Obj()))
          assertEquals(status, 400, body.render())
          assert(body("error")("message").str.contains("vectors"), body.render())
      }
    }
  }

  test("/v1/completions supports lens for prompt and generated positions and omits it when unasked") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (engine, routes) =>
        val lastLayer = engine.config.layers - 1
        val (s1, b1) = post(routes, "/v1/completions", ujson.Obj(
          "model" -> "test",
          "prompt" -> "rainy",
          "max_tokens" -> 3,
          "temperature" -> 0,
          "lens" -> ujson.Obj("layers" -> ujson.Arr(0, lastLayer), "positions" -> "generated", "top" -> 4),
        ))
        assertEquals(s1, 200, b1.render())
        val choice1 = b1("choices")(0)
        assert(choice1.obj.contains("text"))
        val content1 = choice1("lens")("content").arr
        assertEquals(content1.length, b1("usage")("completion_tokens").num.toInt)
        assert(content1.nonEmpty)
        val promptTokens = b1("usage")("prompt_tokens").num.toInt
        for (entry, j) <- content1.zipWithIndex do
          assertEquals(entry("position").num.toInt, promptTokens + j)
          assertEquals(entry("layers").arr.map(_("layer").num.toInt).toSeq, Seq(0, lastLayer))
          for layer <- entry("layers").arr do assertEquals(layer("top_logprobs").arr.length, 4)

        val (s2, b2) = post(routes, "/v1/completions", ujson.Obj(
          "model" -> "test",
          "prompt" -> "rainy",
          "max_tokens" -> 1,
          "temperature" -> 0,
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "all", "top" -> 2),
        ))
        assertEquals(s2, 200, b2.render())
        val content2 = b2("choices")(0)("lens")("content").arr
        assertEquals(content2.length, promptTokens)
        assertEquals(content2.map(_("position").num.toInt).toSeq, 0 until promptTokens)

        val (sPlain, bPlain) = post(routes, "/v1/completions", ujson.Obj(
          "model" -> "test", "prompt" -> "rainy", "max_tokens" -> 2, "temperature" -> 0,
        ))
        assertEquals(sPlain, 200, bPlain.render())
        assert(!bPlain("choices")(0).obj.contains("lens"))
      }
    }
  }

  test("streamed chat and text completions deliver the lens with the tokens and at the finish before usage and [DONE]") {
    Qwen4File { file =>
      withRoutes(file.path.toString) { (engine, routes) =>
        val lensSpec = ujson.Obj("layers" -> "every:2", "positions" -> "generated", "top" -> 4)

        def live(chunks: Seq[ujson.Value], whole: ujson.Value): Unit =
          val choices = chunks.map(_("choices")(0))
          val rows = choices.flatMap(_.obj.get("lens")).flatMap(_("content").arr)
          assertEquals(rows.toVector, whole("choices")(0)("lens")("content").arr.toVector)
          for part <- choices; lens <- part.obj.get("lens") do
            val sent = part.obj.get("text").orElse(part.obj.get("delta").flatMap { delta =>
              delta.obj.get("content").orElse(delta.obj.get("reasoning_content"))
            })
            assertEquals(sent.map(_.str), Some(lens("content").arr.map(_("token").str).mkString))

        // Chat completion: whole vs streamed (with include_usage).
        val (sWhole, bWhole) = post(routes, "/v1/chat/completions", chat("lens" -> lensSpec))
        assertEquals(sWhole, 200, bWhole.render())
        val (sStream, rawChat) = postRaw(routes, "/v1/chat/completions", chat(
          "stream" -> true,
          "stream_options" -> ujson.Obj("include_usage" -> true),
          "lens" -> lensSpec,
        ))
        assertEquals(sStream, 200, rawChat)
        val lines = sseData(rawChat)
        assertEquals(lines.last, "[DONE]")
        val chunks = lines.dropRight(1).map(ujson.read(_))
        val usageChunk = chunks.last
        assert(usageChunk.obj.contains("usage") && usageChunk("choices").arr.isEmpty, usageChunk.render())
        val finishChunk = chunks(chunks.length - 2)
        assert(!finishChunk("choices")(0)("finish_reason").isNull, finishChunk.render())
        assertEquals(finishChunk("choices")(0)("lens"), bWhole("choices")(0)("lens"))
        live(chunks.dropRight(2), bWhole)
        val streamedText = chunks.dropRight(1).flatMap(_("choices")(0)("delta").obj.get("content")).map(_.str).mkString
        assertEquals(streamedText, bWhole("choices")(0)("message")("content").str)

        // Plain /v1/completions: whole vs streamed.
        val reqText = ujson.Obj("model" -> "test", "prompt" -> "rainy", "max_tokens" -> 3, "temperature" -> 0, "lens" -> lensSpec)
        val (sWholeT, bWholeT) = post(routes, "/v1/completions", reqText)
        assertEquals(sWholeT, 200, bWholeT.render())
        val (sStreamT, rawText) = postRaw(routes, "/v1/completions", ujson.Obj.from(reqText.value.toSeq :+ ("stream" -> ujson.True)))
        assertEquals(sStreamT, 200, rawText)
        val textLines = sseData(rawText)
        assertEquals(textLines.last, "[DONE]")
        val textChunks = textLines.dropRight(1).map(ujson.read(_))
        val textFinish = textChunks.last
        assert(!textFinish("choices")(0)("finish_reason").isNull, textFinish.render())
        assertEquals(textFinish("choices")(0)("lens"), bWholeT("choices")(0)("lens"))
        live(textChunks.dropRight(1), bWholeT)
        val joinedText = textChunks.map(_("choices")(0)("text").str).mkString
        assertEquals(joinedText, bWholeT("choices")(0)("text").str)

        // Streamed chat without lens carries no lens field on any chunk.
        val (sPlainS, rawPlain) = postRaw(routes, "/v1/chat/completions", chat("stream" -> true))
        assertEquals(sPlainS, 200, rawPlain)
        val plainChunks = sseData(rawPlain).dropRight(1).map(ujson.read(_))
        assert(plainChunks.forall(!_("choices")(0).obj.contains("lens")))
      }
    }
  }

  test("a lens over more than an answer may wait for is refused with a clear error, whole and streamed") {
    SlidingWindowFixture.modelFile(41, everywhere = true, assistant = true, vocabulary = 26, trained = 512) { file =>
      withRoutes(file.path.toString, context = 512) { (engine, routes) =>
        def ask(positions: Int, stream: Boolean) = post(routes, "/v1/completions", ujson.Obj(
          "model" -> "test",
          "prompt" -> "a" * positions,
          "max_tokens" -> 1,
          "stream" -> stream,
          "lens" -> ujson.Obj("layers" -> "all", "positions" -> "all", "top" -> 1),
        ))
        // The states of the last layer are projected one at a time, those of the others 32 at a time.
        val others = engine.config.layers - 1
        val fits   = (1 to 256).takeWhile(n => n + others * Math.ceilDiv(n, 32) <= 256).last
        for stream <- Seq(false, true) do
          val (status, body) = ask(fits + 1, stream)
          assertEquals(status, 400, clues(stream, body.render()))
          val said = body("error")("message").str
          assert(said.contains(s"${engine.config.layers} layers and ${fits + 1} positions") && said.contains("256"), said)
        val (status, body) = ask(fits, stream = false)
        assertEquals(status, 200, body.render())
        assertEquals(body("choices")(0)("lens")("content").arr.length, fits)
      }
    }
  }

  test("a reading too large for the response memory is refused before the answer, and after it where only the answer shows its size") {
    Qwen4File { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        val tight = engine.servingLimits.copy(handoverBytes = 4 * 1024L, handoverEntries = 8, responseBytes = 32 * 1024L)
        val routes = OpenAiRoutes(engine, None, HttpIngress(tight), WorkQueue(tight))
        def lens(positions: String) = ujson.Obj("layers" -> "all", "positions" -> positions, "top" -> 20)
        for stream <- Seq(false, true) do
          val (status, body) = post(routes, "/v1/chat/completions", chat("stream" -> stream, "lens" -> lens("all")))
          assertEquals(status, 413, clues(stream, body.render()))

        val (status, raw) = postRaw(routes, "/v1/chat/completions", chat("stream" -> true, "lens" -> lens("generated")))
        assertEquals(status, 200, raw)
        val lines = sseData(raw)
        assert(!lines.contains("[DONE]"), raw)
        assertEquals(ujson.read(lines.last)("error")("code").str, "response_too_large")
      }
    }
  }

  test("filtered topLogProbs matches brute-force filtering on ties, NaNs and punctuation-heavy distributions") {
    import scallama.LensCommand
    import scallama.sampling.Sampler

    assert(!LensCommand.isWordLike(""))
    assert(!LensCommand.isWordLike("   "))
    assert(!LensCommand.isWordLike("..."))
    assert(!LensCommand.isWordLike(" ,! "))
    assert(!LensCommand.isWordLike("#"))
    assert(!LensCommand.isWordLike("*"))
    assert(!LensCommand.isWordLike("。"))
    assert(!LensCommand.isWordLike("—"))
    assert(LensCommand.isWordLike(" Paris"))
    assert(LensCommand.isWordLike("2026"))
    assert(LensCommand.isWordLike("a"))
    assert(LensCommand.isWordLike("😀"))
    assert(LensCommand.isWordLike("𠀀"))
    // A part of a character, as a token of a rare letter has it.
    assert(LensCommand.isWordLike(String(Array[Byte](0x20, 0xe4.toByte, 0xb8.toByte), UTF_8)))

    // 200 tokens: first 150 have high scores and are masked out (triggers the fallback scan).
    val logits = Array.tabulate(200) { i =>
      if i < 150 then 10f - i * 0.01f
      else if i == 155 then Float.NaN
      else if i == 160 || i == 161 then 2.5f // exact tie: smaller index 160 must precede 161
      else 1.0f + (i - 150) * 0.02f
    }
    val keep: Int => Boolean = _ >= 150
    val actual = Sampler.topLogProbs(logits, 5, keep)
    val unmasked = Sampler.topLogProbs(logits, logits.length).toMap
    val brute = logits.indices.filter(keep).sortWith { (a, b) =>
      val (va, vb) = (logits(a), logits(b))
      if va.isNaN && vb.isNaN then a < b
      else if va.isNaN then false
      else if vb.isNaN then true
      else if va != vb then va > vb
      else a < b
    }.take(5).map(i => i -> unmasked(i))
    assertEquals(actual.map(_._1), brute.map(_._1))
    for ((_, a), (_, b)) <- actual.zip(brute) do assertEqualsDouble(a, b, 1e-12)
    assertEquals(actual.take(2).map(_._1), Seq(160, 161))
    // All-masked vocabulary returns empty cleanly.
    assertEquals(Sampler.topLogProbs(logits, 5, _ => false), Nil)
  }

  test("mask_punctuation keeps partial UTF-8 tokens for Chinese, Japanese and emoji, and whole emoji") {
    import scallama.LensCommand

    // GPT-2 byte-level encoding matching Tokenizer.byteToChar so raw multi-byte fragments survive GGUF loading.
    def gpt2(bytes: Array[Byte]): String =
      def printable(b: Int) = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)
      val others = (0 until 256).filterNot(printable)
      String(bytes.map(b => { val u = b & 0xff; if printable(u) then u.toChar else (256 + others.indexOf(u)).toChar }))

    val cjkBytes    = "中".getBytes(UTF_8)    // E4 B8 AD
    val kanaBytes   = "あ".getBytes(UTF_8)    // E3 81 82
    val emojiBytes  = "😀".getBytes(UTF_8)    // F0 9F 98 80
    val extBBytes   = "𠀀".getBytes(UTF_8)    // F0 A0 80 80 (supplementary plane letter U+20000)
    val cjkPeriod   = "。".getBytes(UTF_8)    // E3 80 82 (complete CJK punctuation)
    val emDash      = "—".getBytes(UTF_8)    // E2 80 94 (complete dash punctuation)

    val entries: IndexedSeq[(String, Array[Byte], Boolean)] = IndexedSeq(
      "eos"        -> "<eos>".getBytes(UTF_8)      -> false, // id 0 (special)
      "a"          -> "a".getBytes(UTF_8)          -> true,
      "b"          -> "b".getBytes(UTF_8)          -> true,
      "c"          -> "c".getBytes(UTF_8)          -> true,
      "cjk-hi"     -> cjkBytes.take(2)             -> true,  // [E4, B8]: first bytes of 中
      "cjk-lo"     -> cjkBytes.drop(2)             -> true,  // [AD]: trailing byte of 中
      "kana-hi"    -> kanaBytes.take(2)            -> true,  // [E3, 81]: first bytes of あ
      "kana-lo"    -> kanaBytes.drop(2)            -> true,  // [82]: trailing byte of あ
      "emoji-hi"   -> emojiBytes.take(2)           -> true,  // [F0, 9F]: first bytes of 😀
      "emoji-lo"   -> emojiBytes.drop(2)           -> true,  // [98, 80]: trailing bytes of 😀
      "emoji-full" -> emojiBytes                   -> true,  // whole 😀
      "extb-full"  -> extBBytes                    -> true,  // whole U+20000
      "cjk-full"   -> cjkBytes                     -> true,  // whole 中
      "cjk-punct"  -> cjkPeriod                    -> false, // complete 。
      "em-dash"    -> emDash                       -> false, // complete —
      "dot"        -> ".".getBytes(UTF_8)          -> false,
      "space"      -> " ".getBytes(UTF_8)          -> false,
      "ctrl"       -> Array[Byte](0x01)            -> false,
    ).map { case ((label, raw), keep) => (label, raw, keep) }

    val vocab = entries.length
    val tokens = entries.zipWithIndex.map { case ((_, raw, _), i) => if i == 0 then "<eos>" else gpt2(raw) }
    val tokenTypes = IndexedSeq(3) ++ Seq.fill(vocab - 1)(1)

    SlidingWindowFixture.modelFile(37, everywhere = true, assistant = true, vocabulary = vocab, trained = 128) { base =>
      val meta = base.metadata.toSeq.map((k, v) => k -> MadeUpGguf.meta(v))
        .filterNot((k, _) => k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.token_type") ++ Seq(
        "tokenizer.ggml.tokens" -> MadeUpGguf.Meta.Strings(tokens),
        "tokenizer.ggml.token_type" -> MadeUpGguf.Meta.Ints(tokenTypes),
      )
      // Make partial Chinese/Japanese/emoji tokens and whole emoji outrank plain ASCII letters in the output layer,
      // while punctuation rows also have high weights so masking must filter punctuation without dropping fragments.
      val dim = base.tensor("token_embd.weight").cols
      val boosted = Set(4, 5, 6, 8, 9, 10, 13, 14, 15) // fragments + emoji + punctuation
      val tensors = base.tensors.values.toSeq.flatMap { t =>
        if t.name == "output.weight" then
          val values = Dequant.all(t).map(_ * 0.01f)
          for row <- boosted do
            for c <- 0 until dim do values(row * dim + c) = if c == 0 then 5f else 0f
          Seq(MadeUpGguf.Tensor(t.name, t.shape.toSeq, f32 = values.toSeq))
        else ExpertFixture.stored(t)
      }
      MadeUpGguf.withFile(meta, tensors) { file =>
        withRoutes(file.path.toString) { (engine, routes) =>
          val filter = LensCommand.wordFilter(engine.tokenizer)
          for ((label, _, expected), id) <- entries.zipWithIndex do
            assertEquals(filter(id), expected, clues(label, id))

          val (status, body) = post(routes, "/v1/chat/completions", ujson.Obj(
            "model" -> "test",
            "messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> "abc")),
            "max_tokens" -> 1,
            "temperature" -> 0,
            "lens" -> ujson.Obj("layers" -> ujson.Arr(engine.config.layers - 1), "positions" -> "last", "top" -> 6, "mask_punctuation" -> true),
          ))
          assertEquals(status, 200, body.render())
          val topBytes = body("choices")(0)("lens")("content")(0)("layers")(0)("top_logprobs").arr
            .map(e => e("bytes").arr.map(_.num.toInt).toVector).toSet
          val forbidden = Set(cjkPeriod, emDash, ".".getBytes(UTF_8)).map(_.map(_ & 0xff).toVector)
          assert(topBytes.intersect(forbidden).isEmpty, clues(topBytes, forbidden))
          val wantedFragments = Set(cjkBytes.take(2), cjkBytes.drop(2), kanaBytes.take(2), emojiBytes.take(2), emojiBytes.drop(2), emojiBytes)
            .map(_.map(_ & 0xff).toVector)
          assert(topBytes.intersect(wantedFragments).nonEmpty, clues(topBytes, wantedFragments))
        }
      }
    }
  }
