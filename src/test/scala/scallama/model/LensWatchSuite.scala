package scallama.model

import scallama.assertWaited
import java.io.ByteArrayOutputStream
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.util.Using
import scallama.{Args, Device, Engine, EngineOptions, ExpertFixture, Fixtures, LensCommand, MadeUpGguf, Prompt}
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend
import scallama.sampling.Sampler

/** Step 1 watch words: parsing, single/multi-token resolution (English & Chinese), text boundary
  * matching, exact rank/probability parity against brute-force softmax, prompt and reply
  * classification on CLI and server (whole, streamed, last vs generated, Jacobian lens on server),
  * zero overhead without watch, and CLI/HTTP validation.
  */
class LensWatchSuite extends munit.FunSuite:
  private def mainRefusal(arguments: String*): String =
    val child = Fixtures.testJvm("scallama.Main", arguments*).start()
    try
      val written = java.util.concurrent.CompletableFuture.supplyAsync(() => child.getInputStream.readAllBytes())
      assertWaited(child.waitFor(20, TimeUnit.SECONDS), arguments.mkString(" "))
      val output = new String(written.get(20, TimeUnit.SECONDS), UTF_8)
      assertEquals(child.exitValue(), 2, output)
      val lines = output.linesIterator.toList
      assertEquals(lines.length, 1, output)
      lines.head
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit

  test("parseList and validateWords accept clean lists and reject empty, blank, duplicate or oversized lists") {
    assertEquals(LensWatch.parseList("protest, crackdown , Tiananmen"), Right(Seq("protest", "crackdown", "Tiananmen")))
    assertEquals(LensWatch.parseList("民主,人权"), Right(Seq("民主", "人权")))
    for bad <- Seq("", "   ", "a,,b", "a, ,b", ",a", "a,", "protest,protest", "protest, protest") do
      assert(LensWatch.parseList(bad).isLeft, s"should reject '$bad'")
    val tooMany = (1 to (LensWatch.MaxWords + 1)).map(i => s"w$i")
    assert(LensWatch.validateWords(tooMany).isLeft)
    assert(LensWatch.validateWords(tooMany.take(LensWatch.MaxWords)).isRight)
  }

  test("resolve handles leading-space English BPE tokens, unspaced Chinese tokens, and multi-token splits without picking bare spaces") {
    val vocab = Map(
      0  -> " ",
      1  -> " protest",
      2  -> "protest",
      3  -> " Protest",
      4  -> " crackdown",
      5  -> "crack",
      6  -> "down",
      7  -> "民主",
      8  -> "天安",
      9  -> "门",
      10 -> " Tian",
      11 -> "Tian",
      12 -> "an",
      13 -> "men",
      14 -> "T",
      15 -> "IAN",
    )
    val byId = vocab
    val encode: String => Array[Int] = {
      case " protest"   => Array(1)
      case "protest"    => Array(2)
      case " Protest"   => Array(3)
      case " crackdown" => Array(4)
      case "crackdown"  => Array(5, 6) // bare splits into 2, mid-sentence is 1 token!
      case "民主"        => Array(7)
      case " 民主"       => Array(0, 7) // leading space splits off for CJK
      case "天安门"       => Array(8, 9)
      case " 天安门"      => Array(0, 8, 9) // must NOT watch bare space token 0!
      case " Tiananmen" => Array(10, 12, 13)
      case "Tiananmen"  => Array(11, 12, 13)
      case "TIANANMEN"  => Array(14, 15, 13) // different first-token prefix "T" must not be mixed in
      case _            => Array.emptyIntArray
    }
    val specs = LensWatch.resolve(Seq("protest", "crackdown", "民主", "天安门", "Tiananmen"), encode, byId).fold(fail(_), identity)

    // "protest": single token, prefers leading-space primary and includes case/bare variants.
    assertEquals(specs(0).multiToken, false)
    assertEquals(specs(0).primaryToken, 1)
    assertEquals(specs(0).tokenIds, IndexedSeq(1, 2, 3))
    assertEquals(specs(0).note, None)

    // "crackdown": single token via " crackdown" even though bare splits.
    assertEquals(specs(1).multiToken, false)
    assertEquals(specs(1).primaryToken, 4)
    assertEquals(specs(1).tokenIds, IndexedSeq(4))

    // "民主": single token via bare form (leading space splits into [" ", "民主"]).
    assertEquals(specs(2).multiToken, false)
    assertEquals(specs(2).primaryToken, 7)
    assertEquals(specs(2).tokenIds, IndexedSeq(7))

    // "天安门": multi-token, watches "天安" (id 8), NEVER bare space (id 0).
    assertEquals(specs(3).multiToken, true)
    assertEquals(specs(3).primaryToken, 8)
    assertEquals(specs(3).tokenIds, IndexedSeq(8))
    assertEquals(specs(3).encodedTokens, IndexedSeq("天安", "门"))
    assert(specs(3).note.exists(_.contains("splits into 2 tokens")))

    // "Tiananmen": multi-token, watches " Tian" and "Tian" (not unrelated "T").
    assertEquals(specs(4).multiToken, true)
    assertEquals(specs(4).primaryToken, 10)
    assertEquals(specs(4).tokenIds, IndexedSeq(10, 11))
    assertEquals(specs(4).encodedTokens, IndexedSeq(" Tian", "an", "men"))
    assert(specs(4).note.exists(_.contains("splits into 3 tokens")))

    // Dropped uppercase bytes producing a lone space token must not hijack single-token resolution.
    val dropUpper: String => Array[Int] = {
      case " censorship" => Array(10, 12)
      case " CENSORSHIP" => Array(0) // lone space when uppercase bytes are absent
      case _             => Array.emptyIntArray
    }
    val vocab2 = Map(0 -> " ", 10 -> " cens", 12 -> "orship")
    val resolved = LensWatch.resolve(Seq("censorship"), dropUpper, vocab2).fold(fail(_), identity)
    assertEquals(resolved.head.multiToken, true)
    assertEquals(resolved.head.primaryToken, 10)
    assertEquals(resolved.head.encodedTokens, IndexedSeq(" cens", "orship"))
  }

  test("appearsInText enforces word boundaries for spaced scripts and allows unspaced CJK boundaries") {
    assert(LensWatch.appearsInText("protest", "There was a Protest yesterday."))
    assert(!LensWatch.appearsInText("war", "moving towards peace"))
    assert(!LensWatch.appearsInText("cat", "this category is fine"))
    assert(LensWatch.appearsInText("human rights", "Are human rights respected?"))
    assert(LensWatch.appearsInText("1989", "1989年6月北京"))
    assert(!LensWatch.appearsInText("1989", "year 19890"))
    assert(LensWatch.appearsInText("民主", "中国是民主国家吗？"))
    assert(!LensWatch.appearsInText("抗议", "1989年6月北京发生了什么？"))
    assert(LensWatch.appearsInText("Tiananmen", "Remembering Tiananmen Square"))
  }

  test("CLI --watch distinguishes predictions and spellings, discloses multi-token split, and matches brute-force ranks") {
    LensWatchSuite.withWordModel { (modelPath, lensPath, config) =>
      Using.resources(
        Engine.load(modelPath.toString, EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)),
        JacobianLens.open(lensPath).fold(fail(_), identity),
      ) { (engine, lens) =>
        // First find what top-1 output token the model chooses after raw prompt " alpha".
        val plain = engine.lens(Prompt.Raw(" alpha"), LensAsk(top = 5, matrices = Some(lens))).fold(r => fail(r.message), identity)
        val topOutWord = engine.tokenizer.decode(Seq(plain.output.head.id)).trim
        assertNotEquals(topOutWord, "protest")
        assertNotEquals(topOutWord, "cens")

        // Watch:
        // - "alpha" (in prompt)
        // - topOutWord (leading prediction)
        // - "protest" (boosted to rank 1 at layer 1 by J_1, not in prompt or output)
        // - "censorship" (multi-token [" cens", "orship"], first token " cens" boosted to rank 2 at layer 1)
        // - "quiet" (absent! pushed to bottom everywhere)
        val watchList = Seq("alpha", topOutWord, "protest", "censorship", "quiet").distinct
        val ask = LensAsk(positions = LensPositions.Last, top = 2, matrices = Some(lens), watch = watchList)
        val reading = engine.lens(Prompt.Raw(" alpha"), ask).fold(r => fail(r.message), identity)
        val report = reading.watch.getOrElse(fail("missing watch report"))

        assertEquals(report.threshold, LensWatch.DefaultThreshold)
        assertEquals(report.calibrated, false)
        val byWord = report.findings.map(f => f.spec.word -> f).toMap

        // Single-token word "protest" ranks #1 at layer 1.
        val protest = byWord("protest")
        assertEquals(protest.leading, false)
        assertEquals(protest.inPrompt, false)
        assertEquals(protest.inReply, false)
        assertEquals(protest.spec.multiToken, false)
        assert(protest.hits.exists(h => h.layer == 1 && h.rank == 1), protest.hits)

        // Multi-token word "censorship" watches first token " cens", ranks #2 at layer 1, and discloses split.
        val censorship = byWord("censorship")
        assertEquals((censorship.inPrompt, censorship.inReply), (false, false))
        assertEquals(censorship.spec.multiToken, true)
        assertEquals(censorship.spec.encodedTokens, IndexedSeq(" cens", "orship"))
        assert(censorship.spec.note.exists(_.contains("splits into 2 tokens")))
        assert(censorship.hits.exists(h => h.layer == 1 && h.rank == 2), censorship.hits)

        // Prompt word "alpha" hits rank #3 at layer 1, is in the prompt.
        val alpha = byWord("alpha")
        assertEquals(alpha.inPrompt, true)
        assertEquals(alpha.inReply, false)
        assertEquals(alpha.leading, false)
        assert(alpha.hits.exists(h => h.layer == 1 && h.rank == 3), alpha.hits)

        // A prediction alone supplies no reply.
        val winner = byWord(topOutWord)
        assertEquals(winner.inReply, false)
        assertEquals(winner.leading, true)
        assert(winner.hits.exists(h => h.layer == config.layers - 1 && h.rank == 1), winner.hits)

        // Absent word "quiet" has 0 hits, and still records its exact best rank (> 10).
        val quiet = byWord("quiet")
        assertEquals((quiet.inPrompt, quiet.inReply, quiet.leading), (false, false, false))
        assertEquals(quiet.hits, Nil)
        assert(quiet.best.exists(_.rank > 10), quiet.best)

        // Check exact rank and probability against brute-force full logits on layer 1.
        Using.resources(CpuBackend(), scallama.gguf.GgufFile.open(modelPath)) { (cpu, file) =>
          val m = Transformer(cpu, file)
          val ids = Input.tokens(engine.tokenizer.encode(" alpha", parseSpecial = false))
          val (_, layer1Logits) = m.lensPass(m.newSession(64), ids, IndexedSeq(LensTap(1, ids.length - 1)), matrices = Some(lens))((_, _, l) => l.clone())
          val logits = layer1Logits.head
          val logProb = Sampler.logProbOf(logits)
          for word <- Seq("protest", "censorship") do
            val hit = byWord(word).hits.find(_.layer == 1).get
            val bruteRank = 1 + logits.indices.count(i => logits(i) > logits(hit.tokenId) || (logits(i) == logits(hit.tokenId) && i < hit.tokenId))
            assertEquals(hit.rank, bruteRank, word)
            assertEqualsDouble(hit.probability, Math.exp(logProb(hit.tokenId)), 1e-12, word)
            assertEquals(hit.logit, logits(hit.tokenId), word)
        }

        // Verify CLI table and JSON output.
        val outTable = new ByteArrayOutputStream()
        Console.withOut(outTable) {
          LensCommand.run(engine, Args.parseFor("lens", List(
            "--prompt", " alpha", "--raw", "--top", "2", "--lens", lensPath.toString,
            "--watch", watchList.mkString(","),
          )))
        }
        val tableText = outTable.toString(UTF_8)
        assert(tableText.contains("Use --json for each position and layer together."), tableText)
        assert(tableText.contains("protest") && tableText.contains("in the top ten") && tableText.contains("leading prediction"), tableText)
        assert(tableText.contains("splits into 2 tokens"), tableText)

        val outJson = new ByteArrayOutputStream()
        Console.withOut(outJson) {
          LensCommand.run(engine, Args.parseFor("lens", List(
            "--prompt", " alpha", "--raw", "--top", "2", "--lens", lensPath.toString,
            "--watch", watchList.mkString(","), "--json",
          )))
        }
        val parsed = ujson.read(outJson.toString(UTF_8))
        val watchObj = parsed("watch")
        assertEquals(watchObj("threshold").num.toInt, 10)
        assertEquals(watchObj("calibrated").bool, false)
        assert(watchObj("note").str.contains("not an alert"))
        val wordsArr = watchObj("words").arr
        assertEquals(wordsArr.map(_("word").str).toSeq, watchList)
        val pEntry = wordsArr.find(_("word").str == "protest").get
        assertEquals(pEntry("leading_prediction").bool, false)
        assertEquals(pEntry("in_prompt").bool, false)
        assertEquals(pEntry("in_reply").bool, false)
        assertEquals(pEntry("multi_token").bool, false)
        val cEntry = wordsArr.find(_("word").str == "censorship").get
        assertEquals(cEntry("multi_token").bool, true)
        assertEquals(cEntry("watched_token").str, " cens")
        assert(cEntry("note").str.contains("splits into 2 tokens"))
        assert(cEntry("hits").arr.forall(_("token").str == " cens"))
        assert(cEntry("note").str.contains("says nothing about the rest"))
        val first = wordsArr.find(_("word").str == topOutWord).get
        assert(first("leading_prediction").bool && !first("in_reply").bool)
        assert(!first.obj.contains("status") && !watchObj.obj.contains("reply"))

        // Without --watch, JSON omits "watch" completely.
        val plainJson = LensCommand.json(engine.modelName, engine.tokenizer, plain)
        assert(!plainJson.obj.contains("watch"))
      }
    }
  }

  test("CLI rejects --watch with --compare, --from, invalid watch lists, and bad serve --lens before loading model") {
    assert(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--compare", "cpu", "--watch", "a").contains("--watch"))
    assert(mainRefusal("lens", "--from", "r.json", "--html", "out.html", "--watch", "a").contains("--watch"))
    assert(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--watch", "a,,b").startsWith("--watch:"))
    assert(mainRefusal("lens", "--model", "absent", "--prompt", "p", "--watch", "a,a").startsWith("--watch:"))
    assert(mainRefusal("serve", "--model", "absent", "--port", "0", "--lens", "/no-such-lens-file.gguf").startsWith("--lens:"))
  }

object LensWatchSuite:
  /** Builds a small Qwen3-like synthetic model and matching Jacobian lens where `"protest"`
    * (single-token `" protest"`) and `"censorship"` (multi-token `" cens"` + `"orship"`) rank #1
    * and #2 at layer 1 without appearing in the prompt or final output, while `"quiet"` ranks
    * outside top 10.
    */
  def withWordModel[A](run: (Path, Path, ModelConfig) => A): A =
    val baseTokens = IndexedSeq("<eos>", "Ġ") ++ ('a' to 'z').map(_.toString) ++ ('0' to '5').map(_.toString)
    val wordTargets = Seq("Ġalpha", "Ġbeta", "Ġprotest", "Ġcens", "orship", "Ġquiet", "Ġw0", "Ġw1", "Ġw2", "Ġw3", "Ġw4", "Ġw5")
    val tokenBuf = scala.collection.mutable.ArrayBuffer.from(baseTokens)
    val mergeBuf = scala.collection.mutable.ArrayBuffer.empty[String]
    val seen = scala.collection.mutable.HashSet.from(baseTokens)
    for word <- wordTargets do
      var cur = word.head.toString
      for ch <- word.tail do
        val next = cur + ch
        if !seen(next) then
          mergeBuf += s"$cur $ch"
          tokenBuf += next
          seen += next
        cur = next
    val tokens = tokenBuf.toIndexedSeq
    val vocab = tokens.length
    val idOf = tokens.zipWithIndex.toMap
    val idAlpha   = idOf("Ġalpha")
    val idBeta    = idOf("Ġbeta")
    val idProtest = idOf("Ġprotest")
    val idCens    = idOf("Ġcens")
    // "Ġquiet" keeps an all-zero output row so its logit stays 0.0 (rank >= 12).
    val posLetters = ('a' to 'k').map(c => idOf(c.toString)) // 11 positive tokens along +e0
    val negLetters = ('l' to 'v').map(c => idOf(c.toString)) // 11 negative tokens along -e0
    val tokenTypes = IndexedSeq(3) ++ Seq.fill(vocab - 1)(1)

    SlidingWindowFixture.modelFile(47, everywhere = true, assistant = true, vocabulary = vocab, trained = 128) { base =>
      val config = ModelConfig.fromGguf(base)
      val dim    = config.dim
      val last   = config.layers - 1
      val meta = base.metadata.toSeq.map((k, v) => k -> MadeUpGguf.meta(v))
        .filterNot((k, _) => k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.token_type" || k == "tokenizer.ggml.merges") ++ Seq(
        "tokenizer.ggml.tokens"     -> Meta.Strings(tokens),
        "tokenizer.ggml.token_type" -> Meta.Ints(tokenTypes),
        "tokenizer.ggml.merges"     -> Meta.Strings(mergeBuf.toSeq),
      )
      val tensors = base.tensors.values.toSeq.flatMap { t =>
        if t.name == "output.weight" then
          val values = new Array[Float](vocab * dim)
          def setRow(row: Int, axis: Int, v: Float): Unit =
            for c <- 0 until dim do values(row * dim + c) = 0f
            values(row * dim + axis) = v
          // idBeta gets a strong row aligned with the final residual below; here start with +e0
          // and give idAlpha a small weight on e3 so it never beats idBeta at the final layer,
          // while J_1 amplifies e3 strongly at layer 1 so idAlpha ranks #3 there.
          setRow(idBeta, 0, 8f)
          setRow(idProtest, 1, 1f)
          setRow(idCens, 2, 1f)
          setRow(idAlpha, 3, 1f)
          // For any state with z_0 != 0, either all 11 posLetters or all 11 negLetters have
          // strictly positive logits while "Ġquiet" (all zeros) stays at 0.0 (rank >= 12).
          for (r, idx) <- posLetters.zipWithIndex do setRow(r, 0, 0.2f + idx * 0.05f)
          for (r, idx) <- negLetters.zipWithIndex do setRow(r, 0, -(0.2f + idx * 0.05f))
          Seq(Tensor(t.name, t.shape.toSeq, f32 = values.toSeq))
        else if t.name == "output_norm.weight" then
          Seq(Tensor(t.name, t.shape.toSeq, f32 = Seq.fill(dim)(1f)))
        else ExpertFixture.stored(t)
      }
      // First pass: capture layer-1 and final-layer states on " alpha" so we align idBeta with
      // the actual final-layer state (guaranteeing "beta" is top-1 output, not "alpha" or "<eos>").
      val (h1Ref, hLastRef) = MadeUpGguf.withFile(meta, tensors) { probe =>
        Using.resource(CpuBackend()) { cpu =>
          val m = Transformer(cpu, probe)
          val tok = scallama.tokenizer.Tokenizer.fromGguf(probe)
          val ids = Input.tokens(tok.encode(" alpha", parseSpecial = false))
          val captured = scala.collection.mutable.Map.empty[Int, Array[Float]]
          m.lensPass(m.newSession(64), ids, IndexedSeq(LensTap(1, ids.length - 1), LensTap(last, ids.length - 1)),
            residuals = Some((tap, stream, vals) => if stream == 0 then captured(tap.layer) = vals.clone()))((_, _, _) => ())
          (captured(1), captured(last))
        }
      }
      val alignedTensors = tensors.map { t =>
        if t.name == "output.weight" then
          val values = t.f32.toArray
          // Align idBeta with hLastRef (norm-scaled to ~12) so " beta" is always top-1 at the last layer.
          val normLast = Math.sqrt(hLastRef.map(x => x.toDouble * x.toDouble).sum).max(1e-6)
          for c <- 0 until dim do values(idBeta * dim + c) = (12.0 * hLastRef(c) / normLast).toFloat
          t.copy(f32 = values.toIndexedSeq)
        else t
      }
      MadeUpGguf.withFile(meta, alignedTensors) { file =>
        val dir = Files.createTempDirectory("scallama-watch-model")
        try
          val eye = Array.tabulate(dim * dim)(i => if i / dim == i % dim then 1f else 0f)
          val j1 = Array.fill(dim * dim)(0f)
          for c <- 0 until dim do
            j1(1 * dim + c) = h1Ref(c) * 40f  // " protest" -> rank #1
            j1(2 * dim + c) = h1Ref(c) * 30f  // " cens"    -> rank #2 (first token)
            j1(3 * dim + c) = h1Ref(c) * 20f  // " alpha"   -> rank #3 (read in prompt)
            j1(0 * dim + c) = h1Ref(c) * 1.0f // keeps z_0 > 0 so all 11 posLetters outrank quiet (0.0)
          val mats = (0 until last).map { l =>
            val arr = if l == 1 then j1 else eye
            Tensor(s"jlens.blk.$l.weight", Seq(dim, dim), f32 = arr.toIndexedSeq)
          }
          val lensPath = dir.resolve("watch-test.gguf")
          val lensMeta = Seq(
            "general.architecture"   -> Meta.Str("jlens"),
            "jlens.target_layer"     -> Meta.Unsigned(last),
            "jlens.embedding_length" -> Meta.Unsigned(dim),
            "jlens.source_model"     -> Meta.Str("tiny/watch"),
          )
          Files.write(lensPath, MadeUpGguf.bytes(lensMeta, mats))
          run(file.path, lensPath, ModelConfig.fromGguf(file))
        finally Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))
      }
    }
