package scallama.sampling

import scallama.{MadeUpGguf, TokenLogProb}
import scallama.tokenizer.Tokenizer

class TokenLogProbSuite extends munit.FunSuite:
  private def logSoftmax(logits: Array[Float]): Array[Double] =
    val max  = logits.max.toDouble
    val logZ = max + Math.log(logits.foldLeft(0.0)((s, v) => s + Math.exp(v - max)))
    logits.map(v => v - logZ)

  test("tokenLogProb matches log softmax and returns top alternatives") {
    val logits = Array(1.0f, -2.0f, 0.5f, 3.0f, -1.0f)
    val expected = logSoftmax(logits)
    val (logProb, top) = Sampler.tokenLogProb(logits, chosen = 2, k = 3)
    assertEqualsDouble(logProb, expected(2), 1e-6)
    assertEquals(top.length, 3)
    top.zipWithIndex.foreach { case ((token, lp), i) =>
      assertEqualsDouble(lp, expected(token), 1e-6)
      if i > 0 then assert(top(i - 1)._2 >= lp)
    }
    val byLogProb = expected.zipWithIndex.sortBy(-_._1).take(3).map((lp, i) => i -> lp)
    top.zip(byLogProb).foreach { case ((token, lp), (wantToken, wantLp)) =>
      assertEquals(token, wantToken)
      assertEqualsDouble(lp, wantLp, 1e-6)
    }
  }

  test("k=0 gives no alternatives and topLogProbs agrees") {
    val logits = Array(0.2f, -0.1f, 0.7f)
    val (logProb, top) = Sampler.tokenLogProb(logits, chosen = 0, k = 0)
    val expected = logSoftmax(logits)
    assertEqualsDouble(logProb, expected(0), 1e-6)
    assertEquals(top, Seq.empty)
    assertEquals(Sampler.topLogProbs(logits, 0), Seq.empty)
  }

  test("all token probabilities sum to 1") {
    val logits = Array(4.0f, -1.0f, 0.0f, 2.5f, 2.5f, -3.0f)
    val expected = logSoftmax(logits)
    val sum = expected.foldLeft(0.0)((s, lp) => s + Math.exp(lp))
    assertEqualsDouble(sum, 1.0, 1e-6)
    logits.indices.foreach { i =>
      val (lp, _) = Sampler.tokenLogProb(logits, chosen = i, k = 0)
      assertEqualsDouble(lp, expected(i), 1e-6)
    }
  }

  test("large tied logits retain their softmax normalization") {
    val logits = Array(1e20f, 1e20f)
    val expected = -Math.log(2.0)
    val (chosen, alternatives) = Sampler.tokenLogProb(logits, chosen = 0, k = 2)
    assertEqualsDouble(chosen, expected, 1e-12)
    for top <- Seq(alternatives, Sampler.topLogProbs(logits, 2)) do
      assertEquals(top.map(_._1).toList, List(0, 1))
      top.foreach((_, lp) => assertEqualsDouble(lp, expected, 1e-12))
    assertEqualsDouble(Sampler.probability(logits, 0), 0.5, 1e-12)
  }

  test("the most likely token retains the mass of a long tail below one ulp") {
    val tail = 65536
    val score = -Math.log1p(tail * Math.exp(-40.0))
    for chosen <- Seq(0, tail / 2, tail) do
      val logits = Array.fill(tail + 1)(-40f)
      logits(chosen) = 0f
      val (winner, top) = Sampler.tokenLogProb(logits, chosen, 1)
      assertEqualsDouble(winner, score, 1e-23)
      assertEqualsDouble(top.head._2, score, 1e-23)
      assert(Sampler.probability(logits, chosen) < 1.0)
  }

  test("a NaN outside the sampled shortlist has zero mass in diagnostics") {
    for row <- Seq(Array(Float.NaN, 2f, 2f), Array(2f, 2f, Float.NaN)) do
      val valid = row.indices.filter(i => row(i).isFinite)
      val missing = row.indexWhere(_.isNaN)
      assertEqualsDouble(Sampler.probability(row, missing), 0.0, 0.0)
      for (token, lp) <- Sampler.topLogProbs(row, 2) do
        assert(valid.contains(token))
        assertEqualsDouble(lp, -Math.log(2.0), 1e-15)
      assertEquals(Sampler.tokenLogProb(row, missing, 0)._1, Double.NegativeInfinity)
    for invalid <- Seq(Array(Float.NaN), Array(Float.NegativeInfinity), Array(Float.PositiveInfinity, 1f), Array.empty[Float]) do
      val _ = intercept[IllegalArgumentException](Sampler.topLogProbs(invalid, 1))
  }

  test("mutating published token bytes leaves later decoding and records intact") {
    import MadeUpGguf.Meta.*
    val meta = Seq(
      "tokenizer.ggml.model" -> Str("llama"),
      "tokenizer.ggml.tokens" -> Strings(Seq("<0xC3>", "<0xA9>", "</s>")),
      "tokenizer.ggml.token_type" -> Ints(Seq(6, 6, 3)),
      "tokenizer.ggml.scores" -> Floats(Seq(0f, 0f, 0f)),
      "tokenizer.ggml.eos_token_id" -> Num(2),
    )
    MadeUpGguf.withFile(meta, Nil) { file =>
      val tokenizer = Tokenizer.fromGguf(file)
      def record() = TokenLogProb.of(tokenizer, 0, -0.5, Seq(1 -> -1.0))
      val published = record()
      published.bytes(0) = 'x'.toByte
      published.top.head.bytes(0) = 'y'.toByte

      val later = record()
      assertEquals(
        (tokenizer.decode(Seq(0, 1)), later.bytes.toList, later.top.head.bytes.toList),
        ("é", List(0xc3.toByte), List(0xa9.toByte)),
      )
    }
  }
