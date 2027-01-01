package scallama

import scallama.gguf.{Dequant, GgmlType, Recode, TensorInfo}
import scala.util.Using
import scallama.sampling.{DrawnAs, Sampler, SamplingParams}
import java.lang.foreign.{Arena, MemorySegment}
import java.lang.Float.floatToFloat16

class NumericSuite extends munit.FunSuite:
  private def tensor(tpe: GgmlType, cols: Int, bytes: Array[Byte]): TensorInfo =
    val seg = Arena.global().allocate(bytes.length, 64)
    seg.copyFrom(MemorySegment.ofArray(bytes))
    TensorInfo("t", IArray(cols), tpe, seg)

  private def half(v: Float): Array[Byte] =
    val h = floatToFloat16(v)
    Array((h & 0xff).toByte, ((h >> 8) & 0xff).toByte)

  test("F16 decoding") {
    val values = Seq(0f, 1f, -2.5f, 0.125f)
    assertEquals(Dequant.all(tensor(GgmlType.F16, 4, values.flatMap(half).toArray)).toSeq, values)
  }

  test("Q8_0 decoding: value = scale * int8") {
    val quants = Array.tabulate[Byte](32)(i => (i - 16).toByte)
    val out    = Dequant.all(tensor(GgmlType.Q8_0, 32, half(0.5f) ++ quants))
    assertEquals(out.toSeq, quants.toSeq.map(_ * 0.5f))
  }

  test("the formats of levels times a scale: Q4_0, Q5_0, Q2_0, Q1_0") {
    val d = 0.25f
    // Q4_0: sixteen bytes, the low four bits are weights 0 to 15 and the high four 16 to 31.
    val fours = Array.tabulate[Byte](16)(j => (j | ((15 - j) << 4)).toByte)
    assertEquals(Dequant.all(tensor(GgmlType.Q4_0, 32, half(d) ++ fours)).toSeq, (0 until 32).map(i => d * ((if i < 16 then i else 31 - i) - 8)))
    // Q5_0: a fifth bit per weight in four bytes before them; here it is set for every third.
    val fifth = (0 until 32).filter(_ % 3 == 0).map(1 << _).sum
    val bits  = Array.tabulate[Byte](4)(b => (fifth >>> (8 * b)).toByte)
    assertEquals(
      Dequant.all(tensor(GgmlType.Q5_0, 32, half(d) ++ bits ++ fours)).toSeq,
      (0 until 32).map(i => d * ((if i < 16 then i else 31 - i) + (if i % 3 == 0 then 16 else 0) - 16)),
    )
    // Q2_0: two bits per weight, the lowest first, for -1, 0, 1 and 2.
    val twos = Array.tabulate[Byte](16)(j => (j % 4 | ((j + 1) % 4 << 2) | ((j + 2) % 4 << 4) | ((j + 3) % 4 << 6)).toByte)
    assertEquals(Dequant.all(tensor(GgmlType.Q2_0, 64, half(d) ++ twos)).toSeq, (0 until 64).map(i => d * ((i / 4 + i % 4) % 4 - 1)))
    // Q1_0: one bit per weight, for -1 and 1.
    val ones = Array.tabulate[Byte](16)(j => (0x35 + j).toByte)
    assertEquals(Dequant.all(tensor(GgmlType.Q1_0, 128, half(d) ++ ones)).toSeq, (0 until 128).map(i => if (((0x35 + i / 8) >> (i % 8)) & 1) == 1 then d else -d))
  }

  test("Q4_1 and Q5_1 decoding: levels from zero, times a scale, plus an offset") {
    val (d, m) = (0.5f, -3f)
    val fours  = Array.tabulate[Byte](16)(j => (j | ((15 - j) << 4)).toByte)
    assertEquals(Dequant.all(tensor(GgmlType.Q4_1, 32, half(d) ++ half(m) ++ fours)).toSeq, (0 until 32).map(i => d * (if i < 16 then i else 31 - i) + m))
    val bits = Array[Byte](0x0f, 0, 0xf0.toByte, 0) // the first four weights of each half
    assertEquals(
      Dequant.all(tensor(GgmlType.Q5_1, 32, half(d) ++ half(m) ++ bits ++ fours)).toSeq,
      (0 until 32).map(i => d * ((if i < 16 then i else 31 - i) + (if i < 4 || (i >= 20 && i < 24) then 16 else 0)) + m),
    )
  }

  test("a format without kernels is rewritten into one that says the same numbers") {
    val rng = new scala.util.Random(5)
    Using.resource(Arena.ofConfined()) { scope =>
      for tpe <- Seq(GgmlType.Q4_0, GgmlType.Q5_0, GgmlType.Q2_0, GgmlType.Q1_0, GgmlType.Q4_1, GgmlType.BF16) do
        val blocks = 3 * 128 / tpe.blockElems
        val bytes  = new Array[Byte](blocks * tpe.blockBytes)
        rng.nextBytes(bytes)
        // Scales (and offsets) of a sensible size in place of random bits.
        if tpe.blockElems > 1 then
          for block <- 0 until blocks; (v, at) <- Seq(0.01f + block, -0.5f).zipWithIndex do
            half(v).copyToArray(bytes, block * tpe.blockBytes + 2 * at)
        val stored  = tensor(tpe, blocks * tpe.blockElems, bytes)
        val recoded = Recode(stored, Set(GgmlType.F32, GgmlType.Q8_0), scope)
        assertEquals(recoded.tpe, if Dequant.Leveled(tpe) then GgmlType.Q8_0 else GgmlType.F32, tpe)
        assertEquals(Dequant.all(recoded).toSeq.map(_.toString), Dequant.all(stored).toSeq.map(_.toString), tpe)
        assert(Recode(stored, _ => true, scope) eq stored)
    }
  }

  test("Q4_K decoding: nibble layout, scales and offsets") {
    // Sub-block j has scale j + 1 and offset (min) j, with d = 0.5 and dmin = 0.25.
    val scales = new Array[Byte](12)
    for j <- 0 until 4 do
      scales(j) = (j + 1).toByte     // scale of sub-blocks 0..3
      scales(j + 4) = j.toByte       // min of sub-blocks 0..3
      scales(j + 8) = ((j + 5) | ((j + 4) << 4)).toByte // low nibble: scale of 4..7, high: min of 4..7
    val quants = Array.tabulate[Byte](128)(i => ((i % 16) | (((i * 7) % 16) << 4)).toByte)
    val out    = Dequant.all(tensor(GgmlType.Q4_K, 256, half(0.5f) ++ half(0.25f) ++ scales ++ quants))
    for g <- 0 until 4; l <- 0 until 32 do
      val byte = quants(32 * g + l) & 0xff
      assertEquals(out(64 * g + l), 0.5f * (2 * g + 1) * (byte & 0xf) - 0.25f * (2 * g), s"low nibble, group $g, position $l")
      assertEquals(out(64 * g + 32 + l), 0.5f * (2 * g + 2) * (byte >> 4) - 0.25f * (2 * g + 1), s"high nibble, group $g, position $l")
  }

  test("greedy sampling picks the largest logit") {
    val logits = Array(0.1f, 2.5f, -1f, 2.4f)
    assertEquals(Sampler(SamplingParams.Greedy).sample(logits), 1)
  }

  test("topK returns indices in descending order of value") {
    val xs = Array(3f, 9f, 1f, 7f, 5f)
    assertEquals(scallama.topIndices(xs, 3).toSeq, Seq(1, 3, 4))
    assertEquals(scallama.topIndices(xs, 10).toSeq, Seq(1, 3, 4, 0, 2))
    assertEquals(scallama.topIndices(xs, 0).toSeq, Seq.empty[Int])
  }

  test("sampling is reproducible with a seed and respects top-k and top-p") {
    val logits = Array(2.0f, 1.9f, 1.8f, -5f, -6f)
    def draw(p: SamplingParams) = { val s = Sampler(p); Seq.fill(200)(s.sample(logits)) }
    val base = SamplingParams(temperature = 1f, topK = 3, topP = 1f, seed = DrawnAs(42))
    val sampled = draw(base)
    assertEquals(sampled.take(16), Seq(2, 1, 0, 0, 1, 2, 1, 0, 1, 2, 2, 1, 2, 1, 0, 1))
    assertEquals(sampled, draw(base))
    assertEquals(draw(base).toSet, Set(0, 1, 2))
    assertEquals(draw(base.copy(topK = 0, topP = 0.01f)).toSet, Set(0))
  }

  test("the seeds of older scenarios draw the numbers that they were written for") {
    for n <- Seq(0L, 1L, 42L, -7L, Long.MaxValue, Long.MinValue) do
      val (mixed, plain) = (Sampler.random(DrawnAs(n)), new scala.util.Random(n))
      assertEquals(Seq.fill(3)(mixed.nextDouble()), Seq.fill(3)(plain.nextDouble()), s"$n")
  }

  test("over neighbouring seeds the first token comes as often as its probability says") {
    val shares = Seq(0.5, 0.3, 0.2)
    val logits = shares.map(p => Math.log(p).toFloat).toArray
    val seeds  = 1000
    for start <- Seq(1L, 1_000_000L, -500L) do
      val first = Seq.tabulate(seeds)(i => Sampler(SamplingParams(temperature = 1f, topK = 0, topP = 1f, seed = Some(start + i))).sample(logits))
      for (share, token) <- shares.zipWithIndex do
        // Four standard deviations.
        assertEqualsDouble(first.count(_ == token).toDouble / seeds, share, 4 * Math.sqrt(share * (1 - share) / seeds), s"token $token from seed $start")
  }

  test("min_p keeps the tokens of at least that share of the highest probability, after temperature and before top-p") {
    def kept(logits: Array[Float], temperature: Float, topP: Float, minP: Float) =
      Sampler(SamplingParams(temperature, topK = 0, topP = topP, minP = minP)).distribution(logits)
    val logits = Array(0.4, 0.3, 0.2, 0.1).map(p => math.log(p).toFloat)
    val filtered = kept(logits, temperature = 1f, topP = 1f, minP = 0.6f)
    assertEquals(filtered.tokens.toList, List(0, 1))
    assertEqualsDouble(filtered.prob(0), 0.4 / 0.7, 1e-6)
    assertEqualsDouble(filtered.prob(1), 0.3 / 0.7, 1e-6)

    // Of what min-p leaves, token 0 has 0.57 and is the whole nucleus. Of all tokens it has
    // 0.4, so a top-p that came first, or counted the dropped tokens, would keep token 1.
    assertEquals(kept(logits, temperature = 1f, topP = 0.5f, minP = 0.6f).tokens.toList, List(0))

    // The runner-up has 0.37 of the leader's probability at temperature 1 and 0.61 at 2.
    assertEquals(kept(Array(1f, 0f), temperature = 1f, topP = 1f, minP = 0.5f).tokens.toList, List(0))
    assertEquals(kept(Array(1f, 0f), temperature = 2f, topP = 1f, minP = 0.5f).tokens.toList, List(0, 1))

    // A token exactly at the limit stays.
    assertEquals(kept(Array(0f, 0f, -0.1f), temperature = 1f, topP = 1f, minP = 1f).tokens.toList, List(0, 1))
  }

  test("temperature scaling preserves mass across the finite float range") {
    val logits = Array(Float.MaxValue, -Float.MaxValue)
    val sampler = Sampler(SamplingParams(temperature = Float.MaxValue, topK = 2, topP = 1f))
    val runnerUp = 1.0 / (1.0 + Math.exp(2.0))
    for dist <- Seq(sampler.distribution(logits), sampler.distribution(Top(Array(0, 1), logits))) do
      assertEqualsDouble(dist.prob(1), runnerUp, 1e-12)
      assertEqualsDouble(dist.prob(0), 1.0 - runnerUp, 1e-12)
      assertEquals(dist.tokens.toList, List(0, 1))
  }

  test("the typed sampler rejects invalid sampling parameters") {
    val logits = Array(2f, 1f)
    val valid = SamplingParams(temperature = 1f, topK = 2, topP = 1f, seed = Some(1L))
    for invalid <- Seq(valid.copy(temperature = Float.NaN), valid.copy(topK = -1), valid.copy(topP = 1.1f),
        valid.copy(minP = -0.1f), valid.copy(minP = 1.1f), valid.copy(minP = Float.NaN), valid.copy(minP = Float.PositiveInfinity)) do
      val _ = intercept[IllegalArgumentException](Sampler(invalid).sample(logits))
    assertEquals(Sampler(valid.copy(temperature = 0f, topK = 0, topP = 0f)).sample(logits), 0)
  }

  test("sampling refuses rows without a usable logit") {
    val sampler = Sampler(SamplingParams(temperature = 1f, topP = 1f))
    val masked = Float.NegativeInfinity
    for logits <- Seq(Array(masked, masked), Array.empty[Float]) do
      val _ = intercept[IllegalArgumentException](sampler.distribution(logits))
    val dist = sampler.distribution(Array(masked, 1f))
    assertEquals(dist.tokens.toList, List(1))
    assertEqualsDouble(dist.prob(1), 1.0, 1e-12)
  }

  test("a NaN after a finite logit cannot poison the sampling distribution") {
    val sampler = Sampler(SamplingParams())
    val result =
      try Some(sampler.distribution(Array(1f, Float.NaN)))
      catch case _: IllegalArgumentException => None // Explicitly rejecting the row is also valid.

    result.foreach { dist =>
      assertEquals((dist.prob(0), dist.prob(1)), (1.0, 0.0))
    }
  }

  test("a gathered shortlist orders NaNs last and breaks ties by token even for signed zero") {
    val scores = Array(-0f, Float.NaN, 1f, 0f, Float.NaN, Float.NegativeInfinity) ++ Array.fill(64)(-1f)
    val ids = scores.indices.reverse.toArray
    for k <- Seq(1, 2, 3, 65, ids.length) do
      val gathered = Top.ordered(ids, ids.map(scores(_)), k)
      assertEquals(gathered.indices.toList, topIndices(scores, k).toList)
  }

  test("dense top-k keeps the finite leader after a NaN") {
    val logits = Array.fill(65)(0f) ++ Array(Float.NaN, 100f)
    val sampler = Sampler(SamplingParams(temperature = 1f, topK = 65, topP = 1f))
    val dist = sampler.distribution(logits)
    assertEquals(dist.prob(66), 1.0)
    assert(dist.probs.forall(_.isFinite))
  }

  test("typed completions return InvalidInput for invalid sampling parameters") {
    model.SlidingWindowFixture.modelFile(11, everywhere = true, assistant = true) { file =>
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) { engine =>
        val invalid = Seq(SamplingParams(temperature = Float.NaN), SamplingParams(topK = -1), SamplingParams(topP = 1.1f),
          SamplingParams(minP = -0.1f), SamplingParams(minP = 1.1f))
        for params <- invalid do
          val result = engine.complete(CompletionRequest(Prompt.Raw("b"), params, maxTokens = 1))()
          assert(result.left.exists(_.isInstanceOf[Rejection.InvalidInput]), clues(params, result))
      }
    }
  }

  test("a tiny excess cannot select a token with no excess through rounding") {
    import scallama.sampling.Distribution
    val p = Distribution(Array(0, 1), Array(Double.MinPositiveValue, 1.0))
    val q = Distribution(Array(0, 1), Array(0.0, 1.0))
    val sampler = Sampler(SamplingParams(seed = Some(1L)))
    assertEquals(Seq.fill(32)(sampler.drawExcess(p, q)).toSet, Set(0))
  }

  test("a single choice keeps the same random stream as drawing from its distribution") {
    val logits = Array(Float.NaN, -0f, 0f, -1f)
    for params <- Seq(SamplingParams.Greedy, SamplingParams(topK = 1)) do
      val fixed = params.copy(seed = Some(27L))
      val quick = Sampler(fixed)
      val reference = Sampler(fixed)
      for sample <- Seq(() => quick.sample(logits), () => quick.sample(Top.of(logits, 2))) do
        val expected = reference.draw(reference.distribution(logits))
        assertEquals(expected, 1)
        assertEquals(sample(), expected)
        assertEquals(quick.uniform(), reference.uniform())
      for bad <- Seq(Array(Float.NaN), Array.empty[Float], Array(Float.NegativeInfinity), Array(0f, Float.PositiveInfinity)) do
        val _ = intercept[IllegalArgumentException](quick.sample(bad))
        val _ = intercept[IllegalArgumentException](quick.sample(Top.of(bad, 1)))
        assertEquals(quick.uniform(), reference.uniform())
  }

  test("a sample from the largest logits alone is the sample from all of them") {
    import scallama.Top
    val logits = Fixtures.randomVector(5000, 31, scale = 3f)
    logits(4000) = logits(scallama.argMax(logits)) // the largest twice: the earlier counts
    for params <- Seq(SamplingParams.Greedy, SamplingParams(seed = Some(5)),
        SamplingParams(temperature = 1.2f, topK = 3, topP = 0.5f, seed = Some(6)),
        SamplingParams(temperature = 1.2f, topK = 5, topP = 0.9f, seed = Some(6), minP = 0.4f)) do
      val (whole, few) = (Sampler(params), Sampler(params))
      val wanted       = whole.few.get
      // More than it asked for does no harm: a pass brings what the neediest sequence needs.
      for extra <- Seq(0, 7) do
        assertEquals(Seq.fill(50)(few.sample(Top.of(logits, wanted + extra))), Seq.fill(50)(whole.sample(logits)), s"$params, $extra more")
    assertEquals(Sampler(SamplingParams(topK = 0)).few, None, "without top-k a sample may come from anywhere")
    assertEquals(Sampler(SamplingParams(topK = 0, minP = 0.5f)).few, None, "min-p without top-k may keep any token")
    assertEquals(Sampler(SamplingParams(topK = 3, minP = 0.5f)).few, Some(3))
  }

  test("values that come in any order are put in the order of the largest, the earlier first among equals") {
    import scallama.Top
    val top = Top.ordered(Array(40, 7, 300, 2, 9), Array(1f, 5f, 5f, -2f, 3f), 4)
    assertEquals(top.indices.toSeq, Seq(7, 300, 9, 40))
    assertEquals(top.values.toSeq, Seq(5f, 5f, 3f, 1f))
  }

  test("large-vocabulary sampling preserves cutoff ties, seeded draws and residual order") {
    import scallama.sampling.Distribution
    val vocab = 262144
    val levels = Array(0f, 1f, -0.0f, -1f)
    val logits = Array.tabulate(vocab)(i => levels(i % 4))
    val order = (1 until vocab by 4).toArray ++ (0 until vocab by 2) ++ (3 until vocab by 4)
    val wide = vocab / 2 + 7 // The cutoff splits the tie between positive and negative zeros.
    val shuffled = Array.range(0, vocab).reverse
    val gathered = Top.ordered(shuffled, shuffled.map(logits(_)), wide)
    assert(gathered.indices.sameElements(order.take(wide)))

    for k <- Seq(128, 0, wide) do
      val params = SamplingParams(1.4f, k, 0.9f, Some(37))
      val actual = Sampler(params)
      val reference = Sampler(params)
      val ids = if k == 0 then order else order.take(k)
      val expected = reference.distribution(Top(ids, ids.map(logits(_))))
      val p = actual.distribution(logits)
      assert(p.tokens.sameElements(expected.tokens))
      assert(p.probs.sameElements(expected.probs))
      assertEquals(actual.draw(p), reference.draw(expected))

      // Reverse the draft's token order and move every fifth token outside p's support.
      val draftIds = expected.tokens.reverse.map(t => if t % 5 == 0 then t + vocab else t)
      val q = Distribution(draftIds, expected.probs)
      val excess = expected.probs.indices.map { i =>
        val draft = if expected.tokens(i) % 5 == 0 then 0.0 else expected.probs(expected.probs.length - 1 - i)
        Math.max(0.0, expected.probs(i) - draft)
      }.toArray
      val total = excess.sum
      assertEquals(actual.drawExcess(p, q), reference.draw(Distribution(expected.tokens, excess.map(_ / total))))
      assertEquals(actual.drawExcess(p, p), reference.draw(expected))
  }

  test("wide nucleus probabilities match the scalar masses of the retained score levels") {
    val levels = Array(0f, 2f, -0.0f, -2f)
    val logits = Array.tabulate(256)(i => levels(i % 4))
    val params = SamplingParams(temperature = 2f, topK = 192, topP = 0.75f)
    val dist = Sampler(params).distribution(logits)

    // Top-k keeps all the twos and zeros. At temperature two their weights are e and 1.
    val twos = 1 until logits.length by 4
    val zeros = 0 until logits.length by 2
    val highMass = twos.size * Math.E
    val keptZeros = Math.ceil(0.75 * (highMass + zeros.size) - highMass).toInt
    val prefixMass = highMass + keptZeros
    assertEquals(dist.tokens.toList, twos.toList ++ zeros.take(keptZeros))
    twos.foreach(i => assertEqualsDouble(dist.prob(i), Math.E / prefixMass, 1e-12))
    zeros.take(keptZeros).foreach(i => assertEqualsDouble(dist.prob(i), 1.0 / prefixMass, 1e-12))
  }

  test("a full nucleus retains every positive weight in a long tail and drops masked tokens") {
    val size = 65536
    val logits = Array(0f) ++ Array.fill(size)(-40f) ++ Array(Float.NegativeInfinity)
    val sampler = Sampler(SamplingParams(temperature = 1f, topK = 0, topP = 1f))
    val dist = sampler.distribution(logits)
    assertEquals(dist.tokens.length, size + 1)
    assertEqualsDouble(dist.probs.head, 1.0 / (1.0 + size * Math.exp(-40.0)), 1e-15)
    assert(dist.probs.last > 0.0)
    assertEquals(dist.prob(size + 1), 0.0)
  }

  test("a nucleus stops when the retained mass exactly equals the cutoff") {
    val params = SamplingParams(temperature = 1f, topK = 0, topP = 0.5f)
    val dist = Sampler(params).distribution(Array.fill(4)(0f))
    assertEquals(dist.tokens.toList, List(0, 1))
    assertEquals(dist.probs.toList, List(0.5, 0.5))
  }

  test("speculative correction draws only where the target exceeds the draft") {
    import scallama.sampling.Distribution
    val sampler = Sampler(SamplingParams(seed = Some(3)))
    val p       = Distribution(Array(1, 2, 3), Array(0.5, 0.3, 0.2))
    val q       = Distribution(Array(1, 4), Array(0.9, 0.1))
    assertEquals(Seq.fill(200)(sampler.drawExcess(p, q)).toSet, Set(2, 3))
    assert(p.tokens.contains(sampler.drawExcess(p, p)), "no excess: falls back to drawing from p")
    assertEqualsDouble(Sampler.probability(Array(0f, 0f, 0f, 0f), 2), 0.25, 1e-12)
  }

  test("log-probabilities are normalized") {
    val top = Sampler.topLogProbs(Array(1f, 2f, 3f), 3)
    assertEquals(top.map(_._1), Seq(2, 1, 0))
    assertEqualsDouble(top.map((_, lp) => Math.exp(lp)).sum, 1.0, 1e-9)
  }

  test("histograms count in buckets and report recent percentiles") {
    val h = Histogram(IArray(1.0, 10.0, 100.0), recentSize = 4)
    assertEquals(h.quantiles(0.5), Nil)
    Seq(0.5, 5.0, 50.0, 500.0, 7.0).foreach(h.record)
    assertEquals(h.cumulative, IndexedSeq(1L, 3L, 4L, 5L))
    assertEquals(h.count, 5L)
    assertEqualsDouble(h.sum, 562.5, 1e-9)
    // Only the last four observations are kept for percentiles.
    assertEquals(h.quantiles(0.0, 0.5, 0.99), Seq(5.0, 50.0, 500.0))
  }

  test("metrics: cache hit ratio and the throughput window") {
    val m = Metrics()
    assertEquals(m.cacheHitRatio, 0.0)
    m.promptTokens.add(200)
    m.cachedTokens.add(50)
    assertEquals(m.cacheHitRatio, 0.25)
    (1 to 30).foreach(_ => m.tokenGenerated())
    assertEquals(m.completionTokens.sum(), 30L)
    // The second in progress is not counted, so right now the window is still empty.
    assert(m.recentTokensPerSecond(10) <= 3.0)
  }

  test("a pass shared with a generating request takes about a quarter of a second") {
    assertEquals(SharedPass.sharedBatch(None, maxPass = 1024), 256)        // before any pass was timed
    assertEquals(SharedPass.sharedBatch(Some(1100.0), maxPass = 1024), 275)
    assertEquals(SharedPass.sharedBatch(Some(14000.0), maxPass = 1024), 1024) // a fast device or a small model
    assertEquals(SharedPass.sharedBatch(Some(40.0), maxPass = 1024), 32)    // never so few that prompts stall
    assertEquals(SharedPass.smoothed(None, 1000.0), 1000.0)
    assertEqualsDouble(SharedPass.smoothed(Some(1000.0), 2000.0), 1300.0, 1e-9)
  }

  // G10-007: an aligned start beyond the tensor wraps when made a byte offset and reads a real element.
  test("a decoded range outside the tensor is refused and writes nothing") {
    val bytes = java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putFloat(10f).putFloat(20f).array
    val t     = tensor(GgmlType.F32, 2, bytes)
    val out   = Array(0f)
    val read  = scala.util.Try(Dequant.range(t, (1L << 62) + 1, 1, out, 0))
    assert(read.isFailure && out(0) == 0f, s"start 2^62+1 of a two-element tensor gave $read and wrote ${out(0)}")
  }

  test("an infinite router maximum splits its share among ties") {
    val low = Float.NegativeInfinity
    val high = Float.PositiveInfinity
    val scores = Array(high, 1f, high, Float.NaN, low, Float.NaN, low, low, -0f, 0f, low, Float.NaN)
    val picks = backend.Routing.select(scores, 3, 4, 3)
    assertEquals(picks.experts.toSeq, Seq(0, 2, 1, 0, 1, 2, 0, 1, 2))
    val third = 1f / 3f
    assertEquals(picks.weights.toSeq, Seq(0.5f, 0.5f, 0f, third, third, third, 0.5f, 0.5f, 0f))
    assertEquals(backend.Routing.select(scores, 3, 4, 0).weights.length, 0)
  }
