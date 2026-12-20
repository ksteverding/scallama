package scallama.properties

import scallama.backend.KvPages
import scallama.model.{Input, SlidingWindowFixture, Sources, Transformer, VerificationShortage}

/** Explicitly widened passes against scalar decoding, with and without a failing pass (CPU, no card). */
class WidenedPassSuite extends PropertySuite:
  for ring <- Seq(true, false); faulty <- Seq(false, true) do
    val kind = if ring then "windowed layers" else "full layers"
    test(s"${if faulty then WidenedPassTarget.Retry else WidenedPassTarget.Verified} ($kind)") {
      SlidingWindowFixture.modelFile(37, everywhere = !ring, assistant = true) { file =>
        val target = WidenedPassTarget(file, faulty, maxBatch = 6)
        runProperty(target, target.properties.head, 40, 4, 24)
      }
    }

  test("an untouched lane can resume its cached prefix after a partial store and retry") {
    SlidingWindowFixture.modelFile(45) { file =>
      val backend = PassBackend()
      val model = Transformer(backend, file, maxBatch = SlidingWindowFixture.batch)
      def primed(seed: Int) =
        val session = model.newSession(SlidingWindowFixture.context)
        session.eval(Input.tokens(SlidingWindowFixture.tokens(10, seed)))
        session
      val first = primed(0)
      val untouched = primed(1)
      val plain = primed(1)
      val pending = Array(Input.token(3))
      val proposed = Input.tokens(Array(3, 4, 5))
      try
        backend.armed = Some(PassFault.PartialStore) // one KV row reaches the first lane
        intercept[VerificationShortage] {
          model.evalTogetherEach(Seq(first -> pending, untouched -> proposed), Sources.none, Seq(1, 3), None, () => (), retryable = true)
        }
        assertEquals(backend.fired, Some(PassFault.PartialStore))
        model.evalTogether(Seq(first -> pending, untouched -> pending))
        plain.eval(pending)
        val cut = 7
        assertEquals(plain.truncate(cut), cut)
        assertEquals(untouched.truncate(cut), cut)
        assert(untouched.eval(pending).sameElements(plain.eval(pending)))
      finally Seq(first, untouched, plain).foreach(_.release())
    }
  }

  test("a failed batched paged write releases the draft page and each slot retries from its own prefix") {
    val block = KvPages.BlockSize
    SlidingWindowFixture.modelFile(37, everywhere = true, trained = 2 * block) { file =>
      val backend = PassBackend()
      val model = Transformer(backend, file, maxBatch = 8)
      for phase <- PassFault.values do
        // The first lane needs the next page only for its proposals. The second needs it for the retry.
        val lengths = Vector(block - 1, block, block - 2)
        val inputs = Vector(Array(1, 2, 3), Array(4), Array(5, 6)).map(Input.tokens)
        def sessions(paged: Boolean) = lengths.zipWithIndex.map { (n, lane) =>
          val session = model.newSession(2 * block, paged, first = 2 * block, cuts = false, pages = false)
          session.eval(Input.tokens(SlidingWindowFixture.tokens(n, lane)))
          session
        }
        val plain = sessions(paged = false)
        val failed = sessions(paged = true)
        val pageBytes = model.physicalKvBytes(failed.take(1))
        backend.armed = Some(phase)
        intercept[VerificationShortage] {
          model.evalTogetherEach(failed.zip(inputs), Sources.none, inputs.map(_.length), None, () => (), retryable = true)
        }
        assertEquals(backend.fired, Some(phase))
        assertEquals(failed.map(_.position), lengths)
        assertEquals(failed.map(s => model.physicalKvBytes(Seq(s))), Vector(pageBytes, 2 * pageBytes, pageBytes))
        val retry = model.evalTogether(failed.zip(inputs.map(_.take(1))))
        for i <- lengths.indices do
          val expected = plain(i).eval(inputs(i).take(1))
          assert(retry(i).sameElements(expected), s"$phase, lane $i retry")
          assertEquals(failed(i).position, plain(i).position)
          for j <- 0 until plain(i).position do assertEquals(failed(i).history(j), plain(i).history(j))
          for cut <- 0 to plain(i).position do assertEquals(failed(i).history.reachable(cut), plain(i).history.reachable(cut))
          val next = Array(Input.token(7 + i))
          assert(failed(i).eval(next).sameElements(plain(i).eval(next)), s"$phase, lane $i next")
    }
  }

  test("the widened passes kept all, some and none of their proposals (the properties above are not vacuous)") {
    import WidenedPassTarget.*
    println(s"widened lanes: ${proposed.get}, all kept ${all.get}, some kept ${partial.get}, none kept ${none.get}")
    assert(all.get > 0 && partial.get > 0 && none.get > 0)
  }
