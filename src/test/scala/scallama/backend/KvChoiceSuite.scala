package scallama.backend

import scallama.model.ModelConfig

/** The engine's choice of the format of the caches (`KvFormatNeeds`): the native format where the
  * context fits beside the model in it, the 8-bit cache where it does not, unless something
  * asked for needs the native one; said where it is not the native format that fits.
  */
class KvChoiceSuite extends munit.FunSuite:
  private val gb = 1000L * 1000 * 1000
  // A model of 2 GB with 0.5 GB of scratch, whose 28 layers keep 1,024 elements a row.
  private def needs(rowBytes: Long) = Footprint(Seq(2 * gb), gb / 2, Seq.fill(28)(Footprint.Cached(rowBytes, ModelConfig.Unlimited)), 4096)
  private val fast = Set(128)
  private val (native, packed) = (needs(2048), needs(KvCacheType.q8RowBytes(1024)))
  private def wanted(positions: Int, sequences: Int = 1, why: Option[String] = None, heads: Set[Int] = Set(128), floor: Option[Int] = None) =
    KvFormatNeeds(positions, sequences, native, packed, heads, why, if why.contains("exact inference") then "float32" else "float16", floor)

  test("a context that fits in the native format keeps it, and nothing is said") {
    // 32,768 positions take 3.76 GB in float16; 16 GB less the model leave 13.5.
    assertEquals(wanted(32768).choose(16 * gb, fast), KvChoice.Native)
  }

  test("a context that does not fit in the native format is kept in 8 bits, and that is said") {
    // 131,072 positions take 15.0 GB in float16 and 8.0 GB in 8 bits.
    val chosen = wanted(131072).choose(16 * gb, fast)
    assertEquals(chosen.format, KvCacheType.Q8)
    val said = chosen.note.getOrElse(fail("nothing said"))
    assert(said.contains("15.0 GB in float16") && said.contains("8.0 GB in 8 bits") && said.contains("--kv-cache native"), said)
  }

  test("where the engine picks the context, the native format is kept while it holds the floor of positions") {
    // Nobody asked for 131,072 positions: 16,384 take 1.9 GB in float16, and 13.5 GB are free beside the model.
    val chosen = wanted(131072, floor = Some(16384)).choose(16 * gb, fast)
    assertEquals(chosen.format, KvCacheType.Native)
    val said = chosen.note.getOrElse(fail("nothing said"))
    assert(said.contains("16384 positions") && said.contains("--kv-cache q8"), said)
    // Below the floor the 8-bit cache goes further: 1.5 GB beside the model, or four sequences sharing 4.9 of 6.5 GB.
    assertEquals(wanted(131072, floor = Some(16384)).choose(4 * gb, fast).format, KvCacheType.Q8)
    assertEquals(wanted(32768, sequences = 4, floor = Some(16384)).choose(9 * gb, fast).format, KvCacheType.Q8)
  }

  test("one that fits in neither is kept in 8 bits too: it goes further before anything is given up") {
    assertEquals(wanted(131072).choose(8 * gb, fast).format, KvCacheType.Q8)
  }

  test("several sequences share what the slots may take: all but the scratch, and at least half") {
    // Four of 16,384 positions take 7.5 GB in float16. 16 GB less the model leave 13.5, and 1.6 of them are for scratch.
    assertEquals(wanted(16384, sequences = 4).choose(16 * gb, fast), KvChoice.Native)
    // 9 GB less the model leave 6.5: enough for one of them, and not for four.
    assertEquals(wanted(16384, sequences = 4).choose(9 * gb, fast).format, KvCacheType.Q8)
    assertEquals(wanted(16384).choose(9 * gb, fast), KvChoice.Native)
    // Four of 4,096 positions take 1.9 GB. Of 3 GB beside the model they may have half, of 4 GB all but the scratch.
    assertEquals(wanted(4096, sequences = 4).choose(5 * gb + gb / 2, fast).format, KvCacheType.Q8)
    assertEquals(wanted(4096, sequences = 4).choose(6 * gb + gb / 2, fast), KvChoice.Native)
  }

  test("what several sequences remember beside their keys and values comes out of the same memory") {
    // Four of 16,384 positions leave 4.4 of the 13.5 GB beside the model and its scratch.
    def each(bytes: Long) = wanted(16384, sequences = 4).copy(remembered = _ => bytes).choose(16 * gb, fast)
    assertEquals(each(gb), KvChoice.Native)
    assertEquals(each(gb + gb / 5).format, KvCacheType.Q8)
    // An index grows with the context, so the floor is held against what it takes there: 0.1 GB each, and not 1.1.
    val chosen = wanted(131072, sequences = 4, floor = Some(16384)).copy(remembered = 8192L * _).choose(16 * gb, fast)
    assert(chosen.format == KvCacheType.Native && chosen.note.exists(_.contains("at least 16384 positions each")), chosen)
  }

  test("a model whose heads the 8-bit cache is not read fast for keeps the native format, and says why") {
    val chosen = wanted(131072, heads = Set(128, 256)).choose(16 * gb, fast)
    assertEquals(chosen.format, KvCacheType.Native)
    assert(chosen.note.exists(s => s.contains("heads of 128 only") && s.contains("are 256")), chosen.note)
  }

  test("heads of 64 and 256 take the 8-bit cache where the device reads them fast, heads of 512 keep the native format") {
    val widths = Set(64, 128, 256) // `cuda.Kernels.Q8FastHeads`
    for heads <- Seq(Set(64), Set(256), Set(128, 256)) do assertEquals(wanted(131072, heads = heads).choose(16 * gb, widths).format, KvCacheType.Q8)
    val chosen = wanted(131072, heads = Set(256, 512)).choose(16 * gb, widths)
    assertEquals(chosen.format, KvCacheType.Native)
    assert(chosen.note.exists(s => s.contains("heads of 64, 128 and 256 only") && s.contains("are 512")), chosen.note)
  }

  test("what asked for needs the native format keeps it, and says why") {
    val chosen = wanted(131072, why = Some("exact inference")).choose(16 * gb, fast)
    assertEquals(chosen.format, KvCacheType.Native)
    assert(chosen.note.exists(_.startsWith("The keys and values stay in float32 for exact inference")), chosen.note)
    // Where the context fits there is nothing to say.
    assertEquals(wanted(4096, why = Some("exact inference")).choose(16 * gb, fast), KvChoice.Native)
  }

  test("a format that was asked for is taken as it is") {
    assertEquals(KvChoice.asked(KvCacheType.Q8).format, KvCacheType.Q8)
    assertEquals(KvChoice.asked(KvCacheType.Native), KvChoice.Native)
    assertEquals(KvChoice.asked(KvCacheType.Auto), KvChoice.Native)
    assertEquals(KvCacheType.parse("native"), Right(KvCacheType.Native))
    assert(KvCacheType.parse("f16").isLeft)
  }

  test("what keeps the native format: exact inference, stable batching, a draft model or an assistant that was named") {
    import scallama.EngineOptions
    assertEquals(EngineOptions().needsNativeKv, None)
    assertEquals(EngineOptions(exact = true).needsNativeKv, Some("exact inference"))
    assertEquals(EngineOptions(stableBatching = true).needsNativeKv, Some("stable batching"))
    assertEquals(EngineOptions(draftModel = Some("small")).needsNativeKv, Some("the draft model"))
    assertEquals(EngineOptions(assistantModel = Some("auto")).needsNativeKv, Some("the assistant"))
    assertEquals(EngineOptions(prefixSharing = Some(true)).needsNativeKv, None) // shared pages take 8 bits
  }
