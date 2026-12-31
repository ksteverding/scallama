package scallama

import scallama.cuda.FileStore

class DraftRecordsSuite extends MadeUpStore:
  import DraftRecords.{Entry, Kind}

  private val key = FileStore.key("target")
  private val won = Entry("two words", ModelStamp(FileStore.key("draft"), 2), FileStore.key("alone"),
    FileStore.key("both"), true, DraftTrial.Rates(64, 92, 93, 64), 112)
  private val lost = won.copy(rates = DraftTrial.Rates(64, 40, 39, 64), accepted = 0)

  store.test("a loss replaces a win even under an alias and leaves another draft in place") { root =>
    val first = DraftRecords(FileStore(Some(root)))
    val second = DraftRecords(FileStore(Some(root)))
    val other = won.copy(name = "another", stamp = ModelStamp(FileStore.key("other"), 1))
    assert(first.save(key, won))
    assert(second.save(key, other))
    val alias = lost.copy(name = "alias")
    assert(first.save(key, alias))
    assertEquals(second.entries(key), Seq(alias, other))
    second.remove(key, alias.stamp)
    assertEquals(first.entries(key), Seq(other))
  }

  store.test("damaged or misplaced measurements, an invalid rate and a disabled store") { root =>
    val files = FileStore(Some(root))
    val records = DraftRecords(files)
    assert(!DraftRecords(FileStore(None)).save(key, won))
    assert(!records.save(key, won.copy(rates = won.rates.copy(plain2 = Double.NaN))))
    assert(records.save(key, won))
    val other = FileStore.key("other")
    val saved = files.text(Kind, key).get
    files.keep(Kind, other, saved)
    files.keep(Kind, key, saved.replace("92.0", "72.0"))
    assertEquals(records.entries(other), Nil)
    assertEquals(records.entries(key), Nil)
    files.keep(Kind, key, "x" * 1000000)
    assertEquals(records.entries(key), Nil)
    assert(records.save(key, lost))
  }

  test("only the common settings identify a comparison on a card") {
    val base = EngineOptions(device = Device.Cuda, contextAsFits = true)
    def id(o: EngineOptions = base, device: String = "device", weights: String = "model",
        env: Map[String, String] = Map.empty[String, String]) = DraftKey.settings(o, device, weights, "-", env)
    assertEquals(id(), id(base.copy(draftModel = Some("draft"), contextSize = 1234)))
    assertEquals(id(), id(env = Map("SCALLAMA_CACHE_DIR" -> "elsewhere")))
    assertNotEquals(id(), id(env = Map("SCALLAMA_LOOKUP" -> "0")))
    assertNotEquals(id(), id(device = "another"))
    assertNotEquals(id(), id(weights = "changed"))
    for option <- Seq(base.copy(parallel = 4), base.copy(contextAsFits = false), base.copy(exact = true),
        base.copy(draftLength = 2), base.copy(promptLookup = false), base.copy(prefixSharing = Some(false))) do
      assertNotEquals(id(), id(option))
  }
