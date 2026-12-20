package scallama.properties

import scallama.backend.KvCacheType

/** CPU property suites for slot history, KV page tables, paged-out KV, and parked conversation storage. */
class KvPropertiesSuite extends PropertySuite:
  checkAll("every property of the history, in one pass over the cases", HistoryTarget, 300, 8, 60)
  checkAll("every property of the page tables, in one pass over the cases", KvPagesTarget, 300, 8, 60)
  for format <- Seq(KvCacheType.Native, KvCacheType.Q8) do
    checkAll(s"every property of pages out of a pooled cache ($format)", KvOutTarget(format), 100, 4, 24)

  private val chains = ParkedStoreTarget.titles(2)
  test("every property of the store but its chains, in one pass over the cases") {
    runProperties(ParkedStoreTarget(probing = false), ParkedStoreTarget.titles.filterNot(_ == chains), 300, 8, 60)
  }
  test(chains)(runProperties(ParkedStoreTarget(probing = true), Seq(chains), 300, 8, 60))
