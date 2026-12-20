package scallama

/** What a processor replay takes from the card engine's options. */
class ReplayOptionsSuite extends munit.FunSuite:
  test("a processor replay keeps the n-gram table and slots of the card engine") {
    val card = EngineOptions(device = Device.Cuda, contextSize = 4096, parallel = 4, ngramTable = Some("qwen4-table.gguf"))
    val replay = EngineLoader.replayOptions(card, contextSize = 128)
    assertEquals(replay.device, Device.Cpu)
    assertEquals(replay.contextSize, 128)
    assertEquals(replay.parallel, 4)
    assertEquals(replay.ngramTable, Some("qwen4-table.gguf"))
    assertEquals(EngineLoader.replayOptions(EngineOptions(), contextSize = 64).ngramTable, None)
  }
