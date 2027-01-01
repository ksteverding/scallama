package scallama.cuda

import scallama.{CardSuite, Engine, EngineOptions, Fixtures}
import scallama.model.SessionCache
import scala.concurrent.duration.*
import scala.util.Using

/** Run with a local MoE whose full weights and initial KV fit the available card. */
class ResidentContextCudaSuite extends CardSuite:
  override val cardLimit = 15.minutes

  test("the default keeps full residency wherever the initial context can do so") {
    val model = sys.env.get("SCALLAMA_TEST_MOE")
    assume(model.isDefined && Fixtures.hasCuda, "requires CUDA and SCALLAMA_TEST_MOE")
    def load(options: EngineOptions) = Using.resource(Engine.load(model.get, options)) { engine =>
      (engine.slotContext, engine.config.trainedContext, engine.expertsSaid.getOrElse(""))
    }
    val (minimum, full, baseline) = load(EngineOptions(contextSize = SessionCache.First))
    assert(baseline.startsWith("experts at load: all fit"), s"reference needs a card with room at $minimum positions: $baseline")
    val (chosen, _, message) = load(EngineOptions(contextAsFits = true))
    assert(chosen >= minimum && chosen <= full, clues(chosen, minimum, full))
    assert(message.startsWith("experts at load: all fit"), message)
    if chosen < full then assert(message.contains(s"--context $full"), message)
    val (asked, _, _) = load(EngineOptions(contextSize = full))
    assertEquals(asked, full)
  }
