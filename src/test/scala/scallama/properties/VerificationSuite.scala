package scallama.properties

import scallama.model.SlidingWindowFixture
import scallama.backend.KvPages

/** Prompt lookup with a failing verification, against the same engine without lookup (CPU only). */
class VerificationSuite extends PropertySuite:
  for paged <- Seq(false, true); constant <- Seq(false, true) do
    val kind = s"${if paged then "paged" else "dense"} cache, ${if constant then "constant" else "random"} model"
    for faulty <- Seq(true, false) do
      test(s"${if faulty then VerificationTarget.Retry else VerificationTarget.Verified} ($kind)") {
        val block = KvPages.BlockSize
        SlidingWindowFixture.modelFile(37, everywhere = paged, trained = if paged then 2 * block else SlidingWindowFixture.context, assistant = true, constantOutput = constant) { file =>
          val target = VerificationTarget(file, paged, faulty)
          runProperty(target, target.properties.head, if paged then 20 else 40, 4, 24)
        }
      }

  test("the generated cases did fail widened passes (the properties above are not vacuous)") {
    println(s"widened passes failed by the generators: ${Injected.count.get}")
    assert(Injected.count.get > 0)
  }
