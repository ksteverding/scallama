package scallama

import scala.collection.mutable
import scala.util.Using
import scallama.Fixtures.ok
import scallama.backend.CpuBackend
import scallama.model.{Input, Rows, SlidingWindowFixture, Sources, Transformer}
import scallama.tokenizer.Tokenizer
import scallama.vision.{Gemma3Vision, ImageEncoder}

class SourceRowsSuite extends munit.FunSuite:
  test("a new picture with a recycled source number gives the same logits as when encoded alone") {
    SlidingWindowFixture.modelFile(67, family = "gemma3", independent = true, assistant = true) { file =>
      SlidingWindowFixture.gemmaProjector { projector =>
        Using.resource(CpuBackend()) { cpu =>
          val model = Transformer(cpu, file, maxBatch = 8)
          val vision = Gemma3Vision(projector)
          val tokenizer = Tokenizer.fromGguf(file)
          // Two fresh prompt encoders assign the same first number without waiting for a rollover.
          def picture(colour: Int): Encoded =
            val prompts = PromptEncoder("gemma3", tokenizer, None, Some(vision), None, false, 0)
            prompts.bare(Seq(VisionSuite.disc(8, colour, 0))).ok
          val first = picture(0xff0000)
          val next = picture(0x0000ff)
          assertEquals(next.sources.head._1, first.sources.head._1)
          assertEquals(next.inputs.toList, first.inputs.toList)
          def image(prompt: Encoded) = prompt.sources.head._2 match
            case Prepared.Picture(view, _) => view
            case _ => fail("expected a picture")
          val blue = image(next)
          assertNotEquals(blue.digest, image(first).digest)

          val seen = mutable.ArrayBuffer.empty[String]
          val encoder = vision.encoder(cpu)
          val counted: ImageEncoder = view =>
            seen += view.digest
            encoder.encode(view)
          val rows = SourceRows(Some(counted), None)
          def logits(sources: Sources) = Using.resource(model.newSession(16)) { session =>
            session.eval(next.inputs :+ Input.token(3), sources).toList
          }
          val red = logits(rows.of(first.sources, first.inputs, cancelled = false))
          val actual = logits(rows.of(next.sources, next.inputs, cancelled = false))
          val expected = logits(Map(next.sources.head._1 -> Rows(vision.encoder(cpu).encode(blue))))
          assertNotEquals(expected, red)
          assertEquals(actual, expected)
          assertEquals(seen.toSeq, Seq(image(first).digest, blue.digest))
        }
      }
    }
  }
