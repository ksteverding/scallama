package scallama

import java.nio.charset.StandardCharsets.ISO_8859_1
import java.nio.file.Files
import scallama.gguf.{Dequant, GgufFile}
import scallama.model.inkling2.{Inkling2Config, Inkling2Weights}
import scala.util.Using

/** What the weights of an inkling2_loop file hold: that every tensor of the tiny fixture
  * loads with the shape its family promises, that the layers carry what their kind demands
  * of them, and that what was read is what the file says.
  */
class Inkling2WeightsSuite extends munit.FunSuite:

  test("every tensor of the tiny looped file loads with the shape the family promises"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      assertEquals(weights.tokEmbd.length, 384 * 64)
      assertEquals(weights.tokNorm.length, 64)
      assertEquals(weights.output.length, 384 * 64)
      assertEquals(weights.layers.length, config.nLayer)
      assertEquals(weights.loop.length, config.coreEnd - config.coreStart)
      assertEquals(weights.tokNorm(0), Dequant.all(file.tensor("token_embd_norm.weight"))(0))
    }

  test("a missing required attention tensor is a load error"):
    val missing = "blk.3.attn_q.weight"
    val bytes = Files.readAllBytes(Inkling2Fixtures.tiny)
    val offset = new String(bytes, ISO_8859_1).indexOf(missing)
    assert(offset >= 0)
    // Rename the tensor in the directory without moving any tensor data.
    bytes(offset) = '_'.toByte

    val path = Files.createTempFile("inkling2-missing-attention", ".gguf")
    try
      val _ = Files.write(path, bytes)
      Using.resource(GgufFile.open(path)) { file =>
        assert(file.tensorOpt(missing).isEmpty)
        val config = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
        assert(Inkling2Weights.load(file, config).isLeft)
      }
    finally Files.delete(path)

  test("a windowed layer has its own norm, a full layer the input norms of its queries"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      val first = weights.layers(0)
      assert(first.attnResQuery.isEmpty, "the first layer owns no residual queries")
      assert(first.attnNorm.isDefined, "a windowed layer has its own attention norm")
      assert(first.attnQInpNorm.isEmpty)
      val third = weights.layers(2)
      assert(third.attnQInpNorm.isDefined, "a full layer normalizes its queries on the way in")
      assert(third.attnKInpNorm.isDefined)
      assert(third.attnVInpNorm.isDefined)
      assertEquals(third.attnResQuery.map(_.length), Some(3 * 64))
      val second = weights.layers(1)
      assertEquals(second.attnResQuery.map(_.length), Some(64))
    }

  test("the core layers carry the weights of the loop, one set of gates per controller"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      val weights = Inkling2Weights.load(file, config).fold(msg => fail(msg), identity)
      assertEquals(weights.loop.length, 4)
      assertEquals(weights.loop(0).msgQuery.length, 4 * 64)
      weights.loop.foreach { layer =>
        assertEquals(layer.ctrlDown.length, 4)
        layer.ctrlDown.foreach(ctrl => assertEquals(ctrl.length, 128 * 8))
        layer.ctrlGain.foreach(ctrl => assertEquals(ctrl.length, 8 * 64))
        layer.ctrlForget.foreach(ctrl => assertEquals(ctrl.length, 8 * 64))
      }
    }
