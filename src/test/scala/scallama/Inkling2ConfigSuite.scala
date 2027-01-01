package scallama

import java.nio.ByteBuffer
import java.nio.ByteOrder.LITTLE_ENDIAN
import java.nio.charset.StandardCharsets.ISO_8859_1
import java.nio.file.Files
import scallama.MadeUpGguf.Meta
import scallama.backend.KvCacheType
import scallama.gguf.GgufFile
import scallama.model.{Architecture, LoopPassSuite, ModelConfig}
import scallama.model.inkling2.Inkling2Config
import scallama.tokenizer.Tokenizer
import scala.util.{Failure, Success, Try, Using}

/** What a file of the inkling2 loop family says of itself: the family's shape as the
  * reference pass reads it, what the engine reads of every model, and that the engine loads
  * the model and goes on from a text as the reference pass does.
  */
class Inkling2ConfigSuite extends munit.FunSuite:

  test("a looped model is a family the engine knows, and one it does not know it says so"):
    assertEquals(Architecture.parse("inkling2_loop"), Right(Architecture.Inkling2Loop))
    val unknown = Architecture.parse("inkling2_loop2").left.getOrElse("")
    assert(unknown.contains("inkling2_loop"), unknown)

  test("the tiny looped file says what the reference pass reads"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config = Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity)
      assertEquals((config.nEmbd, config.nHead, config.nHeadKv), (64, 4, 2))
      assertEquals((config.headDim, config.nLayer, config.slidingWindow), (16, 8, 8))
      assertEquals((config.coreStart, config.coreEnd, config.nPasses), (2, 6, 3))
      assertEquals((config.gateRank, config.nConv, config.attnResBlockSize), (8, 4, 2))
      assertEquals(config.isSwa.toSeq, Seq(true, true, false, true, true, false, true, false))
      assertEquals((config.nRelative, config.nRelativeExtent), (16, 16))
      assertEquals((config.qkClip, config.relativeClip), (1.5f, 2.0f))
      assertEquals((config.logScaleFloor, config.logScaleAlpha), (4, 0.6f))
      assertEquals((config.rmsEps, config.situBeta, config.situLinearBeta), (1e-5f, 1.5f, 2.5f))
      assertEquals(config.nExpert, 8)
      // The tiny file is uniform: every layer routes to two of its eight experts, each 32
      // wide.
      assertEquals(config.nExpertUsed.toSeq, Seq.fill(config.nLayer)(2))
      assertEquals(config.nFfExp.toSeq, Seq.fill(config.nLayer)(32))
      assertEquals((config.expertWeightsScale, config.finalSoftcap), (2.0f, 4.0f))
      assertEquals((config.vocabPadded, config.vocabUnpadded, config.varying), (384, 300, false))
      assertEquals((config.slotCount, config.nSconvChannels), (16, 192))
      intercept[ArithmeticException](config.copy(nEmbd = 1 << 30).nSconvChannels)
    }

  test("a number that the file gives for every layer is read as the one that it gives once, and each layer has its own"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
      def read(used: Meta, wide: Meta) = LoopPassSuite.changed(tiny) {
        case (key @ "inkling2_loop.expert_used_count", _)          => key -> used
        case (key @ "inkling2_loop.expert_feed_forward_length", _) => key -> wide
      }(file => Inkling2Config.fromGguf(file).fold(msg => fail(msg), identity))
      val once = read(Meta.Num(2), Meta.Num(32))
      val each = read(Meta.Ints(Seq.fill(once.nLayer)(2)), Meta.Ints(Seq.fill(once.nLayer)(32)))
      assertEquals((each.nExpertUsed.toSeq, each.nFfExp.toSeq), (once.nExpertUsed.toSeq, once.nFfExp.toSeq))
      val (used, wide) = (Seq.tabulate(once.nLayer)(1 + _ % 2), Seq.tabulate(once.nLayer)(layer => 32 * (1 + layer % 3)))
      val own = read(Meta.Ints(used), Meta.Ints(wide))
      assertEquals((own.nExpertUsed.toSeq, own.nFfExp.toSeq), (used, wide))
    }

  test("a zero short convolution length is a config error"):
    val key = "inkling2_loop.shortconv.l_cache"
    val bytes = Files.readAllBytes(Inkling2Fixtures.tiny)
    val offset = new String(bytes, ISO_8859_1).indexOf(key)
    assert(offset >= 0)
    // The GGUF value follows the key and its 32-bit type tag.
    val _ = ByteBuffer.wrap(bytes).order(LITTLE_ENDIAN).putInt(offset + key.length + Integer.BYTES, 0)

    val path = Files.createTempFile("inkling2-zero-convolution", ".gguf")
    try
      val _ = Files.write(path, bytes)
      Using.resource(GgufFile.open(path)) { file =>
        assertEquals(file.get[Int](key), Some(0))
        assert(Inkling2Config.fromGguf(file).isLeft)
        assertEquals(Inkling2Config.fromGguf(file).left.toOption, Some("shortconv.l_cache must be between 2 and 64"))
      }
    finally Files.delete(path)

  test("the engine's reading of the looped file keeps a slot for every visit"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.architecture, Architecture.Inkling2Loop)
      assertEquals((config.vocabSize, config.trainedContext), (300, 64))
      assertEquals(config.attention.length, 16)
      assert(config.attention.forall(_.kvHeads == 2))
      assert(config.remembers)
      assertEquals(config.experts.map(_.used), Some(2))
    }

  // The card's engine is asked the same in `cuda.LoopPassCudaSuite`.
  test("the engine loads a looped model on the processor and goes on from a text like the reference"):
    assertEquals(Inkling2Fixtures.continued(Device.Cpu, "hello world", 8), Inkling2Fixtures.continuedByReference(Device.Cpu, "hello world", 8))

  test("a looped model is refused at load when an ordinary token names the first row of padding"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
      LoopPassSuite.changed(tiny) {
        case (key @ "tokenizer.ggml.tokens", Meta.Strings(tokens)) => key -> Meta.Strings(tokens :+ "mint")
        case (key @ "tokenizer.ggml.token_type", Meta.Ints(types)) => key -> Meta.Ints(types :+ 1)
      } { file =>
        val tokenizer = Tokenizer.fromGguf(file)
        assertEquals(tokenizer.encode("mint", parseSpecial = false).toList, List(300))
        assert(!tokenizer.isSpecial(300))
        Try(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu))) match
          case Failure(error: IllegalArgumentException) =>
            for text <- Seq("tokenizer", "301", "300") do assert(error.getMessage.contains(text), error.getMessage)
          case Failure(error) => throw error
          case Success(engine) =>
            val result = Using.resource(engine)(_.nextTokenLogProbs(Prompt.Raw("mint"), 1))
            fail(s"the model loaded with 301 tokens for 300 rows and read 'mint' as $result")
      }
    }

  test("an 8-bit cache asked for by name is refused in one line, before a device is opened"):
    val refused = intercept[IllegalArgumentException](Engine.load(Inkling2Fixtures.tiny.toString, EngineOptions(device = Device.Cpu, kvCacheType = KvCacheType.Q8)))
    assert(Messages.text(refused).endsWith("is a looped model, whose keys and values are kept in the native format only: leave --kv-cache q8 out"), refused.getMessage)

