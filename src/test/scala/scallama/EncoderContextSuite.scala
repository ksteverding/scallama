package scallama

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.file.{Files, Path}
import java.util.Base64
import scala.concurrent.duration.*
import scala.util.Using
import scallama.model.ModelStore

/** Opt-in because a full BGE attention span on the processor evaluates 8192² pairs per head. */
class EncoderContextSuite extends munit.FunSuite:
  override val munitTimeout = 90.minutes

  test("bge-m3 truncates at 8192 positions and matches the runner at its last learned position") {
    assume(sys.env.get("SCALLAMA_ENCODER_LONG").contains("1"), "set SCALLAMA_ENCODER_LONG=1 for the full-context processor pass")
    val name = "bge-m3"
    val path = ModelStore.resolve(name).toOption
    assume(path.nonEmpty, "bge-m3 is absent")
    val ref = ujson.read(Files.readString(Path.of("tools/measure/fixtures/encoders/bge-m3-context.json")))
    assertEquals(path.get.getFileName.toString, ref("gguf").str.replace(':', '-'))
    val card = sys.env.get("SCALLAMA_ENCODER_CUDA").contains("1")
    if card then assert(Fixtures.hasCuda, "SCALLAMA_ENCODER_CUDA=1 needs a CUDA device")
    val options = EngineOptions(device = if card then Device.Auto else Device.Cpu, contextAsFits = true)
    Using.resource(Engine.load(name, options)) { engine =>
      if card then assert(engine.backendName.startsWith("cuda:"), engine.backendName)
      val word = ref("word").str + " "
      val count = ref("repetitions").num.toInt
      assertEquals(engine.slotContext, count + 2)
      assertEquals(engine.tokenizer.encode(word * count).toVector, Vector.fill(count)(ref("token").num.toInt))
      val over = word * (count + 1)
      assertEquals(engine.embed(over), Left(Rejection.ContextOverflow(8193, 8192)))
      val full = engine.embedAll(Seq(over), truncate = true).fold(r => fail(r.message), _.head)
      assertEquals((full.tokens, full.vector.length), (8192, 1024))
      val bytes = ByteBuffer.wrap(Base64.getDecoder.decode(ref("f32le").str)).order(ByteOrder.LITTLE_ENDIAN)
      val reference = Array.fill(bytes.remaining / 4)(bytes.getFloat())
      val width = full.vector.length
      assertEquals(reference.length, width)
      val norm = math.sqrt(dot(full.vector, 0, full.vector, 0, width))
      val cosine = dot(reference, 0, full.vector, 0, width) / (norm * math.sqrt(dot(reference, 0, reference, 0, width)))
      assertEqualsDouble(norm, 1, 1e-5)
      assert(cosine >= 0.999, s"full-context cosine $cosine")
      if card then
        val exact = engine.embed(word * count).fold(r => fail(r.message), identity)
        assertEquals(exact.vector.toVector, full.vector.toVector)
        Using.resource(Engine.load(name, options.copy(device = Device.Cpu))) { processor =>
          val cpu = processor.embed(word * count).fold(r => fail(r.message), _.vector)
          val similarity = dot(cpu, 0, full.vector, 0, width) / (norm * math.sqrt(dot(cpu, 0, cpu, 0, width)))
          assert(similarity >= 0.999, s"processor/card full-context cosine $similarity")
          println(f"bge-m3 8192-token processor/card cosine $similarity%.8f")
        }
      assertEquals(engine.encoderCpuFallbacks, 0L)
      println(f"bge-m3 8192-token cosine $cosine%.8f")
    }
  }
