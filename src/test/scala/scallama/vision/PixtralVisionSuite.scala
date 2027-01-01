package scallama.vision

import java.lang.foreign.Arena
import scala.util.Using
import scallama.{CardSuite, Encoded, ExpertFixture, Fixtures, MadeUpGguf, NemoPictureSuite, Prepared, Prompt, PromptEncoder, SourceRows}
import scallama.Fixtures.ok
import scallama.backend.{Backend, CpuBackend, KvCacheType, StartProgress}
import scallama.cuda.CudaBackend
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{Architecture, Input, Reading, Transformer}
import scallama.tokenizer.{Media, Message, Role}

class PixtralVisionSuite extends CardSuite:
  import PixtralFixture.*
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private val stages = Vector("pixels", "patches", "normalized", "q", "k", "block0", "block1", "merged", "projected", "rows")
  private val tolerance = 1e-5f

  private def difference(actual: Array[Float], reference: Array[Float]): Float =
    assertEquals(actual.length, reference.length)
    assert(actual.forall(_.isFinite))
    actual.indices.iterator.map(i => Math.abs(actual(i) - reference(i))).max

  private def check(actual: Array[Float], reference: Array[Float], label: String, within: Float = tolerance): Float =
    val error = difference(actual, reference)
    assert(error <= within, s"$label maximum absolute difference $error")
    error

  private def traces(backend: Backend): Vector[Map[String, Array[Float]]] =
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val vision = PixtralVision(file)
      val encoder = PixtralEncoder(vision, backend)
      images.zipWithIndex.map { (image, i) =>
        val seen = Map.newBuilder[String, Array[Float]]
        val prepared = vision.prepared(image, i.toString)
        val projected = encoder.trace(prepared) { (name, values) => seen.addOne(name -> values.clone()): Unit }
        val trace = seen.result()
        assertEquals(trace.keySet, stages.toSet)
        assertEquals(projected.toSeq, trace("rows").toSeq)
        assertEquals(projected.length, prepared.tokens * 32)
        trace
      }
    }

  test("processor pixels, patches, first rotated heads, both blocks, merger and picture rows agree with the reference") {
    val actual = Using.resource(CpuBackend())(traces)
    assertEquals(actual.size, 3)
    for i <- actual.indices do
      val errors = stages.map(stage => check(actual(i)(stage), expected(i, stage), s"image $i $stage"))
      println(s"Pixtral image $i maximum absolute errors ${stages.zip(errors).map((s, e) => s"$s=$e").mkString(" ")}")
  }

  test("a picture already in whole cells keeps its values, each patch by channel, row and column") {
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val vision = PixtralVision(file)
      val image = Image(8, 4, Array.tabulate(96)(i => (i * 37).toByte))
      val pixels = vision.pixels(vision.prepared(image, "whole"))
      val mean = Vector(0.48145466, 0.4578275, 0.40821073)
      val std = Vector(0.26862954, 0.26130258, 0.27577711)
      val expected = for row <- 0 until 2; column <- 0 until 4; c <- 0 until 3; y <- 0 until 2; x <- 0 until 2 yield
        val value = image.rgb(((row * 2 + y) * 8 + column * 2 + x) * 3 + c) & 255
        ((value / 255.0 - mean(c)) / std(c)).toFloat
      check(pixels, expected.toArray, "pixels", 1e-6f): Unit
    }
  }

  /** A negative part stands for a picture. Include the complete settings prefix. */
  private def prepare(encoder: PromptEncoder, example: Example): Encoded =
    val body = example.parts.dropWhile(_ != 3).tail.dropRight(1)
    val tokenizer = NemoPictureSuite.tokenizer
    val text = body.map(id => if id < 0 then Message.MediaMark else tokenizer.decode(Array(id))).mkString
    val files = body.collect { case id if id < 0 => Media.Image(NemoPictureSuite.png(images(-1 - id))) }
    val prompt = Prompt.Chat(Seq(Message(Role.User, text, media = files)))
    val encoded = encoder.encode(prompt).ok
    val settings = Input.tokens(tokenizer.encode("""[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"""))
    assertEquals(encoded.inputs.slice(1, settings.length + 1).toSeq, settings.toSeq)
    val inputs = encoded.inputs
    val pictures = encoded.sources.collect { case (id, Prepared.Picture(image, _)) => id -> image }.toMap
    assertEquals(pictures.size, files.size)
    val ids = inputs.map(_.fold(identity) { (id, row) =>
      assertEquals(id.reading, Reading.InOrder)
      val columns = pictures(id).columns
      if row % (columns + 1) == columns then 12 else 10
    })
    assertEquals(ids.toVector, example.ids, example.name)
    encoded

  private def logits(backend: Backend): Unit = withDecoder { file =>
    val model = Transformer(backend, file, maxBatch = 5)
    NemoPictureSuite.withVision { (encoder, vision) =>
      val cache = SourceRows(Some(vision.encoder(backend)), None)
      assertEquals(prompts.map(_.name).sorted, Vector("around", "nonsquare", "one", "two"))
      for example <- prompts do
        val prompt = prepare(encoder, example)
        val inputs = prompt.inputs
        val sources = cache.of(prompt.sources, inputs, cancelled = false)
        val answers = example.logits.grouped(model.config.vocabSize).toVector
        assertEquals(answers.size, inputs.length)
        val errors = Using.resource(model.newSession(64)) { session =>
          inputs.indices.map(i => check(session.eval(Array(inputs(i)), sources), answers(i), s"${example.name} position $i"))
        }
        val batched = Using.resource(model.newSession(64)) { session =>
          check(session.eval(inputs, sources), answers.last, s"${example.name} batched")
        }
        println(s"Pixtral ${example.name} maximum absolute logit error ${batched.max(errors.max)}")
        // The break is a copy made before quantization. A decoder lookup at the same ID
        // must be distinguishable from the row supplied by the projector.
        val at = example.ids.indexOf(12)
        assert(at >= 0 && !inputs(at).isToken)
        val wrong = inputs.take(at) :+ Input.token(12)
        Using.resource(model.newSession(64)) { session =>
          val error = difference(session.eval(wrong, sources), answers(at))
          assert(error > tolerance, clues(example.name, at, error))
        }
    }
  }

  test("the processor reads all four prompts and matches every logit at each picture, separator and text position") {
    Using.resource(CpuBackend())(logits)
  }

  test("exact CUDA agrees with the processor at every encoder stage and with the reference at every decoder position") {
    assume(Fixtures.hasCuda, "no CUDA device")
    val cpu = Using.resource(CpuBackend())(traces)
    Using.resource(CudaBackend(exact = true, kvCacheType = KvCacheType.Native)) { gpu =>
      val actual = traces(gpu)
      for i <- cpu.indices; stage <- stages do check(actual(i)(stage), cpu(i)(stage), s"image $i $stage"): Unit
      logits(gpu)
    }
  }

  /** One Q8_0 block needs 32 inputs. Widen the tower and repeat the gains, patch kernel
    * and merger, keeping those three in F32 just as in Nano's projector.
    */
  private def packed(other: GgufFile => Backend, within: Float): Unit =
    val fields = metadata.toMap.updated("clip.vision.embedding_length", MadeUpGguf.Meta.Num(32))
    val weights = Using.resource(Arena.ofConfined()) { arena =>
      tensors.map { t =>
        val merger = t.name == "mm.patch_merger.weight"
        val dims = if merger then Seq(32, 128) else t.dims.map(d => if d == 16 then 32 else d)
        if dims.length == 2 && !merger then
          val q = ExpertFixture.quantized(t.name, IArray.from(dims), GgmlType.Q8_0, t.name.hashCode.toLong, arena)
          ExpertFixture.stored(q).head
        else t.copy(dims = dims, f32 = Vector.tabulate(dims.product)(i => t.f32(i % t.f32.size)))
      }
    }
    MadeUpGguf.withFile(fields.toSeq, weights) { file =>
      val vision = PixtralVision(file)
      Using.resources(CpuBackend(), other(file)) { (cpu, backend) =>
        val plain = vision.encoder(cpu)
        val stored = vision.encoder(backend)
        for image <- images :+ images.head.cropped(0, 0, 4, 4) do
          val input = vision.prepared(image, "packed")
          val rows = plain.encode(input)
          assert(rows.take(32).exists(_ != 0f))
          check(stored.encode(input), rows, s"Q8_0 ${image.width} x ${image.height}", within): Unit
      }
    }

  test("mapped Q8_0 products give the decoded processor's rows") {
    packed(file => CpuBackend.forModel(Architecture.NemoChonk, file, KvCacheType.Native, StartProgress.Silent), tolerance)
  }

  test("fast CUDA produces the processor's projected rows and separators with Q8_0 matrices") {
    assume(Fixtures.hasCuda, "no CUDA device")
    packed(_ => CudaBackend(), 1e-2f)
  }
