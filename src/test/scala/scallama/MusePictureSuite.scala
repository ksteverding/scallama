package scallama

import java.io.ByteArrayOutputStream
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.concurrent.TimeUnit
import scala.util.Using
import scallama.Fixtures.ok
import scallama.MadeUpGguf.Meta as Entry
import scallama.gguf.GgufFile
import scallama.model.{Input, MuseGlimmerFixture}
import scallama.sampling.SamplingParams
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role, Tokenizer}
import scallama.tokenizer.templates.MuseGlimmer
import scallama.vision.{ImageInput, MuseVisionFixture}

/** Pictures through a whole Muse Glimmer 1.5 that is made up here: its text model, its encoder and its prompt. */
class MusePictureSuite extends MadeUpStore:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private val marks = Seq("<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|image_start|>", "<|image_end|>")
  // The vocabulary writes a space and a line's end as these two letters.
  private val words = ('!' to '~').map(_.toString) ++ Seq("\u0120", "\u010a")
  private val room = 2048

  private val model: Array[Byte] =
    val fixture = MuseGlimmerFixture.ModelFixture(context = room)
    val vocabulary = marks ++ words
    val tensors = fixture.tensors.map {
      case t if Set("token_embd.weight", "output.weight")(t.name) =>
        t.copy(dims = Seq(vocabulary.length, MuseGlimmerFixture.dim), f32 = Fixtures.randomVector(vocabulary.length * MuseGlimmerFixture.dim, 5L, 0.5f).toSeq)
      case t => t
    }
    MadeUpGguf.bytes(fixture.metadata ++ Seq(
      "tokenizer.ggml.model" -> Entry.Str("gpt2"),
      "tokenizer.ggml.tokens" -> Entry.Strings(vocabulary),
      "tokenizer.ggml.token_type" -> Entry.Ints(marks.map(_ => 3) ++ words.map(_ => 1)),
      "tokenizer.ggml.merges" -> Entry.Strings(Nil),
      "tokenizer.ggml.eos_token_id" -> Entry.Num(0),
    ), tensors)
  private val projector: Array[Byte] =
    MadeUpGguf.bytes(MuseVisionFixture.metadata(MuseGlimmerFixture.dim), MuseVisionFixture.tensors(MuseGlimmerFixture.dim))

  /** Three by two cells of four pixels. */
  private val picture: Array[Byte] =
    val image = java.awt.image.BufferedImage(12, 8, java.awt.image.BufferedImage.TYPE_INT_RGB)
    for x <- 0 until 12; y <- 0 until 8 do image.setRGB(x, y, x * 20 << 16 | y * 30 << 8 | 90)
    val out = ByteArrayOutputStream()
    assert(javax.imageio.ImageIO.write(image, "png", out))
    out.toByteArray

  private def written(root: Path): (Path, Path) =
    (Files.write(root.resolve("model.gguf"), model), Files.write(root.resolve("projector.gguf"), projector))

  private def asking(media: Media*): CompletionRequest =
    CompletionRequest(Prompt.Chat(Seq(Message(Role.User, (if media.isEmpty then "see it?" else s"see ${Message.MediaMark} it?"), media = media))), SamplingParams.Greedy, maxTokens = 3)

  store.test("a picture stands between its marks where the message has it, and the model reads it") { root =>
    val (text, eyes) = written(root)
    Using.resources(GgufFile.open(text), GgufFile.open(eyes)) { (file, encoder) =>
      val prompts = PromptEncoder("muse", Tokenizer.fromGguf(file), Some(MuseGlimmer.fromTemplate(None)), ImageInput.open(encoder, 1000, 1000, 1), None, stableHistory = false, videoRoom = room)
      val inputs = prompts.encode(asking(Media.Image(picture)).prompt).ok.inputs
      val rows = inputs.indices.filterNot(i => inputs(i).isToken)
      assertEquals(rows, rows.head until rows.head + 6)
      val open = Input.token(marks.indexOf("<|image_start|>"))
      val close = Input.token(marks.indexOf("<|image_end|>"))
      assertEquals(Seq(inputs(rows.head - 1), inputs(rows.last + 1)), Seq(open, close))
      assertEquals(inputs.count(_ == open), 1)
    }
    Using.resource(Engine.load(text.toString, EngineOptions(device = Device.Cpu, contextSize = room, projector = Some(eyes.toString)))) { engine =>
      assert(engine.supportsImages)
      assertEquals(engine.unknownParts.lines, Nil)
      assert(engine.noVideo.exists(_.contains("still images only")), engine.noVideo.toString)
      Using.resource(OpenAiServer(engine, java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        val asked = HttpRequest.newBuilder(java.net.URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/models")).build()
        val card  = ujson.read(HttpClient.newHttpClient().send(asked, HttpResponse.BodyHandlers.ofString()).body)("data")(0)
        assertEquals(card("architecture")("input_modalities"), ujson.Arr("text", "image"): ujson.Value)
      }
      val (blank, seen) = (engine.complete(asking())().ok, engine.complete(asking(Media.Image(picture)))().ok)
      // Six rows, two marks and a space more.
      assertEquals(seen.promptTokens - blank.promptTokens, 9)
      assert(seen.completionTokens > 0)
    }
  }

  store.test("a card that has to split the model runs it without the encoder, and says so") { root =>
    assume(Fixtures.hasCuda, "no CUDA device")
    put(root, "registry.ollama.ai/library/made-up-muse/latest", "model" -> model, "projector" -> projector)
    val builder = Fixtures.testJvm("scallama.Main", "run", "made-up-muse", "hi", "--backend", "cuda", "--max-tokens", "2")
    // A split's processor layers need it; the launcher gives it.
    builder.command().add(1, "--add-modules=jdk.incubator.vector")
    builder.environment().put("OLLAMA_MODELS", root.toString)
    builder.environment().put("SCALLAMA_DENSE_CPU_LAYERS", "1")
    val child = builder.start()
    try
      val said = String(child.getInputStream.readAllBytes(), UTF_8)
      assertWaited(child.waitFor(120, TimeUnit.SECONDS), said)
      assert(said.contains("runs without its encoder for images: the card has no room for it"), said)
      assertEquals(child.exitValue(), 0, said)
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit
  }
