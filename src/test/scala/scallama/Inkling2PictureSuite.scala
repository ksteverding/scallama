package scallama

import java.io.ByteArrayOutputStream
import java.lang.foreign.ValueLayout.JAVA_BYTE
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.file.Files
import scala.util.Using
import scallama.Fixtures.ok
import scallama.MadeUpGguf.Meta as Entry
import scallama.gguf.{GgufFile, MetaValue}
import scallama.sampling.SamplingParams
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role}
import scallama.tokenizer.templates.Inkling2
import scallama.vision.Inkling2VisionFixture

/** Pictures through a whole Inkling 2 that is made up here: the tiny looped model, its encoder and its prompt. */
class Inkling2PictureSuite extends MadeUpStore:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")

  private val marks = (Inkling2.frameTokens ++ Seq(Inkling2.User, Inkling2.System, Inkling2.Picture)).distinct
  // The vocabulary writes a space and a line's end as these two letters.
  private val words = ('!' to '~').map(_.toString) ++ Seq("\u0120", "\u010a")

  /** The tiny model with a vocabulary that has the marks and single characters, and how wide its rows are. */
  private val (model, dim) = Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { file =>
    val known = marks ++ words
    val size  = file.metadata("tokenizer.ggml.tokens") match
      case MetaValue.Strs(tokens) => tokens.length
      case other                  => fail(s"no vocabulary: $other")
    val vocabulary = Map(
      "tokenizer.ggml.tokens"       -> Entry.Strings(known ++ (known.length until size).map(i => s"<unused$i>")),
      "tokenizer.ggml.token_type"   -> Entry.Ints(Seq.tabulate(size)(i => if i < marks.length then 3 else 1)),
      "tokenizer.ggml.merges"       -> Entry.Strings(Nil),
      "tokenizer.ggml.eos_token_id" -> Entry.Num(marks.indexOf(Inkling2.EndTurn)),
    )
    val metadata = file.metadata.toSeq.map((key, value) => key -> vocabulary.getOrElse(key, MadeUpGguf.meta(value)))
    val tensors  = file.tensors.values.toSeq.map(t => MadeUpGguf.Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(JAVA_BYTE).toSeq))
    (MadeUpGguf.bytes(metadata, tensors), file.tensor("token_embd.weight").shape.last)
  }

  /** Three by two cells of four pixels. */
  private def picture(blue: Int): Array[Byte] =
    val image = java.awt.image.BufferedImage(12, 8, java.awt.image.BufferedImage.TYPE_INT_RGB)
    for x <- 0 until 12; y <- 0 until 8 do image.setRGB(x, y, x * 20 << 16 | y * 30 << 8 | blue)
    val out = ByteArrayOutputStream()
    assert(javax.imageio.ImageIO.write(image, "png", out))
    out.toByteArray

  private def asking(role: Role, media: Media*): CompletionRequest =
    val shown = Message(role, "see it?" + Message.MediaMark * media.length, media = media)
    CompletionRequest(Prompt.Chat(if role == Role.User then Seq(shown) else Seq(shown, Message(Role.User, "see?"))), SamplingParams.Greedy, maxTokens = 3)

  store.test("the model is loaded with the encoder of its package, says that it takes images and reads them") { root =>
    val text = Files.write(root.resolve("model.gguf"), model)
    val eyes = Files.write(root.resolve("projector.gguf"), MadeUpGguf.bytes(Inkling2VisionFixture.metadata(dim), Inkling2VisionFixture.tensors(dim)))
    Using.resource(Engine.load(text.toString, EngineOptions(device = Device.Cpu, projector = Some(eyes.toString)))) { engine =>
      assert(engine.supportsImages)
      assertEquals(engine.unknownParts.lines, Nil)
      assert(engine.noVideo.exists(_.contains("still images only")), engine.noVideo.toString)
      Using.resource(OpenAiServer(engine, java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        val asked = HttpRequest.newBuilder(java.net.URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/models")).build()
        val card  = ujson.read(HttpClient.newHttpClient().send(asked, HttpResponse.BodyHandlers.ofString()).body)("data")(0)
        assertEquals(card("architecture")("input_modalities"), ujson.Arr("text", "image"): ujson.Value)
      }
      def positions(blues: Int*): Int = engine.complete(asking(Role.User, blues.map(b => Media.Image(picture(b)))*))().ok.promptTokens
      // A picture is a message of its own: who speaks, what follows, its six rows and the end.
      assertEquals(Seq(positions(90), positions(90, 200)).map(_ - positions()), Seq(9, 18))
      val refused = engine.complete(asking(Role.System, Media.Image(picture(90))))()
      assert(refused.left.exists(_.message.contains("of the user and of tools only")), refused.toString)
    }
  }
