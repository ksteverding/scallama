package scallama

import scallama.model.{Input, Reading, SourceId}
import Fixtures.ok
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role}
import scallama.vision.{Gemma4Vision, Image, Lfm2Vision, Qwen3Vision, Size}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import scala.concurrent.duration.Duration
import scala.util.Using

/** Image input: preparation of images, their place among the tokens, and a model that sees. */
class VisionSuite extends munit.FunSuite:
  import VisionSuite.disc
  override val munitTimeout = Duration(5, "min")

  private def pattern(w: Int, h: Int): Image =
    Image(w, h, Array.tabulate(w * h * 3) { i =>
      val (x, y) = (i / 3 % w, i / 3 / w)
      (i % 3 match
        case 0 => x * 7 + y * 13
        case 1 => x * x + 3 * y
        case _ => x * y * 5 + 40
      ).toByte
    })

  private def bytes(hex: String): Array[Byte] = hex.grouped(2).map(Integer.parseInt(_, 16).toByte).toArray

  // Reference values from Pillow 12.1 (Image.resize with BICUBIC) on the same pattern.
  private val shrunk = bytes(
      "0e032b1d0b322e1e3a3e3c434e644e5f9c5c6fb6647f256d8f73789fb464af4354c0a562d1536aeb7e73d24f7c767c832b0a323a12524b25755b439e" +
      "6b6baa7ca39a8cbd839c2c71ac7a95bcbb91cd4a5ee6ac6def5a947f859921566614838a49113b581975692cbe794aa989724d9aaa6aaac489ba337d" +
      "cc8167e4c282eb518dabb3744361a1138c7a285d743b8a8e67184376209e8733aa975152a77997b8b080c8cd72df3a8be9878aa9cd6842598913ba7d" +
      "22688c39936e4a647f599185851f4d9427aaa53a4eb55897c5807adbb97cf3bb8abd3c803e94751090741e507136c58047707b579968686b89779896" +
      "a3255cb22d98c3406ad85e7fee867dd3c69e7272911e347e1aa08833728344518255ae6e65668b75a37086717b959e72c12c65d23485eb478ad16572" +
      "718d8b1ecc92177b9f2f3b7b42a672527c7e625f9a737e81834c7693ae8aa47881b3a560ea336de83b70704e7c1c6c8c14947f2dd47f40867c504279" +
      "60ad7170836f806584918886a15579b1b577c28074d5b0709d3a773f429312556a2a738b3d9c744ed3885e6b716e4b737eb48f8e8a9b9e6c72af8f87" +
      "bf5c74cfba76e87d62d0607d1041692249933a5c784a7a665aa4776bca7e7b2a768b576e9bbba2ab9173bb735fcc9693dc685fef6a85b37879324687"
  )
  private val enlarged = bytes(
      "0000280100280601280a03270e0527130827170c271b10261f1526231b262822262c2925303125343a253843253d4d254158244564244a72244d7b24" +
      "0301280501290a02290e042a12062b17092c1b0d2c1f112d23162e271c2f2c2330302a30343231383b323c4433414e344559344965354e7336517c36" +
      "0b03280e032a13042d17062f1b0832200b35240f3828133a2c183d301e40352543392c463d3448413d4b45464e4a50514e5b535267565775595a7e5b" +
      "12052816052b1b06301f0834230a39280d3d2c1142301546341a4b38204f3d2754412e5845365d493f614d486652526a565d6f5a69735f777862807b" +
      "1a06271d062b2207322609392a0b3f2f0e4533124b3716513b1b583f215e442864482f6a4c377150407754497d5953835d5e89616a9066789769819c" +
      "21082724082c2909352d0b3d310d4536104d3a14553e185d421d6546236d4b2a754f317d53398457428c5b4b9460559c6460a3686cac6d7ac17083ce" +
      "290a272c0a2d310b38350d42390f4b3e125542165f461a684a1f724e257c532c8557338f5b3b985f44a2634dac6857b96c62c6706ecd757cba7885ae" +
      "300b26330b2e380c3b3c0e4640105245135d4917684d1b7451207f55268a5a2d965e34a1623cad6645b76a4ec66f58dd7363f7776ff67c7d6e7f861f" +
      "380d263b0d2f400e3e44104b4812584d1565511972551d7f59228c5d2899622fa66636b36a3ec16e47db7250d8775aa37b65a47f71af847f42878802" +
      "3f0f26420f304710414b124f4f145e54176d581b7c5c1f8b602499642aa86931b76d38c57140d57549fa7952d47e5c338267098673298b81338e8a38" +
      "4711264a11314f12445314545716655c1975601d866421966826a76c2cb77133c7753ae57942f97d4bba81546b865e1e8a69108e752b938348968c59" +
      "4e12265112315613465a15595e176b631a7d671e8f6b22a26f27b4732dc67834d97c3bf28043f1844c6588550b8d5f2e916a469576589a846d9d8d78" +
      "5714255a14325f154a63175e6719726c1c8670209b7424af7829c37c2fda8136f4853dc18945618d4e3691572e96614e9a6c659e7879a38690a68f9d" +
      "5b15255e153363164b6718616b1a76701d8b7421a07825b67c2acb8030e48537ff893ea28d460b914f2095584c9a62609e6d75a2798aa787a2aa90b0"
  )

  test("resizing agrees with Pillow's bicubic filter, shrinking and enlarging") {
    for (image, w, h, expected) <- Seq((pattern(37, 23), 16, 10, shrunk), (pattern(12, 8), 20, 14, enlarged)) do
      val actual = image.resized(w, h)
      assertEquals((actual.width, actual.height), (w, h))
      // Pillow works in fixed point, so a value may differ by one.
      val worst = actual.rgb.indices.map(i => Math.abs((actual.rgb(i) & 0xff) - (expected(i) & 0xff))).max
      assert(worst <= 1, s"largest difference $worst")
  }

  test("an image file is decoded with its colours in place") {
    val picture = new java.awt.image.BufferedImage(3, 2, java.awt.image.BufferedImage.TYPE_INT_RGB)
    picture.setRGB(0, 0, 0xff0000)
    picture.setRGB(2, 1, 0x0000ff)
    val out = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    val image = Image.decode(out.toByteArray).ok
    assertEquals((image.width, image.height), (3, 2))
    assertEquals(image.rgb.take(3).toSeq, Seq[Byte](-1, 0, 0))
    assertEquals(image.rgb.takeRight(3).toSeq, Seq[Byte](0, 0, -1))
    assert(Image.decode("not an image".getBytes).isLeft)
  }

  test("an image over the pixel budget is read at a reduced sampling, not refused") {
    val picture = new java.awt.image.BufferedImage(4, 3, java.awt.image.BufferedImage.TYPE_INT_RGB)
    picture.setRGB(1, 1, 0x00ff00)
    val out = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    val file = out.toByteArray
    val reduced = Image.decode(file, 11).ok
    assert(reduced.width.toLong * reduced.height <= 11, (reduced.width, reduced.height))
    assertEquals(Image.decode(file, 12).ok.width, 4)
  }

  test("inputs are tokens or rows of a source, and a pass never ends inside an image") {
    val (picture, sound) = (SourceId(7, Reading.Together), SourceId(7, Reading.InOrder))
    assert(picture != sound && picture.reading == Reading.Together && sound.reading == Reading.InOrder)
    assertEquals(Input.token(42).fold(identity)((_, _) => -1), 42)
    assertEquals(Input.row(picture, 300).fold(_ => Option.empty[(SourceId, Int)])((source, row) => Some((source, row))), Some((picture, 300)))
    assertEquals(Input.row(sound, SourceId.MaxRows - 1).source, Some(sound))
    assertEquals(Input.token(5).source, None)
    // Only a source that is not read in order holds its rows together.
    assertEquals(Input.row(picture, 0).block, Some(picture))
    assertEquals(Input.row(sound, 0).block, None)
    intercept[IllegalArgumentException](Input.row(picture, SourceId.MaxRows))
    intercept[IllegalArgumentException](Input.token(-1))

    val image  = Array.tabulate(10)(Input.row(SourceId(3, Reading.Together), _))
    val other  = Array.tabulate(4)(Input.row(SourceId(4, Reading.Together), _))
    val inputs = Input.tokens(Array(5, 6, 7)) ++ image ++ other ++ Input.tokens(Array(8, 9))
    assertEquals(Input.passLength(inputs, 0, 100), inputs.length)
    assertEquals(Input.passLength(inputs, 0, 2), 2)
    assertEquals(Input.passLength(inputs, 0, 3), 3)   // ends right before the image
    assertEquals(Input.passLength(inputs, 0, 8), 3)   // would end inside it
    assertEquals(Input.passLength(inputs, 3, 4), 10)  // the image comes first: all of it
    assertEquals(Input.passLength(inputs, 3, 10), 10) // ends between the two images
    assertEquals(Input.passLength(inputs, 3, 12), 10)
    assertEquals(Input.passLength(inputs, 13, 2), 4)
    assertEquals(Input.passLength(inputs, 17, 1), 1)
    // Sound is read in order, so a pass may end inside it.
    val heard = Input.tokens(Array(1, 2)) ++ Array.tabulate(10)(Input.row(sound, _)) ++ Input.tokens(Array(3))
    assertEquals(Input.passLength(heard, 0, 6), 6)
  }

  test("runs of equal neighbours") {
    import scallama.{chained, runs, Stretch}
    assertEquals(IndexedSeq("a", "a", "b", "a").runs, List(Stretch("a", 0, 2), Stretch("b", 2, 3), Stretch("a", 3, 4)))
    assertEquals(IndexedSeq.empty[Int].runs, Nil)
    // Neighbours that follow one another become one, however long the chain is.
    def chain(xs: Seq[(Int, Int)]) = xs.chained((before, after) => before(1) == after(0))((whole, next) => (whole(0), next(1)))
    assertEquals(chain(Seq((0, 3), (3, 5), (5, 9), (12, 14), (14, 15), (20, 21))), Vector((0, 9), (12, 15), (20, 21)))
    assertEquals(chain(Seq((0, 3))), Vector((0, 3)))
    assertEquals(chain(Seq.empty[(Int, Int)]), Vector.empty)
  }

  private val Model = "gemma4:12b"
  private lazy val projector = scallama.model.ModelStore.projector(Model).map(scallama.gguf.GgufFile.open)

  test("images are resized to whole patches within the model's limits") {
    assume(projector.isDefined, s"model $Model is not available locally")
    val vision = Gemma4Vision(projector.get)
    assertEquals(vision.patch, 48)
    assertEquals(vision.targetSize(640, 488), Size(624, 480))
    // too small: enlarged to at least 70 patches; too large: reduced to at most 1,120
    val Size(sw, sh) = vision.targetSize(100, 100)
    assert(sw % 48 == 0 && sw == sh && sw / 48 * (sh / 48) >= 70, (sw, sh))
    val Size(lw, lh) = vision.targetSize(4000, 3000)
    assert(lw % 48 == 0 && lh % 48 == 0 && lw / 48 * (lh / 48) <= 1120 && lw / 48 * (lh / 48) > 1000, (lw, lh))
    assert(Math.abs(lw.toDouble / lh - 4.0 / 3) < 0.05)
    val capped = Gemma4Vision(projector.get, 1016).targetSize(4000, 3000)
    assert(capped.width / 48 * (capped.height / 48) <= 1016)
  }

  test("Gemma 4 resizes an extreme aspect ratio within its patch limit") {
    assume(projector.isDefined, s"model $Model is not available locally")
    val vision = Gemma4Vision(projector.get)
    for (w, h) <- Seq((60000, 32), (32, 60000), (9600, 32), (32, 9600)) do
      val Size(tw, th) = vision.targetSize(w, h)
      val patches      = tw / vision.patch * (th / vision.patch)
      assert(patches <= vision.maxTokens, s"$w x $h became $tw x $th, $patches patches")
  }

  private val Omni = "d1-omni:600m"
  private lazy val omniProjector = scallama.model.ModelStore.projector(Omni).map(scallama.gguf.GgufFile.open)

  test("D1 Omni reads an extreme aspect ratio on the CPU backend within its buffers") {
    assume(omniProjector.isDefined, s"model $Omni is not available locally")
    val eyes = Lfm2Vision(omniProjector.get)
    for (w, h) <- Seq((9600, 32), (32, 9600)) do
      val Size(tw, th) = eyes.targetSize(w, h)
      assert(tw / eyes.cell * (th / eyes.cell) <= eyes.maxTokens, s"$w x $h became $tw x $th")
    val picture  = Image(9600, 32, Array.tabulate(9600 * 32 * 3)(i => (i % 251).toByte))
    val prepared = eyes.prepared(picture, "extremely-wide")
    Using.resource(scallama.backend.CpuBackend()) { backend =>
      val rows = eyes.encoder(backend).encode(prepared)
      assertEquals(rows.length, prepared.tokens * eyes.dim)
    }
    assertEquals(eyes.parts(Size(picture.width, picture.height)).map(eyes.rowsOf).sum, prepared.tokens)
    assert(prepared.tokens <= eyes.maxTokens, s"${picture.width} x ${picture.height} became ${prepared.tokens} rows")
  }

  test("a model answers questions about images, directly and over HTTP") {
    assume(projector.isDefined && Fixtures.hasCuda, s"needs a CUDA device and $Model")
    Using.resource(Engine.load(Model, EngineOptions(parallel = 2))) { engine =>
      assert(engine.supportsImages)
      def ask(question: String, image: Array[Byte]): CompletionResult =
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Image(image)))))
        engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 30))().ok
      val red = ask("What colour is the disc? Answer with one word.", disc(400, 0xe00000, 0xffffff))
      assert(red.text.toLowerCase.contains("red"), red.text)
      // 400 pixels are 8 patches a side, enlarged to the minimum of 70 patches: 9 by 9
      assert(red.promptTokens > 81 && red.promptTokens < 81 + 40, red.promptTokens)
      val blue = ask("What colour is the disc? Answer with one word.", disc(400, 0x0000e0, 0xffffff))
      assert(blue.text.toLowerCase.contains("blue"), blue.text)
      // The same image again is found in the cache; a different one is not.
      val again = ask("What colour is the disc? Answer with one word.", disc(400, 0x0000e0, 0xffffff))
      assertEquals(again.cachedTokens, again.promptTokens - 1)
      assertEquals(again.text, blue.text)

      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        val url  = "data:image/png;base64," + java.util.Base64.getEncoder.encodeToString(disc(300, 0x00c000, 0x000000))
        def post(content: String): HttpResponse[String] =
          HttpClient.newHttpClient().send(
            HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/chat/completions"))
              .POST(HttpRequest.BodyPublishers.ofString(s"""{"messages":[{"role":"user","content":$content}],"temperature":0,"max_tokens":30}""")).build(),
            HttpResponse.BodyHandlers.ofString(),
          )
        val seen = post(s"""[{"type":"text","text":"What colour is the disc? Answer with one word."},{"type":"image_url","image_url":{"url":"$url"}}]""")
        assertEquals(seen.statusCode, 200, seen.body)
        assert(ujson.read(seen.body)("choices")(0)("message")("content").str.toLowerCase.contains("green"), seen.body)
        assertEquals(post("""[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]""").statusCode, 400)
        assertEquals(post("""[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]""").statusCode, 400)
      }
    }
  }

  // A test for each model: one that is missing is a skip of its own and hides no other.
  for model <- Seq("gemma4:e2b", "nemotron-3.5-bolt:e4b", "lfm3-vl:2b", "qwen3.5:latest") do
    test(s"$model sees through an encoder of its own") {
      assume(scallama.model.ModelStore.resolve(model).isRight, s"model $model is not available locally")
      assume(Fixtures.hasCuda, "no CUDA device")
      Using.resource(Engine.load(model)) { engine =>
        assert(engine.supportsImages)
        def colourOf(colour: Int) =
          val question = Message(Role.User, Message.MediaMark + "What colour is the disc? Answer with one word.", media = Seq(Media.Image(disc(300, colour, 0x000000))))
          engine.complete(CompletionRequest(Prompt.Chat(Seq(question)), scallama.sampling.SamplingParams.Greedy, maxTokens = 8))().ok.text.toLowerCase
        assert(colourOf(0x00c000).contains("green"), model)
        assert(colourOf(0xd00000).contains("red"), model)
      }
    }

  private val Qwen = "qwen3-vl:4b"
  private lazy val qwenProjector = scallama.model.ModelStore.projector(Qwen).map(scallama.gguf.GgufFile.open)

  test("Qwen3-VL: image sizes, and which axis each rotary pair turns by") {
    assume(qwenProjector.isDefined, s"model $Qwen is not available locally")
    val vision = Qwen3Vision(qwenProjector.get, 1280, 256)
    assertEquals(vision.cell, 32)
    assertEquals(vision.deepstack.toSeq, Seq(5, 11, 17))
    assertEquals(Qwen3Vision(qwenProjector.get).targetSize(640, 488), Size(640, 480))
    for (w, h) <- Seq((640, 488), (64, 64), (4000, 3000), (3000, 200), (33, 2000)) do
      val Size(tw, th) = vision.targetSize(w, h)
      val tokens   = tw / 32 * (th / 32)
      assert(tw % 32 == 0 && th % 32 == 0 && tokens <= 1280 && (tokens >= 256 || tw == 32 || th == 32), s"$w x $h became $tw x $th")
    // Limits that coincide still give a size within them.
    val Size(ew, eh) = Qwen3Vision(qwenProjector.get, 300, 300).targetSize(640, 488)
    assert(ew / 32 * (eh / 32) <= 300, (ew, eh))

    val config = scallama.model.ModelConfig.fromGguf(scallama.gguf.GgufFile.open(scallama.model.ModelStore.resolve(Qwen).toOption.get))
    val axes   = config.ropeAxes.get
    assertEquals(axes.length, 64)
    assertEquals(axes.take(6).toSeq, Seq(0, 1, 2, 0, 1, 2))
    assertEquals((0 to 2).map(axis => axes.count(_ == axis)), Seq(24, 20, 20))
    assertEquals(axes.drop(60).toSeq, Seq(0, 0, 0, 0))
    assertEquals((config.deepstack, config.inputWidth), (3, 4 * config.dim))
  }

  test("Qwen3-VL and Qwen3.5 map every rotary pair to its reference axis") {
    // apply_interleaved_mrope on rows labelled T/H/W in Transformers v4.57.1 (VL)
    // and v5.3.0 (3.5). A GGUF pads the three section sizes with a fourth zero.
    def labels(headDim: Int, sections: IArray[Int]) =
      scallama.model.ModelConfig.interleavedAxes(headDim, sections).map("THW".charAt).mkString
    assertEquals(labels(128, IArray(24, 20, 20, 0)), "THW" * 20 + "TTTT")
    // The 9B rotates the first 64 of 256 components. The reference assigns axes
    // only to those 32 pairs and passes the remaining 192 components through.
    val qwen35 = labels(256, IArray(11, 11, 10, 0))
    assertEquals(qwen35.length, 128)
    assertEquals(qwen35.take(32), "THW" * 10 + "TH")
  }

  test("Qwen3-VL answers questions about images, including where things are") {
    assume(qwenProjector.isDefined && Fixtures.hasCuda, s"needs a CUDA device and $Qwen")
    Using.resource(Engine.load(Qwen, EngineOptions(parallel = 2))) { engine =>
      assert(engine.supportsImages && !engine.supportsAudio)
      def ask(question: String, image: Array[Byte]): CompletionResult =
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Image(image)))))
        engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 400))().ok
      def answer(r: CompletionResult): String = r.text.substring(r.text.indexOf("</think>") + 1).toLowerCase
      val red = ask("What colour is the disc? Answer with one word.", disc(400, 0xe00000, 0xffffff))
      assert(answer(red).contains("red"), red.text)
      // enlarged to the minimum of 256 rows: 16 by 16
      assert(red.promptTokens > 256 && red.promptTokens < 256 + 40, red.promptTokens)
      assertEquals(ask("What colour is the disc? Answer with one word.", disc(400, 0xe00000, 0xffffff)).cachedTokens, red.promptTokens - 1)

      // Left and right can only be told apart with the positions of the rows in the picture.
      val picture = new java.awt.image.BufferedImage(640, 320, java.awt.image.BufferedImage.TYPE_INT_RGB)
      val g       = picture.createGraphics()
      g.setColor(java.awt.Color.WHITE); g.fillRect(0, 0, 640, 320)
      g.setColor(java.awt.Color.GREEN); g.fillRect(60, 80, 160, 160)
      g.setColor(java.awt.Color.BLUE); g.fillOval(420, 80, 160, 160)
      g.dispose()
      val out = new java.io.ByteArrayOutputStream
      javax.imageio.ImageIO.write(picture, "png", out)
      val left = ask("Which shape is on the left, the square or the circle? Answer with one word.", out.toByteArray)
      assert(answer(left).contains("square") && !answer(left).contains("circle"), left.text)
      val colour = ask("What colour is the shape on the right? Answer with one word.", out.toByteArray)
      assert(answer(colour).contains("blue"), colour.text)
    }
  }

  test("MiMo lists image input and reads the route on a rail ticket") {
    val name = "mimo-v2.6:9b"
    val model = scallama.model.ModelStore.stored.find(_.name == name)
    assume(model.flatMap(_.projector).isDefined && Fixtures.hasCuda, s"needs a CUDA device and $name with its projector")
    val listed = ListCommand.described(model.get)
    assert(listed.images, listed.described)
    Using.resource(Engine.load(name)) { engine =>
      val ticket = Using.resource(getClass.getResourceAsStream("/smolvlm/ticket-a.png"))(_.readAllBytes())
      val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + "Where is this ticket from and to?", media = Seq(Media.Image(ticket)))))
      val reply = engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 80))().ok
      assertEquals(engine.supportsImages, listed.images)
      assert("(?is).*\\bPARIS\\b.*\\bROME\\b.*".r.matches(reply.text), reply.text)
    }
  }

  test("Gemma 3: text, with the tokens of its vocabulary, and images") {
    val name = "gemma3:4b"
    assume(scallama.model.ModelStore.projector(name).isDefined && Fixtures.hasCuda, s"needs a CUDA device and $name")
    Using.resource(Engine.load(name)) { engine =>
      // The ids of the model's published chat format.
      val turn = engine.tokenizer.encode("<start_of_turn>user\nHello there<end_of_turn>\n<start_of_turn>model\n")
      assertEquals(turn.toSeq, Seq(105, 2364, 107, 9259, 993, 106, 107, 105, 4368, 107))
      val mixed = "Hello, wörld!  It's 3.14 — naïve café 日本語\n\n\n<b>x</b>\t}'"
      assertEquals(engine.tokenizer.decode(engine.tokenizer.encode(mixed)), mixed)

      val plain = engine.complete(CompletionRequest(Prompt.Chat(Seq(Message(Role.System, "Answer in one word."), Message(Role.User, "What is the capital of France?"))), scallama.sampling.SamplingParams.Greedy, maxTokens = 10))().ok
      assert(plain.text.contains("Paris"), plain.text)

      assert(engine.supportsImages)
      def ask(question: String, image: Array[Byte]): CompletionResult =
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Image(image)))))
        engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 30))().ok
      val red = ask("What colour is the disc? Answer with one word.", disc(400, 0xe00000, 0xffffff))
      assert(red.text.toLowerCase.contains("red"), red.text)
      // every image is 256 rows
      assert(red.promptTokens > 256 && red.promptTokens < 256 + 40, red.promptTokens)
      val blue = ask("What colour is the disc? Answer with one word.", disc(400, 0x0000e0, 0xffffff))
      assert(blue.text.toLowerCase.contains("blue"), blue.text)
      assertEquals(ask("What colour is the disc? Answer with one word.", disc(400, 0x0000e0, 0xffffff)).cachedTokens, blue.promptTokens - 1)
    }
  }

  test("resizing with the bilinear filter agrees with Pillow") {
    val expected = bytes(
      "11042c200d3530203f403d48506652619a5c71ae6681356f917479a1ab69b15257c29a61d2586be27e74c5547e757b872c0a353b13534b26765b4396" +
      "6b6c9f7ca0978cb4819c3b6fac7a89bcb189cc5866dca073dc5e937f84962f5a692081824b113f5a1a766a2db27a4a9f8a735d9ba76cabbb86bb4282" +
      "cb816edbb87fd95f86a2a7794c6599238b7b2c61763b888e6818487721968734a0975162a77a8eb8ae7dc8c277d84988d98884a2bf704e668623ae7d" +
      "296c8839927249687e588f87861e5295279fa53a5db5578fc5807dd6b480e2b387b24a7f4b8e7a218d73265c7737b47b47727b57986a676e88769593" +
      "a4265cb32f96c3426cd35f7cde8880c4bc997578912d417e24968634767f445a8155a474656a8775a07485767e949d71c22c66d13583dd4886c26577" +
      "748e882dc292227c9932477c429c75527c7f62609273808483547993a684a37c7eb2a365df336fd83c6e714f822f6c8920957e2fc9803f837c4f4e79" +
      "5fa3746f83747f6782908786a05b78b0ad78c08373cfa970983a794843872056702d73843d9c7a4ec8865e6f746e55757eaa8c8e8a959e6e73af8e86" +
      "bf6276cfae76de7e68ca617a19406e28498c385c7748796d58a27469bc7c793977895b7199b09ba99077b97464ca948cda6863e96c82b17679424987"
    )
    val actual = pattern(37, 23).resized(16, 10, Image.Filter.Bilinear)
    val worst  = actual.rgb.indices.map(i => Math.abs((actual.rgb(i) & 0xff) - (expected(i) & 0xff))).max
    assert(worst <= 1, s"largest difference $worst")
  }

  test("a model without an image encoder refuses images") {
    assume(Fixtures.quantized.isDefined && Fixtures.hasCuda, "needs a CUDA device and the small model")
    Using.resource(Engine.load("qwen3:0.6b")) { engine =>
      assert(!engine.supportsImages)
      val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + "What is this?", media = Seq(Media.Image(disc(64, 0, 0xffffff))))))
      assert(engine.complete(CompletionRequest(prompt, maxTokens = 5))().left.exists(_.isInstanceOf[Rejection.Unsupported]))
    }
  }

object VisionSuite:
  /** A PNG with a disc of one colour on another. */
  def disc(size: Int, colour: Int, background: Int): Array[Byte] =
    val picture = new java.awt.image.BufferedImage(size, size, java.awt.image.BufferedImage.TYPE_INT_RGB)
    for x <- 0 until size; y <- 0 until size do
      val inside = (x - size / 2) * (x - size / 2) + (y - size / 2) * (y - size / 2) < size * size / 9
      picture.setRGB(x, y, if inside then colour else background)
    val out = new java.io.ByteArrayOutputStream
    javax.imageio.ImageIO.write(picture, "png", out)
    out.toByteArray
