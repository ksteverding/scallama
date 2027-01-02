package scallama

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.MadeUpGguf.{Meta, Tensor, withFile}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.StoredModel
import scallama.tokenizer.{Media, Message, Role}
import scallama.vision.{PixtralEncoder, PixtralFixture, PixtralVision, Size}

class NemoProjectorSuite extends CardSuite:
  /** The tiny decoder with a vocabulary that has the picture controls. */
  private def decoder[A](run: GgufFile => A): A = PixtralFixture.withDecoder { text =>
    val fields = text.metadata.iterator.filterNot(_._1.startsWith("tokenizer.")).map((k, v) => k -> MadeUpGguf.meta(v)).toSeq
    val weights = text.tensors.valuesIterator.flatMap(ExpertFixture.stored).toVector
    withFile(fields ++ NemoPictureSuite.metadata(64), weights)(run)
  }

  test("list recognizes Nano with a separate Pixtral projector") {
    val text = Seq("general.architecture" -> Meta.Str("nemochonk"), "nemochonk.embedding_length" -> Meta.Num(3072))
    val media = Seq("general.architecture" -> Meta.Str("clip"), "general.type" -> Meta.Str("mmproj"),
      "clip.projector_type" -> Meta.Str("pixtral"), "clip.vision.projection_dim" -> Meta.Num(3072))
    withFile(text, Nil) { decoder =>
      withFile(media, Seq(Tensor("v.token_embd.img_break", Seq(3072)))) { projector =>
        val entry = ListCommand.described(StoredModel("nano", decoder.byteSize, decoder.path, Some(projector.path)))
        assertEquals(entry.kind, ModelKind.Text)
        assert(entry.images)
      }
      // The projector of a model of another width, which the engine refuses at load.
      val other = media.map((key, value) => key -> (if key.endsWith("projection_dim") then Meta.Num(5120) else value))
      withFile(other, Seq(Tensor("v.token_embd.img_break", Seq(5120)))) { projector =>
        val entry = ListCommand.described(StoredModel("nano", decoder.byteSize, decoder.path, Some(projector.path)))
        assert(entry.kind.isInstanceOf[ModelKind.Unsupported], entry.kind)
      }
    }
  }

  test("the tower binds its attention and reserves its buffers before the expert cache is sized") {
    import scallama.backend.{CpuBackend, EncoderOps}
    import scallama.gguf.TensorInfo
    import scallama.model.{DeviceNeeds, ModelConfig}

    class Count extends CpuBackend():
      var attention = false
      var weights = 0L
      var scratch = 0L
      override private[scallama] lazy val encoderOps: EncoderOps[Buf, Weight] =
        attention = true
        EncoderOps.reference(this)
      override def weight(t: TensorInfo): Weight =
        weights += t.data.byteSize()
        super.weight(t)
      override def alloc(n: Int): Buf =
        scratch += n * 4L
        super.alloc(n)

    PixtralFixture.withDecoder { text =>
      val config = ModelConfig.fromGguf(text)
      withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
        for limit <- Seq(1, 4, 12) do Using.resource(Count()) { counter =>
          val tower = PixtralVision(file, limit)
          tower.encoder(counter)
          val plain = DeviceNeeds(text, None, config, 4, 32, _ * 4L)
          val both = DeviceNeeds(text, Some(file), config, 4, 32, _ * 4L, PixtralEncoder.workspaceBytes(tower))
          assertEquals(both.weights - plain.weights, counter.weights)
          assertEquals(both.scratch - plain.scratch, counter.scratch)
          assert(counter.attention, "first use of attention could load kernels after memory planning")
        }
      }
    }
  }

  test("a different text family stays usable without its packaged Pixtral tower") {
    val text = Seq("general.architecture" -> Meta.Str("llama"))
    withFile(text, Nil) { decoder =>
      withFile(vision.PixtralFixture.metadata, vision.PixtralFixture.tensors) { projector =>
        val entry = ListCommand.described(StoredModel("other", decoder.byteSize, decoder.path, Some(projector.path)))
        assertEquals(entry.kind, ModelKind.Text)
        assert(!entry.images)
        assertEquals(UnknownParts.of("other", Some(projector), false, false, false).images, Some("pixtral"))
      }
    }
    // Pixtral 12B has no merger, so its projector must not even be opened as this tower.
    withFile(Seq("clip.projector_type" -> Meta.Str("pixtral")), Nil) { projector =>
      model.SlidingWindowFixture.modelFile(53, everywhere = true, assistant = true) { text =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1, projector = Some(projector.path.toString))
        Using.resource(Engine.load(text.path.toString, options)) { engine =>
          assert(!engine.supportsImages)
          assertEquals(engine.unknownParts.images, Some("pixtral"))
          assert(engine.complete(CompletionRequest(Prompt.Raw("a"), maxTokens = 1))().isRight)
        }
      }
    }
  }

  test("without its projector the decoder runs on text and an image request says which file is missing") {
    decoder { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = 64, parallel = 1)
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        assert(!engine.supportsImages)
        assertEquals(engine.unknownParts.lines, Nil)
        assert(engine.nextTokenLogProbs(Prompt.Chat(Seq(Message(Role.User, "a"))), 1).isRight)
        val picture = Message(Role.User, Message.MediaMark, media = Seq(Media.Image(NemoPictureSuite.picture(1, 1))))
        val refused = engine.promptLength(Prompt.Chat(Seq(picture)))
        val name = file.path.toString
        assertEquals(refused, Left(Rejection.Unsupported(
          s"$name cannot be given images: its image encoder is a separate file that was not loaded. Name it with --projector FILE.")))
      }
      val absent = options.copy(projector = Some("target/no-such-projector.gguf"))
      val error = intercept[java.nio.file.NoSuchFileException](Engine.load(file.path.toString, absent))
      assert(error.getMessage.contains("no-such-projector.gguf"), error.getMessage)
    }
  }

  private def checkHttp(engine: Engine, picture: Array[Byte], positions: Int): Unit =
    import java.net.http.{HttpClient, HttpRequest, HttpResponse}
    Using.resource(server.OpenAiServer(engine, java.net.InetSocketAddress("127.0.0.1", 0))) { http =>
      http.start()
      def post(url: String) =
        val part = ujson.Obj("type" -> "image_url", "image_url" -> ujson.Obj("url" -> url))
        val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> ujson.Arr(part))), "max_tokens" -> 1)
        val request = HttpRequest.newBuilder(java.net.URI.create(s"http://127.0.0.1:${http.address.getPort}/v1/chat/completions"))
          .POST(HttpRequest.BodyPublishers.ofString(body.render())).build()
        HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
      def data(bytes: Array[Byte]) = "data:image/png;base64," + java.util.Base64.getEncoder.encodeToString(bytes)
      val answered = post(data(picture))
      assertEquals(answered.statusCode, 200, answered.body)
      assertEquals(ujson.read(answered.body)("usage")("prompt_tokens").num.toInt, positions)
      assertEquals(post(data(picture.take(40))).statusCode, 400)
      assertEquals(post("https://localhost/a.png").statusCode, 400)
    }

  // The published dimensions. No weights are stored: the data of the file is a hole.
  test("the Nano projector's directory gives its dimensions, image sizes and memory") {
    val sizes = PixtralFixture.metadata.toMap ++ Seq("projection_dim" -> 3072, "image_size" -> 1540, "preproc_image_size" -> 1540,
      "patch_size" -> 14, "embedding_length" -> 2048, "feed_forward_length" -> 6144, "block_count" -> 30, "attention.head_count" -> 16)
      .map((key, n) => s"clip.vision.$key" -> Meta.Num(n))
    def q8(name: String, rows: Int, cols: Int) = Tensor(s"$name.weight", Seq(rows, cols), GgmlType.Q8_0)
    def gain(name: String) = Tensor(s"$name.weight", Seq(2048))
    val blocks = (0 until 30).flatMap { i =>
      val b = s"v.blk.$i"
      Seq("ln1", "ln2").map(n => gain(s"$b.$n")) ++ Seq("q", "k", "v", "out").map(n => q8(s"$b.attn_$n", 2048, 2048)) ++
        Seq(q8(s"$b.ffn_gate", 6144, 2048), q8(s"$b.ffn_up", 6144, 2048), q8(s"$b.ffn_down", 2048, 6144))
    }
    val weights = Seq(Tensor("v.patch_embd.weight", Seq(2048, 3, 14, 14)), gain("v.pre_ln"), gain("mm.input_norm"),
      Tensor("mm.patch_merger.weight", Seq(2048, 8192)), q8("mm.1", 3072, 2048), q8("mm.2", 3072, 3072), Tensor(PixtralVision.Break, Seq(3072))) ++ blocks
    val copy = Files.createTempFile("nano-projector", ".gguf")
    try
      val header = MadeUpGguf.bytes(sizes.toSeq, weights, header = true)
      Files.write(copy, header)
      Using.resource(new java.io.RandomAccessFile(copy.toFile, "rw"))(_.setLength(header.length + 1827172352L))
      checkNano(copy)
    finally Files.deleteIfExists(copy): Unit
    val published = Path.of("target/hdr/mmproj.gguf")
    if Files.isRegularFile(published) then checkNano(published)
  }

  private def checkNano(path: Path): Unit = Using.resource(GgufFile.open(path)) { file =>
    assertEquals(file.tensors.size, 277)
    assertEquals(file.tensors.valuesIterator.map(_.data.byteSize()).sum, 1827172352L)
    val full = PixtralVision(file)
    assertEquals((full.width, full.hidden, full.heads, full.headDim, full.layers, full.dim, full.maxTokens), (2048, 6144, 16, 128, 30, 3072, 3025))
    assertEquals(full.targetSize(1540, 1540), Size(1540, 1540))
    assertEquals(full.rowsOf(Size(1540, 1540)), 3079)
    assertEquals(full.targetSize(4000, 3000), Size(1540, 1176))
    assertEquals(full.targetSize(640, 480), Size(644, 504))
    assertEquals(PixtralEncoder.workspaceBytes(full), 495616000L)
    val usual = PixtralVision(file, EngineOptions().imageTokens)
    assertEquals(usual.rowsOf(usual.targetSize(640, 480)), 431)
    assertEquals(usual.rowsOf(usual.targetSize(4000, 3000)), 1229)
    assertEquals(PixtralEncoder.workspaceBytes(usual), 209715200L)
  }

  test("an unknown operation, a malformed tensor or the wrong decoder controls fail before encoding") {
    val fields = PixtralFixture.metadata.toMap
    val tensors = PixtralFixture.tensors
    def rejects(name: String, meta: Map[String, Meta], weights: Seq[Tensor]): Unit =
      withFile(meta.toSeq, weights) { file =>
        val error = intercept[RuntimeException](PixtralVision(file))
        assert(error.getMessage.contains(name), error.getMessage)
      }
    for (key, value) <- Seq(
      "clip.use_silu" -> Meta.Bool(false), "clip.vision.image_resize_algo" -> Meta.Str("nearest"),
      "clip.vision.spatial_merge_size" -> Meta.Num(0), "clip.vision.image_std" -> Meta.Floats(Seq(1f, 1f, 0f)),
      "clip.vision.attention.head_count" -> Meta.Num(3), "clip.vision.attention.causal" -> Meta.Bool(true),
      "clip.rope.freq_base" -> Meta.Real(Float.NaN), "clip.vision.image_mean" -> Meta.Floats(Seq(0f)),
    ) do rejects(key, fields.updated(key, value), tensors)
    val w = "mm.patch_merger.weight"
    rejects(w, fields, tensors.map(t => if t.name == w then t.copy(dims = t.dims.reverse) else t))
    rejects(PixtralVision.Break, fields, tensors.filterNot(_.name == PixtralVision.Break))
    val bias = "mm.1.bias"
    rejects(bias, fields, tensors :+ Tensor(bias, Seq(32)))
    val gain = "v.pre_ln.weight"
    rejects(gain, fields, tensors.map(t => if t.name == gain then Tensor(gain, t.dims, GgmlType.F16) else t))
    PixtralFixture.withDecoder { text =>
      withFile(fields.toSeq, tensors) { file =>
        val options = EngineOptions(device = Device.Cpu, projector = Some(file.path.toString))
        val error = intercept[IllegalArgumentException](Engine.load(text.path.toString, options))
        assert(error.getMessage.contains("tokenizer.ggml.tokens"), error.getMessage)
      }
    }
  }

  test("the image budget includes the break vectors and leaves the final text marker to the prompt") {
    withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
      val tower = PixtralVision(file)
      assertEquals(tower.targetSize(24, 9), Size(12, 4))
      assertEquals(tower.targetSize(9, 24), Size(4, 12))
      assertEquals(tower.targetSize(24, 11), Size(12, 8))
      assertEquals(tower.targetSize(1, Int.MaxValue), Size(4, 12))
      assertEquals(tower.targetSize(5, 1), Size(8, 4))
      assertEquals(PixtralVision(file, 5).targetSize(8, 8), Size(8, 8))
      assertEquals(PixtralVision(file, 4).targetSize(8, 8), Size(4, 4))
      for limit <- 1 to 11 do
        val input = PixtralVision(file, limit)
        for w <- 1 to 25; h <- 1 to 25 do
          val size = input.targetSize(w, h)
          assert(size.width % 4 == 0 && size.height % 4 == 0)
          assert(input.rowsOf(size) >= 1 && input.rowsOf(size) <= limit)
    }
  }

  test("load both files and predict from the full picture prompt including the settings") {
    loadBoth(Device.Cpu)
  }

  test("exact CUDA loads both files and predicts the same from the picture prompt") {
    assume(Fixtures.hasCuda, "no CUDA device")
    loadBoth(Device.Cuda)
  }

  private def loadBoth(device: Device): Unit =
    import scallama.Fixtures.ok

    decoder { text =>
      withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
        val options = EngineOptions(device = device, contextSize = 64, parallel = 1, projector = Some(file.path.toString), exact = device == Device.Cuda)
        Using.resource(Engine.load(text.path.toString, options)) { engine =>
          assert(engine.supportsImages)
          assertEquals(engine.unknownParts.lines, Nil)
          val example = PixtralFixture.prompts.find(_.name == "one").get
          def ask(bytes: Array[Byte]) = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark, media = Seq(Media.Image(bytes)))))
          val image = PixtralFixture.images.head
          val first = ask(NemoPictureSuite.png(image))
          assertEquals(engine.promptLength(first).ok, example.ids.size)
          def answer(prompt: Prompt) = engine.nextTokenLogProbs(prompt, 64).ok.sortBy(_._1).map(_._2)
          val scores = answer(first)
          val logits = example.logits.takeRight(64)
          val normalize = Math.log(logits.iterator.map(x => Math.exp(x.toDouble)).sum)
          assertEquals(scores.size, logits.length)
          for id <- logits.indices do assertEqualsDouble(scores(id), logits(id) - normalize, 1e-5)
          val changed = ask(NemoPictureSuite.png(image.copy(rgb = image.rgb.reverse)))
          assertNotEquals(answer(changed), scores)
          assertEquals(answer(first), scores)
          checkHttp(engine, NemoPictureSuite.png(image), example.ids.size)
        }
      }
    }
