package scallama.server

import scallama.backend.HeapMemory
import scallama.*

import scallama.Fixtures.ok
import scallama.MadeUpGguf.Meta.*
import scallama.tokenizer.{Tokenizer, templates}
import scallama.vision.{Gemma4Vision, Image, Size}

/** Real JPEG bytes pass the body check, content-part decoder, chat template and projector resize. */
class ServingPhotoSuite extends munit.FunSuite:
  private val headroom = (6L << 30) / 2
  private val heap = HeapMemory(() => 2 * headroom, () => ())

  private def withEncoder[A](run: PromptEncoder => A): A =
    val words = Seq("<|image>", "<image|>") ++ (0 until 256).map(i => f"<0x$i%02X>")
    val metadata = Seq("clip.vision.projector_type" -> Str(Gemma4Vision.Kind), "clip.vision.patch_size" -> Num(16),
      "clip.vision.projection_dim" -> Num(32), "tokenizer.ggml.model" -> Str("gpt2"),
      "tokenizer.ggml.eos_token_id" -> Num(0), "tokenizer.ggml.tokens" -> Strings(words), "tokenizer.ggml.token_type" -> Ints(Seq(3, 3) ++ Seq.fill(256)(6)))
    MadeUpGguf.withFile(metadata, Nil) { file =>
      run(PromptEncoder("photo", Tokenizer.fromGguf(file), Some(templates.Gemma4), Some(Gemma4Vision(file)), None, false, 0))
    }

  private def prepare(encoder: PromptEncoder, files: Seq[Array[Byte]], limits: ServingLimits): Encoded =
    val parts = files.map { file =>
      ujson.Obj("type" -> "image_url", "image_url" -> ("data:image/jpeg;base64," + java.util.Base64.getEncoder.encodeToString(file)))
    }
    val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> parts))).render().getBytes(java.nio.charset.StandardCharsets.UTF_8)
    val out = new java.io.ByteArrayOutputStream()
    val ex = new HttpIngressSuite.Exchange("/v1/chat/completions", new java.io.ByteArrayInputStream(body), out)
    ex.requestHeaders.set("Content-Length", body.length.toString)
    val ingress = HttpIngress(limits, heap = ServingHeap(heap))
    val result = new java.util.concurrent.atomic.AtomicReference[Encoded]()
    ingress.handle(ex, Some("POST"), true) { bytes =>
      val parsed = new RequestParser("photo", false, true, false).parse(bytes, true).ok
      result.set(encoder.encode(parsed.request.prompt).ok)
      ingress.respond(ex, 200, ujson.Obj())
    }
    assertEquals(ex.status, 200, out.toString)
    result.get()

  test("duplicate photos and different request budgets identify the sampled rows and KV inputs") {
    withEncoder { encoder =>
      val photo = VisionSuite.disc(256, 0x22dd66, 0xdd66aa)
      val limits = ServingLimits.resolve(headroom, Map.empty).copy(pixels = 256L * 256 + 128 * 128)
      val both = prepare(encoder, Seq(photo, photo), limits)
      val small = prepare(encoder, Seq(photo), limits.copy(pixels = 128 * 128))
      val full = prepare(encoder, Seq(photo), limits)
      assertNotEquals(both.sources.head._1, both.sources.last._1)
      assertEquals(full.inputs.length, small.inputs.length)
      assertNotEquals(full.inputs.toSeq, small.inputs.toSeq)
      assertEquals(both.sources.map(_._1), Seq(full.sources.head._1, small.sources.head._1))
      val keys = both.sources.collect { case (_, Prepared.Picture(view, _)) => view.digest }
      assertEquals(keys.distinct.size, 2)
      val seen = scala.collection.mutable.ArrayBuffer.empty[String]
      val rows = SourceRows(Some(view => { seen += view.digest; Array.fill(view.tokens)(seen.size.toFloat) }), None)
      val read = rows.of(both.sources, both.inputs, cancelled = false)
      assertEquals(seen.toSeq, keys)
      assertEquals(read(full.sources.head._1).values.head, 1f)
      assertEquals(rows.of(small.sources, small.inputs, cancelled = false)(small.sources.head._1).values.head, 2f)
      assertEquals(seen.size, 2)
    }
  }

  for (each, encodes) <- Seq(100L -> 1, 60L -> 2) do test(if encodes == 1 then "expiry during the first image encode stops a chat before its second encode"
    else "each encoded image is progress of its chat") {
    import java.util.concurrent.LinkedBlockingQueue
    import scala.util.Using
    import scallama.backend.CpuBackend
    import scallama.model.{SlidingWindowFixture, Transformer}
    import scallama.tokenizer.{Media, Message, Role}
    import scallama.vision.ImageEncoder

    val files = Seq(0x228844, 0xcc4466).map(colour => VisionSuite.disc(48, colour, 0))
    val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark * 2, media = files.map(Media.Image(_)))))
    val encoded = withEncoder(_.encode(prompt).ok)
    assertEquals(encoded.sources.map(_._1).distinct.size, 2)
    SlidingWindowFixture.modelFile(17, everywhere = true, trained = encoded.inputs.length + 1, assistant = true) { file =>
      Using.resource(CpuBackend()) { cpu =>
        // Only the chat that goes on needs a pass that holds an image.
        val model = Transformer(cpu, file, maxBatch = if encodes == 1 then 2 else encoded.inputs.length)
        val metrics = Metrics()
        val inbox = LinkedBlockingQueue[Command]()
        var now = 0L
        val scope = WorkScope(100L, () => now)
        var started = 0
        val eyes: ImageEncoder = view =>
          started += 1
          now += each
          Array.fill(view.tokens * model.config.dim)(0f)
        scope.run {
          val job = Job(CompletionRequest(prompt), encoded, _ => (), metrics, Tokenizer.fromGguf(file))
          job.result.whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
          inbox.put(Command.Generate(job))
        }
        Scheduler(model, None, Some(eyes), None, None, EngineOptions(device = Device.Cpu, contextSize = encoded.inputs.length + 1),
          sharing = false, metrics, Set.empty, inbox).run()
        assertEquals(started, encodes)
        assertEquals(scope.reason, Option.when(encodes == 1)(CancelReason.WorkTimeout))
      }
    }
  }

  for (w, h) <- Seq((4000, 3000), (10000, 10000)) do test(s"a ${w}x$h baseline JPEG reaches the model resize with a 6 GiB heap") {
    val limits = ServingLimits.resolve(headroom, Map.empty)
    val picture = new java.awt.image.BufferedImage(w, h, java.awt.image.BufferedImage.TYPE_3BYTE_BGR)
    // Textured detail in the centre puts real compressed data beside the full-size scanlines.
    val noise = new scala.util.Random(13)
    val size = 1536
    picture.setRGB((w - size) / 2, (h - size) / 2, size, size, Array.fill(size * size)(noise.nextInt()), 0, size)
    val out = new java.io.ByteArrayOutputStream()
    assert(javax.imageio.ImageIO.write(picture, "jpeg", out))
    val jpeg = out.toByteArray
    assertEquals(Image.dimensions(jpeg).ok, Size(w, h))
    withEncoder { encoder =>
      val encoded = prepare(encoder, Seq(jpeg), limits)
      val view = encoded.sources.collectFirst { case (_, Prepared.Picture(image, _)) => image }.get
      assert(view.tokens >= 70 && view.tokens <= 1120 && view.image.width % 48 == 0)
    }
  }

  test("a stills-only SmolVLM refuses a video part by its path before the upload is decoded") {
    val lm = SmolVLMSuite.textWeights("256M")
    val mm = SmolVLMSuite.projectorWeights("256M")
    assume(java.nio.file.Files.isRegularFile(lm) && java.nio.file.Files.isRegularFile(mm), "needs cached SmolVLM-256M and its projector")
    scala.util.Using.resource(Engine.load(lm.toString, EngineOptions(device = Device.Cpu, projector = Some(mm.toString), contextSize = 512))) { engine =>
      val limits = engine.servingLimits
      val routes = OpenAiRoutes(engine, None, HttpIngress(limits), WorkQueue(limits))
      // Not base64: a refusal that says so would mean the upload was decoded before the refusal.
      val videos = Seq(ujson.Obj("type" -> "input_video", "input_video" -> ujson.Obj("data" -> "?")),
        ujson.Obj("type" -> "video_url", "video_url" -> ujson.Obj("url" -> "data:video/mp4;base64,?")))
      for video <- videos; watch <- Seq(false, true) do
        val content = ujson.Arr(video, ujson.Obj("type" -> "text", "text" -> "What happens?"))
        val body = ujson.Obj("messages" -> ujson.Arr(ujson.Obj("role" -> "user", "content" -> content)))
        if watch then body("video_parts") = true
        val bytes = body.render().getBytes(java.nio.charset.StandardCharsets.UTF_8)
        val out = new java.io.ByteArrayOutputStream()
        val ex = new HttpIngressSuite.Exchange("/v1/chat/completions", new java.io.ByteArrayInputStream(bytes), out)
        ex.requestHeaders.set("Content-Length", bytes.length.toString)
        routes.route(ex)
        assertEquals(ex.status, 400, out.toString)
        val error = ujson.read(out.toByteArray)("error")
        assertEquals(error("code").str, "invalid_request")
        assertEquals(error("message").str, s"messages[0].content[0]: ${engine.modelName} accepts still images only; video is unsupported")
    }
  }
