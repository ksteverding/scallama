package scallama

import scallama.audio.{AudioInput, Fourier, Gemma4Waveform, Lfm3Audio, MelScale, Spectrogram, Unwinding, Waveform}
import scallama.backend.Loudness
import scallama.{Fixtures, MadeUpGguf}
import scallama.MadeUpGguf.{Meta, Tensor}
import Fixtures.ok
import scallama.gguf.GgufFile
import scallama.server.OpenAiServer
import scallama.tokenizer.{ChatTemplate, Media, Message, Role, Tokenizer}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.{ByteBuffer, ByteOrder}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.{Duration, DurationInt}
import scala.util.Using

/** Sound input: reading WAV files, changing their rate, and a model that listens. */
class AudioSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  /** A WAV file of `frames × channels` samples written by `put`. */
  private def wav(format: Int, bits: Int, channels: Int, rate: Int, frames: Int)(put: (ByteBuffer, Int, Int) => Unit): Array[Byte] =
    val data = frames * channels * bits / 8
    val out  = ByteBuffer.allocate(44 + data).order(ByteOrder.LITTLE_ENDIAN)
    out.put("RIFF".getBytes).putInt(36 + data).put("WAVE".getBytes).put("fmt ".getBytes).putInt(16)
    out.putShort(format.toShort).putShort(channels.toShort).putInt(rate).putInt(rate * channels * bits / 8)
    out.putShort((channels * bits / 8).toShort).putShort(bits.toShort).put("data".getBytes).putInt(data)
    for f <- 0 until frames; c <- 0 until channels do put(out, f, c)
    out.array()

  test("the number of mel filters cannot wrap to zero"):
    intercept[ArithmeticException](Spectrogram(131070, 160, new Array[Float](131070), 65536, 16000, MelScale.Htk, Loudness.LogPower(1e-12)))

  test("WAV files are decoded to one channel, whatever their sample format") {
    // Two channels that average to a ramp.
    val pcm = wav(1, 16, 2, 16000, 100)((out, f, c) => out.putShort((if c == 0 then 200 * f else 0).toShort): Unit)
    val a   = Waveform.decode(pcm, 16000).ok
    assertEquals(a.length, 100)
    assertEqualsFloat(a(50), 100 * 50 / 32768f, 1e-6f)
    val floats = wav(3, 32, 1, 16000, 10)((out, f, _) => out.putFloat(f / 10f): Unit)
    assertEqualsFloat(Waveform.decode(floats, 16000).ok(7), 0.7f, 1e-6f)
    val bytes = wav(1, 8, 1, 16000, 4)((out, f, _) => out.put((128 + 64 * f).toByte): Unit)
    assertEquals(Waveform.decode(bytes, 16000).ok.toSeq, Seq(0f, 0.5f, -1f, -0.5f))
    assert(Waveform.decode("ID3 this is not a WAV file".getBytes, 16000).isLeft)
    assert(Waveform.decode(wav(85, 16, 1, 16000, 4)((out, _, _) => out.putShort(0): Unit), 16000).isLeft)
    // A file that was sent while it was being made says the largest size there is, which is
    // more than it holds: it has the samples that are there. (As this engine writes one.)
    val sent = Waveform.header(16000, None) ++ Waveform.pcm(Array(0f, 0.5f, -0.5f, 0.25f))
    assertEquals(Waveform.decode(sent, 16000).ok.length, 4)
    assertEqualsFloat(Waveform.decode(sent, 16000).ok(1), 0.5f, 1e-4f)
    // And one whose sound chunk claims more than is there, with something odd after it.
    val cut = wav(1, 16, 1, 16000, 6)((out, f, _) => out.putShort((1000 * f).toShort): Unit)
    java.nio.ByteBuffer.wrap(cut).order(java.nio.ByteOrder.LITTLE_ENDIAN).putInt(40, 0x7ffffff1)
    assertEquals(Waveform.decode(cut, 16000).ok.length, 6)
  }

  private val d1StemMetadata = Seq(
    "clip.audio.embedding_length" -> Meta.Num(8),
    "clip.audio.attention.head_count" -> Meta.Num(2),
    "clip.audio.block_count" -> Meta.Num(0),
  )
  private val stemAudio = Seq(
    "d1omni_a" -> d1StemMetadata,
    "lfm3a" -> Seq("clip.audio.embedding_length" -> Meta.Num(8), "clip.audio.attention.head_count" -> Meta.Num(2), "clip.audio.block_count" -> Meta.Num(0), "clip.audio.window_size" -> Meta.Num(8)),
  )
  private def stemInput(kind: String, bands: Int, extra: Seq[(String, Meta)])(check: AudioInput => Unit): Unit =
    val metadata = Seq("clip.audio.projector_type" -> Meta.Str(kind), "clip.audio.num_mel_bins" -> Meta.Num(bands)) ++ extra
    MadeUpGguf.withFile(metadata, Seq(Tensor("mm.a.mlp.3.weight", Seq(4, 4)))) { file =>
      check(AudioInput.open(file).getOrElse(fail(s"$kind with $bands bands was refused for text use")))
    }

  test("an audio encoder whose mel bands do not make whole stem groups still opens for text"):
    for (kind, extra) <- stemAudio; bands <- Seq(100, 101) do stemInput(kind, bands, extra)(_ => ())

  test("an audio encoder refuses a recording whose mel bands do not make whole stem groups"):
    val sound = wav(1, 16, 1, 16000, 160)((out, f, _) => out.putShort((100 * f).toShort): Unit)
    for (kind, extra) <- stemAudio; bands <- Seq(100, 101) do
      stemInput(kind, bands, extra) { input =>
        val why = input.prepare(sound) match
          case Left(reason) => reason
          case Right(_)     => fail(s"$kind with $bands bands took a recording")
        assert(why.contains("num_mel_bins") && why.contains(bands.toString), why)
        assertEquals(why, s"clip.audio.num_mel_bins is $bands, where the audio encoder's three halvings need a positive multiple of 8")
      }

  test("D1 Omni prepares only the first thirty seconds of a longer recording"):
    stemInput("d1omni_a", 128, d1StemMetadata) { input =>
      val first = Array.fill(30 * input.rate)(0.25f)
      val longer = Waveform.encode(first ++ Array.fill(input.rate)(-0.5f), input.rate)
      val prefix = input.prepare(Waveform.encode(first, input.rate)).ok
      val limits = ServingLimits.resolve(64L << 20, Map.empty)
      Preparation.during(limits, longer.length) {
        val prepared = input.prepare(longer).ok
        assertEquals(prepared.samples.length, prefix.samples.length)
        assert(prepared.samples.sameElements(prefix.samples))
        assertEquals(prepared.rows, prefix.rows)
        assertEquals(limits.samples - Preparation.current.get.samplesLeft, prefix.samples.length.toLong)
      }
    }

  test("a WAV whose output would pass the sample limit is refused before it is resampled") {
    val low = wav(1, 16, 1, 1, 10)((out, f, _) => out.putShort((1000 * f).toShort): Unit)
    val refused = Waveform.decode(low, 16000, 100)
    assert(refused.left.exists(why => why.message.contains("100") && why.message.contains("160000")), refused)
    // A budget refusal is not a reason to hand the same WAV to ffmpeg, which would decode it.
    val input = new AudioInput:
      def rate: Int = 16000
      def rows(samples: Int): Int = samples
      def rowSamples: Int = 1
      def encoder(backend: scallama.backend.Backend): scallama.audio.SoundEncoder = throw new UnsupportedOperationException("not encoded here")
    val prepared = input.prepare(low, 100)
    assert(prepared.left.exists(_.contains("160000")), prepared)
  }

  test("48 kHz WAVs are charged at 16 kHz and a half-hour resample is refused from its header") {
    // The source may be longer than the budget when the resampled output is not: these are
    // the counts of half an hour at 48 kHz and its 16 kHz output.
    val source = 30L * 60 * 48_000
    val output = Math.round(source.toDouble * 16000 / 48000)
    assert(source > MediaLimits.AudioSamples && output <= MediaLimits.AudioSamples, (source, output))
    val header = Waveform.header(48000, Some(source.toInt))
    val longFile = java.util.Arrays.copyOf(header, header.length + 2 * source.toInt)
    assert(Waveform.length(longFile, 16000).exists(_.left.exists(_.message.contains("source decode work"))))

    // Three seconds at each rate, with the sample budget between the two counts.
    val file    = wav(1, 8, 1, 48000, 3 * 48000)((_, _, _) => ())
    val decoded = Waveform.decode(file, 16000, 50_000)
    assert(decoded.isRight, decoded.left.map(_.message))
    assertEquals(decoded.ok.length, 48000)
  }

  test("the output sample limit is cumulative and source filter work is bounded separately") {
    val sound = wav(1, 16, 1, 48000, 480)((_, _, _) => ())
    val input = new AudioInput:
      def rate = 16000
      def rows(samples: Int) = samples
      def rowSamples = 1
      def encoder(backend: scallama.backend.Backend) = throw UnsupportedOperationException("not encoded")
    Preparation.during(ServingLimits.resolve(64L << 20, Map.empty).copy(samples = 319, preparationBytes = 64000), 0) {
      assertEquals(input.prepare(sound).ok.samples.length, 160)
      assert(input.prepare(sound).left.exists(_.contains("159 decoded samples")))
    }
    val costly = wav(1, 8, 1024, 1, 1)((_, _, _) => ())
    assert(Waveform.decode(costly, 48000).left.exists(_.message.contains("source decode work")))
  }

  test("a WAV that cannot fit the context is refused from its header before it is decoded") {
    val name = "gemma4:e2b"
    val lm   = scallama.model.ModelStore.resolve(name).toOption
    val mm   = scallama.model.ModelStore.projector(name)
    assume(lm.isDefined && mm.isDefined, s"model $name is not available locally")
    Using.resources(GgufFile.open(lm.get), GgufFile.open(mm.get)) { (modelFile, projector) =>
      val input     = AudioInput.open(projector).get
      val tokenizer = Tokenizer.fromGguf(modelFile)
      val format    = ChatTemplate.select("gemma4", tokenizer.specialToken(_).isDefined, modelFile.get[String]("tokenizer.chat_template"))
      val encoder   = PromptEncoder(name, tokenizer, format, None, Some(input), false, 0, contextSize = 50)
      // Three seconds at 48 kHz is 75 rows at the model's rate; the text leaves fewer than that.
      val sound  = wav(1, 16, 1, 48000, 3 * 48000)((_, _, _) => ())
      val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + "What sound is this?", media = Seq(Media.Audio(sound)))))
      val result = encoder.encode(prompt)
      assert(result.left.exists { case Rejection.ContextOverflow(_, 50) => true; case _ => false }, result)
    }
  }

  test("changing the rate keeps a tone and removes what the new rate cannot carry") {
    def tone(hz: Double, rate: Int, seconds: Double) = Array.tabulate((rate * seconds).toInt)(i => Math.sin(2 * Math.PI * hz * i / rate).toFloat)
    def power(x: Array[Float])                       = Math.sqrt(x.drop(400).dropRight(400).map(v => v.toDouble * v).sum / (x.length - 800))
    for from <- Seq(44100, 48000, 8000) do
      val out      = Waveform.resample(tone(1000, from, 0.5), from, 16000)
      val expected = tone(1000, 16000, 0.5)
      assertEquals(out.length, 8000)
      val worst = (400 until 7600).map(i => Math.abs(out(i) - expected(i))).max
      assert(worst < 0.01, s"from $from Hz: largest difference $worst")
    // 12 kHz cannot be represented at 16,000 samples per second and must not come out as another tone.
    assert(power(Waveform.resample(tone(12000, 48000, 0.5), 48000, 16000)) < 0.01)
    assert(power(Waveform.resample(tone(3000, 48000, 0.5), 48000, 16000)) > 0.69)
  }

  private val Model = "gemma4:12b"
  private lazy val projector = scallama.model.ModelStore.projector(Model).map(scallama.gguf.GgufFile.open)
  private lazy val speech    = getClass.getResourceAsStream("/speech.wav").readAllBytes()

  test("a recording becomes one input row per 40 ms") {
    assume(projector.isDefined, s"model $Model is not available locally")
    val input = Gemma4Waveform(projector.get)
    val audio = input.prepare(speech).ok
    assertEquals(input.frame, 640)
    assertEquals(audio.rows, (audio.samples.length + 639) / 640)
    assert(audio.rows == 275, audio.rows) // 11 seconds
  }

  test("Gemma 4 projects a full frame and a zero-padded final frame after RMS normalization") {
    val taps = (Seq(1f, -2f) ++ Seq.fill(637)(0f)) :+ 3f
    val projection = Tensor("mm.a.input_projection.weight", Seq(2, 640), f32 = taps ++ taps.reverse)
    MadeUpGguf.withFile(Seq("clip.audio.projector_type" -> Meta.Str("gemma4ua")), Seq(projection)) { file =>
      val input = Gemma4Waveform(file)
      val samples = Array.fill(640)(0.5f) ++ Array(1f / 32, -1f / 64)
      val sound = wav(3, 32, 1, 16000, samples.length)((out, i, _) => out.putFloat(samples(i)): Unit)
      val audio = input.prepare(sound).ok
      assertEquals(audio.rows, 2)
      val actual = input.encoder(scallama.backend.CpuBackend()).encode(audio, 0, audio.rows)

      // Hand derivation for the 640-sample frames in the Gemma 4 Unified feature extractor:
      // https://huggingface.co/docs/transformers/v5.12.0/en/model_doc/gemma4_unified#transformers.Gemma4UnifiedAudioFeatureExtractor
      // Both weight rows sum to 2, so their dot products with the constant frame are 1.
      // In the tail only the first two taps contribute. The other 638 samples still count in the RMS.
      val fullRms = Math.sqrt(0.25 + 1e-6)
      val tailRms = Math.sqrt(5.0 / (64 * 64 * 640) + 1e-6)
      val expected = Seq(1 / fullRms, 1 / fullRms, (4.0 / 64) / tailRms, (6.0 / 64) / tailRms)
      assertEquals(actual.length, expected.length)
      expected.indices.foreach(i => assertEqualsDouble(actual(i).toDouble, expected(i), 1e-5, s"frame ${i / 2}, column ${i % 2}"))
    }
  }

  test("a model writes down what is said in a recording, directly and over HTTP") {
    assume(projector.isDefined && Fixtures.hasCuda, s"needs a CUDA device and $Model")
    val question = "Write down exactly the words spoken in this recording, nothing else."
    Using.resource(Engine.load(Model)) { engine =>
      assert(engine.supportsAudio)
      def ask(sound: Array[Byte]): CompletionResult =
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Audio(sound)))))
        engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 60))().ok
      val heard = ask(speech)
      assert(heard.text.toLowerCase.contains("ask what you can do for your country"), heard.text)
      assert(heard.promptTokens > 275 && heard.promptTokens < 275 + 40, heard.promptTokens)
      assertEquals(ask(speech).cachedTokens, heard.promptTokens - 1)

      // Nine times the recording is 99 seconds.
      val samples = Waveform.decode(speech, 16000).ok
      val long    = wav(1, 16, 1, 16000, samples.length * 9)((out, f, _) => out.putShort((samples(f % samples.length) * 32767).toShort): Unit)
      val many    = ask(long)
      assert(many.promptTokens > 9 * 275 && many.text.toLowerCase.contains("country"), many)

      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        def post(part: String): HttpResponse[String] =
          HttpClient.newHttpClient().send(
            HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/chat/completions"))
              .POST(HttpRequest.BodyPublishers.ofString(s"""{"messages":[{"role":"user","content":[$part,{"type":"text","text":"$question"}]}],"temperature":0,"max_tokens":60}""")).build(),
            HttpResponse.BodyHandlers.ofString(),
          )
        val data = java.util.Base64.getEncoder.encodeToString(speech)
        val said = post(s"""{"type":"input_audio","input_audio":{"data":"$data","format":"wav"}}""")
        assertEquals(said.statusCode, 200, said.body)
        assert(ujson.read(said.body)("choices")(0)("message")("content").str.toLowerCase.contains("ask what you can do for your country"), said.body)
        assertEquals(post("""{"type":"input_audio","input_audio":{"data":"AAAA","format":"mp3"}}""").statusCode, 400)
        assertEquals(post("""{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}""").statusCode, 400)
      }
    }
  }

  test("the transform of a frame is the discrete Fourier transform, whatever the frame size") {
    // Sizes that are a power of two, a product of small factors, and a prime.
    for size <- Seq(512, 400, 30, 7) do
      val frame = Array.tabulate(size)(i => Math.sin(0.37 * i) + 0.5 * Math.cos(1.9 * i + 1))
      val waves = Fourier(size).forward(frame)
      for k <- 0 until size do
        val real = (0 until size).map(i => frame(i) * Math.cos(2 * Math.PI * i * k / size)).sum
        val imag = -(0 until size).map(i => frame(i) * Math.sin(2 * Math.PI * i * k / size)).sum
        assertEqualsDouble(waves(2 * k), real, 1e-9, s"size $size, frequency $k")
        assertEqualsDouble(waves(2 * k + 1), imag, 1e-9, s"size $size, frequency $k")
  }

  test("a spectrogram hears a tone in the band of its pitch") {
    def tone(hz: Double) = Array.tabulate(16000)(i => Math.sin(2 * Math.PI * hz * i / 16000).toFloat)
    for (scale, size, loudness) <- Seq((MelScale.Htk, 512, Loudness.LogMagnitude(1e-3)), (MelScale.Slaney, 400, Loudness.LogPower(1e-12))) do
      val described   = Spectrogram(size, 160, Spectrogram.hann(size, size), 128, 16000, scale, loudness)
      val spectrogram = described.on(scallama.backend.CpuBackend())
      assertEquals(described.frames(16000), (16000 - size) / 160 + 1)
      val loudest = Seq(300.0, 1000.0, 3000.0, 6000.0).map { hz =>
        val heard = spectrogram(tone(hz), 10)
        assertEquals(heard.length, 10 * 128)
        (0 until 128).maxBy(band => heard(5 * 128 + band))
      }
      // Higher tones are heard in higher bands, and a band of the scale holds its own pitch.
      assertEquals(loudest, loudest.sorted.distinct, scale.toString)
      val place = (scale.of(1000.0) - scale.of(0.0)) / (scale.of(8000.0) - scale.of(0.0)) * 129 - 1
      assert(Math.abs(loudest(1) - place) <= 1.0, s"$scale: 1,000 Hz in band ${loudest(1)}, expected about $place")
      assertEqualsDouble(scale.hz(scale.of(1234.0)), 1234.0, 1e-6)
  }

  test("a convolution in steps of two halves a grid, whole or strip by strip") {
    // Two channels in and out; the middle tap passes a cell on, the others add its neighbours in time.
    val (time, pitch, in, out) = (9, 6, 2, 2)
    val taps = Array.tabulate(out * 9 * in) { i =>
      val (o, tap, c) = (i / (9 * in), i / in % 9, i % in)
      if o != c then 0f else if tap == 4 then 1f else if tap == 1 || tap == 7 then 0.5f else 0f
    }
    val grid    = Array.tabulate(time * pitch * in)(i => (i % 17 - 5).toFloat)
    val backend = scallama.backend.CpuBackend()
    val weight  = backend.weight(Fixtures.f32Tensor("taps", out, 9 * in, taps))
    val made    = new Array[Float](5 * 3 * 2)
    backend.halvingConv(grid, time, pitch, in, weight, out, perChannel = false, -1, 5, made)
    def cell(t: Int, p: Int, c: Int) = if t < 0 || t >= time then 0f else grid((t * pitch + p) * in + c)
    for t <- 0 until 5; p <- 0 until 3; c <- 0 until 2 do
      // A cell of the result is centred on every second cell of the grid.
      val expected = cell(2 * t, 2 * p, c) + 0.5f * (cell(2 * t - 1, 2 * p, c) + cell(2 * t + 1, 2 * p, c))
      assertEqualsFloat(made((t * 3 + p) * 2 + c), expected, 1e-5f, s"cell $t, $p, $c")
    // Rows 2 to 4 from the rows of the grid they read, which begin at row 3.
    val strip = new Array[Float](3 * 3 * 2)
    backend.halvingConv(grid.drop(3 * pitch * in), time - 3, pitch, in, weight, out, perChannel = false, 0, 3, strip)
    assertEquals(strip.toSeq, made.drop(2 * 3 * 2).toSeq)
    // Every channel on its own gives the same when the channels were not mixed anyway.
    val single = new Array[Float](5 * 3 * 2)
    backend.halvingConv(grid, time, pitch, in, backend.weight(Fixtures.f32Tensor("taps", out, 9, Array.tabulate(out * 9)(i => taps(i * in + i / 9)))), out, perChannel = true, -1, 5, single)
    assertEquals(single.toSeq, made.toSeq)
  }

  /** The sound input of a model that is here, with its encoder file. */
  private def hearing(model: String): Option[AudioInput] =
    scallama.model.ModelStore.projector(model).map(scallama.gguf.GgufFile.open).flatMap(AudioInput.open)

  // Rows of the eleven seconds: one per 40 ms, and one per 80 ms.
  for (model, rows) <- Seq("gemma4:e2b" -> 275, "nemotron-3.5-bolt:e4b" -> 275, "lfm3-audio:2b" -> 138, "lfm3-omni:2b" -> 138) do
    test(s"$model hears through an encoder of its own") {
      val question = "Write down exactly the words spoken in this recording, nothing else."
      val input    = hearing(model)
      assume(input.isDefined, s"model $model is not available locally")
      assume(Fixtures.hasCuda, "no CUDA device")
      assertEquals(input.get.prepare(speech).ok.rows, rows, model)
      Using.resource(Engine.load(model)) { engine =>
        assert(engine.supportsAudio, model)
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Audio(speech)))))
        val heard  = engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 60))().ok
        assert(heard.text.toLowerCase.replace(",", "").contains("ask what you can do for your country"), s"$model: ${heard.text}")
        assert(heard.promptTokens > rows && heard.promptTokens < rows + 40, s"$model: ${heard.promptTokens}")
      }
    }

  test("a long recording is heard in parts that give what the whole would") {
    val model = "lfm3-audio:2b"
    val input = hearing(model).collect { case lfm: Lfm3Audio => lfm }
    assume(input.isDefined && Fixtures.hasCuda, s"needs a CUDA device and $model")
    // A stretch of speech that is a whole number of rows long, six times over: after the
    // first repetitions a row hears just what the row one stretch earlier heard, wherever
    // the parts begin, so it has to be the same row.
    val period  = 137
    val stretch = Waveform.decode(speech, 16000).ok.take(period * 8 * 160)
    val samples = Array.tabulate(6 * stretch.length)(i => stretch(i % stretch.length))
    val audio   = scallama.audio.PreparedAudio(samples, input.get.rows(samples.length), "six times")
    assertEquals(audio.rows, 6 * period)
    Using.resource(scallama.cuda.CudaBackend()) { backend =>
      val rows = input.get.encoder(backend).encode(audio, 0, audio.rows)
      val dim  = rows.length / audio.rows
      for repetition <- 3 until 6 do
        // All but the last rows, which at the end of the recording have silence after them.
        val (now, before) = (rows.slice(repetition * period * dim, ((repetition + 1) * period - 2) * dim), rows.slice((repetition - 1) * period * dim, (repetition * period - 2) * dim))
        assert(Fixtures.relativeError(now, before) < 2e-2, s"repetition $repetition: ${Fixtures.relativeError(now, before)}")
      // The first repetition has silence before it and is not the same.
      assert(Fixtures.relativeError(rows.slice(0, period * dim), rows.slice(period * dim, 2 * period * dim)) > 0.05)
    }
    // Three stretches of thirty seconds for Gemma 4's encoder: each has rows of its own.
    hearing("gemma4:e2b").foreach(gemma => assertEquals(gemma.rows(70 * 16000), 750 + 750 + 250))
  }

  test("a transform is undone, and a spectrum in overlapping frames becomes the sound again") {
    for size <- Seq(1280, 30, 7) do
      val fourier = Fourier(size)
      val values  = Array.tabulate(size)(i => Math.sin(0.21 * i) + 0.3 * Math.cos(1.3 * i))
      val back    = fourier.inverseReal(fourier.forward(values).take(2 * (size / 2 + 1)).map(_.toFloat))
      values.indices.foreach(i => assertEqualsDouble(back(i), values(i), 1e-4, s"size $size, value $i"))

    // A tone, taken apart frame by frame as a codec gives it: the logarithm of every
    // frequency's magnitude, then the phases.
    val (size, hop, bins) = (1280, 320, 641)
    val tone    = Array.tabulate(24000)(i => 0.5 * Math.sin(2 * Math.PI * 440 * i / 24000))
    val window  = Spectrogram.hann(size, size)
    val fourier = Fourier(size)
    // Frames are centred: half a frame less a half hop of each end is padding.
    val padded = Array.fill((size - hop) / 2)(0.0) ++ tone ++ Array.fill(size)(0.0)
    val frames = (0 until tone.length / hop).map { f =>
      val waves = fourier.forward(Array.tabulate(size)(i => padded(f * hop + i) * window(i)))
      (0 until bins).map(k => Math.log(Math.max(Math.hypot(waves(2 * k), waves(2 * k + 1)), 1e-12)).toFloat) ++ (0 until bins).map(k => Math.atan2(waves(2 * k + 1), waves(2 * k)).toFloat)
    }
    val unwinding = Unwinding(size, hop)
    val sound     = frames.toArray.flatMap(frame => unwinding.frame(frame.toArray, 0, bins)).drop((size - hop) / 2)
    for i <- size until sound.length - size do assertEqualsDouble(sound(i).toDouble, tone(i), 2e-3, s"sample $i")
  }

  test("sound is written as a WAV file that is read back the same") {
    val samples = Array.tabulate(2400)(i => (0.8 * Math.sin(i * 0.05)).toFloat)
    val file    = Waveform.encode(samples, 24000)
    val back    = Waveform.decode(file, 24000).ok
    assertEquals(back.length, samples.length)
    samples.indices.foreach(i => assertEqualsFloat(back(i), samples(i), 1e-4f))
    assertEquals(Waveform.encode(Array(2f, -2f), 8000).drop(44).toSeq, Seq(0xff, 0x7f, 0x01, 0x80).map(_.toByte))
  }

  test("the sound of speech made piece by piece is the sound made in one go") {
    val voice = scallama.model.ModelStore.projector("lfm3-audio:2b").map(scallama.gguf.GgufFile.open).flatMap(scallama.audio.Lfm3Voice.open)
    assume(voice.isDefined && Fixtures.hasCuda, "needs a CUDA device and lfm3-audio:2b")
    Using.resource(scallama.cuda.CudaBackend()) { backend =>
      val speaker = voice.get.speaker(backend)
      val random  = scala.util.Random(11)
      // More frames than the codec takes at a time, in pieces of sizes that do not divide them.
      val frames = Array.fill(75 * voice.get.codebooks)(random.nextInt(voice.get.endCode))
      val whole  = speaker.sound(frames)
      assertEquals(whole.length, 75 * 1920)
      val sounding = speaker.Sounding()
      val pieces   = Seq(0, 1, 7, 13, 40, 75).sliding(2).toSeq.map { case Seq(from, until) =>
        sounding.more(frames.slice(from * voice.get.codebooks, until * voice.get.codebooks), from)
      }
      val joined = pieces.toArray.flatten ++ sounding.end()
      assertEquals(joined.length, whole.length)
      // The same but for the products, which the device computes otherwise for a few rows
      // than for many (0.5% here, spread evenly over the frames).
      assert(Fixtures.relativeError(joined, whole) < 2e-2, Fixtures.relativeError(joined, whole))
      (0 until 75).foreach(f => assert(Fixtures.relativeError(joined.slice(f * 1920, (f + 1) * 1920), whole.slice(f * 1920, (f + 1) * 1920)) < 5e-2, s"frame $f"))
      assertEquals(speaker.sound(Array.empty).length, 0)
    }
  }

  test("a model with a voice reads a text out and answers aloud, and hears what it said") {
    val model = "lfm3-audio:2b"
    assume(hearing(model).isDefined && Fixtures.hasCuda, s"needs a CUDA device and $model")
    Using.resource(Engine.load(model, EngineOptions(parallel = 2))) { engine =>
      assert(engine.speaks)
      def heard(sound: Array[Byte]): String =
        val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + "Transcribe the audio.", media = Seq(Media.Audio(sound)))))
        engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 60))().ok.text.toLowerCase
      val seeded = scallama.sampling.SamplingParams(seed = Some(7L))

      // Read out: a few seconds of speech at 24,000 samples per second that say the text.
      // The sound comes in stretches while it is made, which together are all of it.
      val stretches = scala.collection.mutable.ArrayBuffer.empty[Array[Float]]
      val said      = engine.readOut("The quick brown fox jumps over the lazy dog.", sampling = seeded)(stretches += _).ok
      assertEquals(said.rate, 24000)
      assertEquals(said.samples.length, said.steps * 1920)
      assert(stretches.length > 3, stretches.length)
      assertEquals(stretches.toArray.flatten.toSeq, said.samples.toSeq)
      assert(said.seconds > 1.5 && said.seconds < 8.0, said.seconds)
      assert(said.samples.map(Math.abs).max > 0.05f && said.samples.forall(s => Math.abs(s) <= 4f), "the sound has a level")
      assert(heard(Waveform.encode(said.samples, said.rate)).contains("quick brown fox"), heard(Waveform.encode(said.samples, said.rate)))

      // An answer in words and speech: the same sentence both ways.
      val asked  = Prompt.Chat(Seq(Message(Role.User, "What is the capital of France? Answer in one short sentence.")))
      val pieces = new StringBuilder
      val answer = engine.completeAloud(CompletionRequest(asked, seeded, maxTokens = 400))(pieces ++= _).ok
      assert(answer.text.contains("Paris"), answer.text)
      assertEquals(pieces.result(), answer.text)

      // An answer of a word or two is spoken as well, whatever is drawn.
      for seed <- 1L to 5L do
        val short = Prompt.Chat(Seq(Message(Role.User, "What is two plus two? Answer with one word.")))
        val said  = engine.completeAloud(CompletionRequest(short, scallama.sampling.SamplingParams(seed = Some(seed)), maxTokens = 300))().ok
        assert(said.text.toLowerCase.contains("four") && said.seconds > 0.3 && said.seconds < 5.0, s"seed $seed: '${said.text}', ${said.seconds} s")

      // While the model speaks, a request that is answered in writing is served beside it.
      val long    = Future(engine.readOut("One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, fifteen, sixteen.", sampling = seeded)().ok)
      val beside  = engine.complete(CompletionRequest(Prompt.Chat(Seq(Message(Role.User, "Say hello."))), scallama.sampling.SamplingParams.Greedy, maxTokens = 8))().ok
      assert(!long.isCompleted, "the written answer came while the model was still speaking")
      assert(beside.text.nonEmpty && Await.result(long, 120.seconds).seconds > 3.0)
      val spoken = heard(Waveform.encode(answer.samples, answer.rate))
      assert(spoken.contains("paris"), s"heard '$spoken' for the answer '${answer.text}'")

      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        def post(path: String, body: String): HttpResponse[Array[Byte]] =
          HttpClient.newHttpClient().send(
            HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}$path")).POST(HttpRequest.BodyPublishers.ofString(body)).build(),
            HttpResponse.BodyHandlers.ofByteArray(),
          )
        val file = post("/v1/audio/speech", """{"input": "Good morning.", "voice": "male"}""")
        assertEquals(file.statusCode, 200, String(file.body))
        assertEquals(String(file.body.take(4)), "RIFF")
        assert(Waveform.decode(file.body, 24000).ok.length > 12000)
        assertEquals(post("/v1/audio/speech", """{"voice": "male"}""").statusCode, 400)
        val chat = post("/v1/chat/completions", """{"messages":[{"role":"user","content":"Say hello in three words."}],"modalities":["text","audio"],"seed":7,"max_tokens":300}""")
        assertEquals(chat.statusCode, 200, String(chat.body))
        val message = ujson.read(chat.body)("choices")(0)("message")
        assertEquals(message("audio")("transcript").str, message("content").str)
        assert(message("content").str.nonEmpty && Waveform.decode(java.util.Base64.getDecoder.decode(message("audio")("data").str), 24000).ok.length > 12000)
        // Streamed: the words and the sound in pieces, which are the transcript and 16-bit samples.
        val stream = post("/v1/chat/completions", """{"messages":[{"role":"user","content":"Say hello in three words."}],"modalities":["text","audio"],"stream":true,"seed":7,"max_tokens":300}""")
        assertEquals(stream.statusCode, 200, String(stream.body))
        val deltas = String(stream.body).linesIterator.filter(_.startsWith("data: {")).map(line => ujson.read(line.drop(6))("choices")(0)("delta").obj).toSeq
        val sound  = deltas.flatMap(_.get("audio")).flatMap(_.obj.get("data")).map(data => java.util.Base64.getDecoder.decode(data.str))
        assert(deltas.flatMap(_.get("audio")).flatMap(_.obj.get("transcript")).map(_.str).mkString.nonEmpty)
        assert(sound.length > 1 && sound.map(_.length).sum > 24000 && String(stream.body).contains("[DONE]"), sound.length)
        val raw = post("/v1/audio/speech", """{"input": "Good morning.", "response_format": "pcm", "stream": true}""")
        assertEquals(raw.statusCode, 200)
        assert(raw.body.length > 24000 && raw.body.length % 2 == 0 && String(raw.body.take(4)) != "RIFF")
        assertEquals(String(post("/v1/audio/speech", """{"input": "Good morning.", "stream": true}""").body.take(4)), "RIFF")
      }
    }
    // A model without a voice says so.
    if hearing("gemma4:e2b").isDefined then Using.resource(Engine.load("gemma4:e2b"))(engine => assert(!engine.speaks && engine.readOut("Hello.")().isLeft))
  }

