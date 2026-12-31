package scallama

import scallama.audio.AudioInput
import Fixtures.ok
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role}
import scallama.video.{Ffmpeg, VideoPiece, Video}
import scallama.vision.{ImageInput, Qwen3Vision, Size}
import java.net.URI
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.file.{Files, Path}
import scala.concurrent.duration.Duration
import scala.jdk.CollectionConverters.*
import scala.util.Using

/** Video input: which frames are looked at and how they are laid out, reading files with
  * ffmpeg, and models that watch. The numbers expected of the layout are llama.cpp's for a
  * clip of ten seconds (240 frames of 720 × 358 at 24 per second).
  */
class VideoSuite extends munit.FunSuite:
  override val munitTimeout = Duration(10, "min")

  test("two frames per second are looked at, spread evenly, each pair with its time") {
    val numbers = Video.picked(240, 24.0, 768)
    assertEquals(numbers, IndexedSeq(0, 13, 25, 38, 50, 63, 75, 88, 101, 113, 126, 138, 151, 164, 176, 189, 201, 214, 226, 239))
    val times = (0 until 10).map(g => Video.stamp((numbers(2 * g) + numbers(2 * g + 1)) / 24.0 / 2))
    assertEquals(times, Seq("0.3", "1.3", "2.4", "3.4", "4.5", "5.5", "6.6", "7.6", "8.6", "9.7").map(t => s"<$t seconds>"))
    // At least four frames, never more than there are or than the model takes.
    assertEquals(Video.picked(30, 30.0, 768), IndexedSeq(0, 10, 19, 29))
    assertEquals(Video.picked(3, 30.0, 768), IndexedSeq(0, 1, 2))
    assertEquals(Video.picked(24 * 3600, 24.0, 768).length, 768)
    assertEquals(Video.picked(24 * 3600, 24.0, 768).last, 24 * 3600 - 1)
    // A time halfway between two decimals goes to the even one, as in C.
    assertEquals(Seq(1.25, 0.75, 2.0).map(Video.stamp), Seq("<1.2 seconds>", "<0.8 seconds>", "<2.0 seconds>"))
  }

  test("the sound of a video is dealt out to its pairs of frames") {
    // Ten seconds of sound at 16,000 samples per second, a row per 1,280 samples.
    val rows = Video.soundRows(Video.picked(240, 24.0, 384), 24.0, 160000, 16000, 1280, 125)
    assertEquals(rows.map(_(1)), IndexedSeq(13, 13, 13, 14, 13, 13, 13, 13, 13, 7))
    assertEquals(rows.map(_(0)), rows.map(_(1)).scanLeft(0)(_ + _).init)
    // Sound that ends before the video does: the last pair that has any takes the rest.
    val short = Video.soundRows(Video.picked(240, 24.0, 384), 24.0, 40000, 16000, 1280, 32)
    assertEquals(short.map(_(1)).sum, 32)
    assertEquals(short.map(_(1)).drop(3), IndexedSeq.fill(7)(0))
  }

  test("the frames of a video are made smaller the more there are") {
    assertEquals(Qwen3Vision.frameSize(20, Size(720, 358), 32, 4096), Some(Size(704, 352)))
    assertEquals(Qwen3Vision.frameSize(768, Size(1920, 1080), 32, 4096), Some(Size(224, 128)))
    // Sides shorter than a cell are enlarged, and a frame the encoder has no room for is none.
    assertEquals(Qwen3Vision.frameSize(4, Size(20, 10), 32, 4096), Some(Size(64, 32)))
    assertEquals(Qwen3Vision.frameSize(4, Size(1920, 1080), 32, 1024), None)
  }

  private lazy val speech = getClass.getResourceAsStream("/speech.wav").readAllBytes()

  /** Runs ffmpeg with `arguments` and gives the file it wrote. */
  private def made(extension: String, arguments: String*): Array[Byte] =
    val out = Files.createTempFile("scallama-test", extension)
    try
      val command = Seq(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error") ++ arguments :+ out.toString
      assertEquals(ProcessBuilder(command.asJava).inheritIO().start().waitFor(), 0, command.mkString(" "))
      Files.readAllBytes(out)
    finally Files.deleteIfExists(out): Unit

  /** A clip of `seconds` in one colour at twelve frames per second, with `sound` if given. */
  private def clip(colour: String, seconds: Int, sound: Option[Path] = None): Array[Byte] =
    val picture = Seq("-f", "lavfi", "-i", s"color=c=$colour:s=320x240:r=12:d=$seconds")
    made(".mp4", (picture ++ sound.toSeq.flatMap(file => Seq("-i", file.toString, "-shortest")) ++ Seq("-pix_fmt", "yuv420p"))*)

  private def withSpeech[A](use: Path => A): A = Ffmpeg.withFile(speech)(use)

  /** A model's ears without a model: 16,000 samples a second, 160 to a row. */
  private def listener: AudioInput = new AudioInput:
    def rate: Int = 16000
    def rows(samples: Int): Int = (samples + 159) / 160
    def rowSamples: Int = 160
    override def shortest: Int = 1
    def encoder(backend: scallama.backend.Backend): scallama.audio.SoundEncoder = throw new UnsupportedOperationException("not encoded here")

  test("ffmpeg reads what a video file says, its frames and its sound") {
    assume(Ffmpeg.available, "ffmpeg and ffprobe are not installed")
    Ffmpeg.withFile(withSpeech(sound => clip("red", 11, Some(sound)))) { file =>
      val info = Ffmpeg.probe(file).ok
      assertEquals((info.size, info.rate), (Size(320, 240), 12.0))
      assert(Math.abs(info.frames - 132) <= 2, info.frames)
      // Chosen frames at another size, one of them twice; and all of them at a steady rate.
      val frames = Ffmpeg.frames(file, Size(160, 128), scaled = true, Some(Seq(0, 5, 5, 100)), 0.0).ok
      assertEquals(frames.map(f => (f.width, f.height)), IndexedSeq.fill(4)((160, 128)))
      val middle = frames(2).rgb.slice(3 * (64 * 160 + 80), 3 * (64 * 160 + 80) + 3).map(_ & 0xff).toSeq
      assert(middle(0) > 200 && middle(1) < 60 && middle(2) < 60, middle)
      assert(Math.abs(Ffmpeg.frames(file, info.size, scaled = false, None, 2.0).ok.length - 22) <= 1)
      val heard = Ffmpeg.sound(file, 16000).ok
      assert(Math.abs(heard.length - 11 * 16000) < 3200, heard.length)
      // Only the asked stretch is decoded: five to six seconds, not the whole eleven.
      val stretch = Ffmpeg.sound(file, 16000, Some(scallama.tokenizer.Segment(5.0, 1.0))).ok
      assert(Math.abs(stretch.length - 16000) < 2000, stretch.length)
    }
    assert(Ffmpeg.withFile("this is no video".getBytes)(Ffmpeg.probe).isLeft)
    // A kind of file that does not say how many frames it has: they are counted.
    val counted = Ffmpeg.withFile(made(".webm", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=12:d=2", "-c:v", "libvpx"))(Ffmpeg.probe).ok
    assertEquals((counted.size, counted.rate, counted.frames), (Size(320, 240), 12.0, 24))
  }

  test("a playlist or a concat script is not followed to another file") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val benign = clip("red", 2)
    Ffmpeg.withFile(benign) { media =>
      val name = media.getFileName.toString
      def probe(script: String) = Ffmpeg.withFile(script.getBytes)(Ffmpeg.probe)
      val concat = probe(s"ffconcat version 1.0\nfile '$name'\n")
      assert(concat.isLeft, concat)
      val playlist = probe(s"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n$name\n#EXT-X-ENDLIST\n")
      assert(playlist.isLeft, playlist)
    }
  }

  test("a seek-dependent MP4 is read through the file descriptor, not a pipe") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    // Its frame table is at the end, and it is larger than the buffer a pipe is read through.
    val video = made(".mp4", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=12:d=30", "-pix_fmt", "yuv420p")
    val piped = ProcessBuilder(
      Seq(Ffmpeg.program("ffmpeg"), "-v", "error", "-i", "pipe:0", "-frames:v", "1", "-f", "null", "-").asJava,
    ).redirectErrorStream(true).start()
    val writer = Thread.ofPlatform().start { () =>
      try
        piped.getOutputStream.write(video)
        piped.getOutputStream.close()
      catch case _: java.io.IOException => ()
    }
    val why = new String(piped.getInputStream.readAllBytes())
    val code = piped.waitFor()
    writer.join(1000)
    assert(code != 0, s"the same bytes were read over a pipe: $why")
    Ffmpeg.withFile(video) { file =>
      assertEquals(Ffmpeg.probe(file).ok.size, Size(1280, 720))
      assertEquals(Ffmpeg.frames(file, Size(128, 72), scaled = true, Some(Seq(0, 20)), 0.0).ok.length, 2)
    }
  }

  test("WAV, MP3 and AIFF uploads are read through the file descriptor without a model") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val mp3  = withSpeech(sound => made(".mp3", "-i", sound.toString))
    val aiff = withSpeech(sound => made(".aiff", "-i", sound.toString))
    for (name, file) <- Seq("WAV" -> speech, "MP3" -> mp3, "AIFF" -> aiff) do
      val heard = Ffmpeg.withFile(file)(Ffmpeg.sound(_, 16000)).ok
      assert(Math.abs(heard.length - 11 * 16000) < 3200, s"$name: ${heard.length}")
    // An AIFF upload takes the same path as sound in a request, which is not a WAV.
    assert(listener.prepare(aiff).isRight)
  }

  test("the documented ffmpeg floor is the first release with the fd protocol") {
    assertEquals(Ffmpeg.major("ffmpeg version 5.1.7-0+deb12u1 Copyright (c) 2000-2024"), Some(5))
    assertEquals(Ffmpeg.major("ffmpeg version 6.0 Copyright (c) 2000-2024"), Some(6))
    assertEquals(Ffmpeg.major("ffmpeg version n7.1 Copyright (c) 2000-2024"), Some(7))
    assertEquals(Ffmpeg.major("ffmpeg version N-117000-gdeadbeef Copyright"), None)
  }

  test("the default bound on a program grows with the file, from a minute to half an hour") {
    assertEquals(Ffmpeg.bound(0).toSeconds, 60L)
    assertEquals(Ffmpeg.bound(2L * 1024 * 1024).toSeconds, 62L)
    assertEquals(Ffmpeg.bound(10L * 1024 * 1024 * 1024).toSeconds, 1800L)
  }

  test("a program that does not finish is stopped at the bound, with a clear error") {
    val began  = System.nanoTime()
    val result = Ffmpeg.run(Seq("sleep", "30"), java.time.Duration.ofMillis(200)) { input =>
      val _ = input.readAllBytes()
      Right(())
    }
    val millis = (System.nanoTime() - began) / 1_000_000
    result match
      case Left(why) => assert(why.contains("did not finish within"), why)
      case Right(_)  => fail("a program that hangs was not stopped")
    assert(millis < 5_000, s"$millis ms")
  }

  test("PCM read to EOF is refused when the child exits unsuccessfully") {
    def decode(status: Int) =
      val command = Seq("sh", "-c", s"printf '\\000\\000\\200\\077'; exit $status")
      Ffmpeg.run(command, java.time.Duration.ofSeconds(5))(input => Ffmpeg.pcm(input, 16000, 16).map(_.toVector))

    assertEquals(decode(0).ok, Vector(1.0f))
    val failed = decode(3)
    assert(failed.isLeft, failed)
  }

  test("a read that has what it needs ends the child while it still writes") {
    val began  = System.nanoTime()
    val result = Ffmpeg.run(Seq("sh", "-c", "printf abc; sleep 30"), java.time.Duration.ofSeconds(20)) { input =>
      val bytes = Array.ofDim[Byte](3)
      input.readNBytes(bytes, 0, 3)
      Right(new String(bytes, 0, 3, java.nio.charset.StandardCharsets.UTF_8))
    }
    val millis = (System.nanoTime() - began) / 1_000_000
    assertEquals(result, Right("abc"))
    assert(millis < 5_000, s"$millis ms")
  }

  test("a read that fails ends the child while it still writes") {
    val began  = System.nanoTime()
    val result = Ffmpeg.run(Seq("sh", "-c", "printf abc; sleep 30"), java.time.Duration.ofSeconds(20)) { input =>
      input.readNBytes(3)
      throw java.io.IOException("the reader gave up")
    }
    val millis = (System.nanoTime() - began) / 1_000_000
    assert(result.left.exists(_.contains("the reader gave up")), result)
    assert(millis < 5_000, s"$millis ms")
  }

  test("a fatal pipe reader error is reported before the child timeout") {
    val started = new java.util.concurrent.atomic.AtomicBoolean(false)
    val began   = System.nanoTime()
    val result  = Ffmpeg.run[Unit](Seq("sh", "-c", "printf x; exec sleep 30"), java.time.Duration.ofSeconds(8)) { input =>
      if input.read() != 'x'.toInt then Left("the child did not write the test marker")
      else
        Thread.currentThread().setUncaughtExceptionHandler((_, _) => ())
        started.set(true)
        throw new OutOfMemoryError("simulated PCM allocation failure")
    }
    val elapsed = System.nanoTime() - began
    assert(started.get(), result)
    assert(result.isLeft, result)
    assert(elapsed < java.time.Duration.ofSeconds(4).toNanos, clues(elapsed, result))
  }

  test("an interruption ends the child and leaves the interrupt flag set") {
    val answer = new java.util.concurrent.atomic.AtomicReference[Either[String, Unit]](null)
    val worker = Thread.ofPlatform().start { () =>
      answer.set(Ffmpeg.run(Seq("sh", "-c", "sleep 30"), java.time.Duration.ofSeconds(20)) { input =>
        input.readAllBytes()
        Right(())
      })
    }
    Thread.sleep(200)
    worker.interrupt()
    worker.join(5_000)
    assert(!worker.isAlive, "the interrupted caller did not return")
    assert(answer.get.left.exists(_.contains("interrupted")), answer.get)
    assert(worker.isInterrupted, "the interrupt flag was not restored")
  }

  test("a descendant that holds the output open does not leave the caller waiting") {
    val began  = System.nanoTime()
    val result = Ffmpeg.run(Seq("sh", "-c", "sleep 30 & wait"), java.time.Duration.ofMillis(200)) { input =>
      input.readAllBytes()
      Right(())
    }
    val millis = (System.nanoTime() - began) / 1_000_000
    assert(result.left.exists(_.contains("did not finish within")), result)
    assert(millis < 5_000, s"$millis ms")
  }

  test("a sound that passes the decoded-sound limit is refused and its child stopped") {
    val began = System.nanoTime()
    val result = Ffmpeg.run(Seq("sh", "-c", "while :; do printf '................'; done"), java.time.Duration.ofSeconds(20)) { input =>
      Ffmpeg.pcm(input, 16000, 4)
    }
    val millis = (System.nanoTime() - began) / 1_000_000
    assert(result.left.exists(_.contains("limit of 4")), result)
    assert(millis < 5_000, s"$millis ms")
  }

  test("a video without sound is absent, not refused") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val video = clip("red", 2)
    Ffmpeg.withFile(video) { file =>
      val sound = Ffmpeg.sound(file, 16000)
      assert(sound == Left(Ffmpeg.SoundFailure.Absent), sound)
      val info = Ffmpeg.probe(file).ok
      assertEquals(Video.soundtrack(file, info, listener, "digest"), Right(None))
    }
  }

  test("a video's sound refused for its length fails the video rather than being left out") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val video = withSpeech(sound => clip("blue", 3, Some(sound)))
    Ffmpeg.withFile(video) { file =>
      val info = Ffmpeg.probe(file).ok
      val sound = Ffmpeg.sound(file, 16000, None, budget = 1000)
      assert(sound.left.exists {
        case Ffmpeg.SoundFailure.Refused(why) => why.contains("1000")
        case Ffmpeg.SoundFailure.Absent       => false
      }, sound)
      val refused = Video.soundtrack(file, info, listener, "digest", budget = 1000)
      assert(refused.left.exists(_.contains("1000")), refused)
    }
  }

  test("a soundtrack is aligned through a file whose start timestamp is not zero") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val video = made(
      ".ts",
      "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=12:d=4",
      "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=4",
      "-output_ts_offset", "2.0", "-pix_fmt", "yuv420p",
    )
    Ffmpeg.withFile(video) { file =>
      val info = Ffmpeg.probe(file).ok
      assert(info.start > 1.0, s"the probe gave a start of ${info.start}")
      val whole = Video.soundtrack(file, info, listener, "whole").ok
      assert(whole.exists(audio => Math.abs(audio.samples.length - 4 * 16000) < 4000), whole.map(_.samples.length))
      // A part is sought by its offset from the file, as the frames of a part are.
      val part   = scallama.tokenizer.Segment(2.0, 1.0)
      val inPart = info.copy(frames = Math.rint(part.seconds * info.rate).toInt, start = info.start + part.from)
      val heard  = Video.soundtrack(file, inPart, listener, "part", Some(part)).ok
      assert(heard.exists(audio => Math.abs(audio.samples.length - 16000) < 2000), heard.map(_.samples.length))
    }
  }

  /** The inputs of a model that is here, with its encoder file. */
  private def inputs(model: String): Option[(ImageInput, Option[AudioInput])] =
    scallama.model.ModelStore.projector(model).map(scallama.gguf.GgufFile.open).flatMap { file =>
      ImageInput.open(file, 1024, 4096, 8).map(_ -> AudioInput.open(file))
    }

  test("delayed video audio is heard with the later frames") {
    assume(Ffmpeg.available, "needs ffmpeg and ffprobe with the fd protocol")
    val model = "lfm3-omni:2b"
    val encoders = inputs(model).flatMap((eyes, ears) => ears.map(eyes -> _))
    assume(encoders.isDefined, s"needs the $model projector")
    val (eyes, ears) = encoders.get
    val video = made(
      ".mkv",
      "-f", "lavfi", "-i", "color=c=blue:s=320x240:r=12:d=4",
      "-itsoffset", "2", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=2",
      "-c:a", "pcm_s16le", "-pix_fmt", "yuv420p",
    )
    val shown = Video.read(video, eyes, Some(ears), 4096).ok
    val (early, later) = shown.drop(2).span(_.isInstanceOf[VideoPiece.Sound])
    def hasTone(pieces: Seq[VideoPiece]): Boolean = pieces.exists {
      case VideoPiece.Sound(audio, first, count) =>
        audio.samples.iterator.slice(first * ears.rowSamples, (first + count) * ears.rowSamples).exists(sample => math.abs(sample) > 0.02f)
      case _ => false
    }
    assert(!hasTone(early), "the first pair ends before the soundtrack starts")
    assert(hasTone(later), "the tone must be heard later in the clip")
  }

  test("a video is laid out as pairs of frames with their times, and its sound between them") {
    val model = "lfm3-omni:2b"
    assume(Ffmpeg.available && inputs(model).isDefined, s"needs ffmpeg and $model")
    val (eyes, ears) = inputs(model).get
    val video        = withSpeech(sound => clip("blue", 11, Some(sound)))
    val shown        = Video.read(video, eyes, ears, 4096).ok
    // Twenty-two frames in eleven pairs: a time, a picture and the sound up to the next pair.
    val pictures = shown.collect { case VideoPiece.Picture(image) => image }
    assertEquals(pictures.length, 11)
    assert(pictures.init.forall(_.later.isDefined) && pictures.forall(_.tokens == 10 * 8), pictures.map(_.tokens))
    assertEquals(pictures.map(_.digest).distinct.length, 11)
    val times = shown.collect { case VideoPiece.Words(text) => text }
    assertEquals((times.length, times.head), (11, "<0.2 seconds>"))
    val sounds = shown.collect { case VideoPiece.Sound(audio, first, count) => (audio.rows, first, count) }
    assertEquals(sounds.map(_(2)).sum, sounds.head(0))
    assert(sounds.length == 11 && Math.abs(sounds.head(0) - 138) <= 2, sounds)
    assertEquals(shown.take(3).map(_.ordinal), Seq(0, 1, 2))
    // Without ears the same pictures and no sound.
    assertEquals(Video.read(video, eyes, None, 4096).ok.count { case _: VideoPiece.Sound => true; case _ => false }, 0)

    // With room for less, the frames are smaller and fewer pairs are shown, still from the
    // beginning of the video to its end, and all of the sound.
    val tight  = Video.read(video, eyes, ears, 600).ok
    val fewer  = tight.collect { case VideoPiece.Picture(image) => image }
    val needed = fewer.map(_.tokens + 8).sum + tight.collect { case VideoPiece.Sound(_, _, count) => count }.sum
    assert(fewer.length >= 2 && fewer.length < 11 && needed <= 600, (fewer.length, needed))
    assert(fewer.forall(p => p.tokens < 80 && p.tokens >= 48), fewer.map(_.tokens))
    // A little less room costs size only: all eleven pairs are still there.
    val smaller = Video.read(video, eyes, ears, 11 * 78 + 138).ok.collect { case VideoPiece.Picture(image) => image }
    assert(smaller.length == 11 && smaller.forall(_.tokens < 80), smaller.map(_.tokens))
    assertEquals(tight.collect { case VideoPiece.Sound(_, _, count) => count }.sum, sounds.head(0))
    val last = tight.collect { case VideoPiece.Words(text) => text }.last
    assert(last.stripPrefix("<").takeWhile(_ != ' ').toDouble > 9.0, last)
  }

  test("frames one by one are as many per second as there is room for") {
    val model = "gemma4:e2b"
    assume(Ffmpeg.available && inputs(model).isDefined, s"needs ffmpeg and $model")
    val (eyes, _) = inputs(model).get
    val video     = clip("red", 6)
    def frames(room: Int) = Video.read(video, eyes, None, room).ok.collect { case VideoPiece.Picture(image) => image }
    def words(room: Int)  = Video.read(video, eyes, None, room).ok.collect { case VideoPiece.Words(text) => text }
    // Four per second where they fit, with the time behind the first and after five seconds.
    assertEquals(frames(100000).length, 24)
    assertEquals(words(100000), Seq("Video:", "[0m0.00s]", "[0m5.00s]"))
    // With room for a quarter of that, frames are smaller first and then fewer.
    val usual = frames(100000).head.tokens
    val room  = 6 * (usual + 8)
    val few   = frames(room)
    assert(few.length >= 6 && few.length < 24 && few.map(_.tokens + 8).sum <= room, (few.length, few.map(_.tokens)))
    assert(few.forall(p => p.tokens <= usual && p.tokens >= eyes.frameFloor - 12), (usual, few.map(_.tokens)))
    assertEquals(words(room).last, "[0m5.00s]")
  }

  test("the stills path keeps no more than its byte budget of frames") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val eyes = new ImageInput:
      def cell: Int = 16
      def targetSize(width: Int, height: Int): Size = Size(1280, 720)
      def reading: scallama.model.Reading = scallama.model.Reading.InOrder
      def encoder(backend: scallama.backend.Backend): scallama.vision.ImageEncoder = throw new UnsupportedOperationException("not encoded here")
    val video = made(".mp4", "-f", "lavfi", "-i", "color=c=red:s=1280x720:r=12:d=60", "-pix_fmt", "yuv420p")
    val pictures = Video.read(video, eyes, None, 10_000_000).ok.collect { case VideoPiece.Picture(image) => image }
    val bytes    = pictures.map(image => image.image.width.toLong * image.image.height * 3).sum
    assert(bytes <= MediaLimits.VideoFrameBytes, s"${pictures.length} frames, $bytes bytes")
    assert(pictures.length < 60 * 4, pictures.length)
  }

  test("sound in other formats than WAV is decoded by ffmpeg") {
    val model = "lfm3-audio:2b"
    assume(Ffmpeg.available && scallama.model.ModelStore.projector(model).isDefined, s"needs ffmpeg and $model")
    val ears = scallama.model.ModelStore.projector(model).map(scallama.gguf.GgufFile.open).flatMap(AudioInput.open).get
    val mp3  = withSpeech(sound => made(".mp3", "-i", sound.toString))
    assert(Math.abs(ears.prepare(mp3).ok.rows - ears.prepare(speech).ok.rows) <= 2)
    assert(ears.prepare("neither sound nor anything else".getBytes).isLeft)
  }

  // A test for each model: one that is missing is a skip of its own and hides no other.
  for model <- Seq("lfm3-vl:2b", "qwen3-vl:4b", "gemma4:e2b") do
    test(s"$model watches a video, in pairs of frames or frame by frame") {
      assume(Ffmpeg.available, "ffmpeg and ffprobe are not installed")
      assume(scallama.model.ModelStore.resolve(model).isRight, s"model $model is not available locally")
      assume(Fixtures.hasCuda, "no CUDA device")
      val question = "What colour fills the picture in this video? Answer with one word."
      Using.resource(Engine.load(model)) { engine =>
        def colourOf(colour: String) =
          val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Video(clip(colour, 2))))))
          // Room for a model that thinks aloud before it answers.
          engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 150))().ok
        val seen = colourOf("red")
        assert(seen.text.toLowerCase.contains("red"), s"$model: ${seen.text}")
        assert(colourOf("green").text.toLowerCase.contains("green"), model)
        // Two seconds are four frames in two pairs of eighty rows, or eight frames one by one.
        assert(seen.promptTokens > 160, s"$model: ${seen.promptTokens}")
      }
    }

  /** A video of one colour after the other, `seconds` each. */
  private def colours(seconds: Int, names: String*): Array[Byte] =
    val pictures = names.flatMap(colour => Seq("-f", "lavfi", "-i", s"color=c=$colour:s=320x240:r=12:d=$seconds"))
    val joined   = names.indices.map(i => s"[$i:v]").mkString + s"concat=n=${names.length}:v=1[out]"
    made(".mp4", (pictures ++ Seq("-filter_complex", joined, "-map", "[out]", "-pix_fmt", "yuv420p"))*)

  test("frame storage reserves a drain buffer and keeps only selected frames") {
    val size = Size(2, 2)
    val bytes = Array.tabulate[Byte](120)(_.toByte)
    def read(cap: Long) = Ffmpeg.readFrames(java.io.ByteArrayInputStream(bytes), size, Some(Seq(0, 9)), cap)
    assertEquals(read(36).ok.map(_.rgb.head), Vector(0.toByte, 108.toByte))
    assert(read(35).isLeft)
    assert(read(11).isLeft)
  }

  test("a five-minute video fits the part limit, and a longer one beyond the work bound is refused") {
    val eyes = new ImageInput:
      def cell: Int = 16
      def targetSize(width: Int, height: Int): Size = Size(64, 64)
      def reading: scallama.model.Reading = scallama.model.Reading.InOrder
      def encoder(backend: scallama.backend.Backend): scallama.vision.ImageEncoder = throw new UnsupportedOperationException("not encoded here")
    // In this room a part is two seconds long, so five minutes is 150 parts.
    val five = Video.parts(scallama.video.VideoInfo(Size(320, 240), 1.0, 300, 0.0), eyes, None, 200)
    assertEquals(five.ok.length, 150)
    Preparation.during(ServingLimits.resolve(64L << 20, Map.empty).copy(videoParts = 2), 0) {
      val remaining = Preparation.current.get
      assert(remaining.part().isRight)
      assert(Video.parts(scallama.video.VideoInfo(Size(320, 240), 1.0, 4, 0), eyes, None, 200).isLeft)
      assert(remaining.part().isRight)
      assert(remaining.part().isLeft)
    }
    val tooMany = Video.parts(scallama.video.VideoInfo(Size(320, 240), 1.0, 513, 0.0), eyes, None, 200)
    assert(tooMany.left.exists(why => why.contains("256") && why.contains("257")), tooMany)
    val endless = Video.parts(scallama.video.VideoInfo(Size(320, 240), 1e-300, Int.MaxValue, 0.0), eyes, None, 1000000)
    assert(endless.isLeft, endless)
  }

  test("video part planning refuses a soundtrack over the request sample budget") {
    assume(Ffmpeg.available, "needs ffmpeg and ffprobe with the fd protocol")
    val model = "lfm3-omni:2b"
    val encoders = inputs(model)
    assume(encoders.exists(_._2.nonEmpty), s"needs the $model projector")
    val (eyes, ears) = encoders.get
    val video = made(
      ".mkv",
      "-f", "lavfi", "-i", "color=c=blue:s=128x128:r=2:d=192",
      "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=192",
      "-c:a", "pcm_s16le", "-pix_fmt", "yuv420p",
    )
    val limits = ServingLimits.resolve(3L << 30, Map.empty)
    def plan(budget: ServingLimits) = Preparation.during(budget, video.length.toLong) {
      Video.parts(video, eyes, ears, 3072)
    }
    assert(plan(limits.copy(samples = 4_000_000L)).ok.size > 1)
    val planned = plan(limits)
    assert(planned.isLeft, planned)
  }

  test("a long video is cut into parts that fit, and a part is shown with the times of the whole") {
    val model = "lfm3-vl:2b"
    assume(Ffmpeg.available && inputs(model).isDefined, s"needs ffmpeg and $model")
    val (eyes, ears) = inputs(model).get
    val video = colours(8, "red", "green", "blue")
    // With room for all of it there is one part; with less, parts of the same length that cover it.
    assertEquals(Video.parts(video, eyes, ears, 100000).ok, Seq(scallama.tokenizer.Segment(0.0, 24.0)))
    val parts = Video.parts(video, eyes, ears, 1024).ok
    assert(parts.length > 1 && parts.forall(p => Math.abs(p.seconds - 24.0 / parts.length) < 1e-9), parts)
    assertEqualsDouble(parts.last.until, 24.0, 1e-9)
    parts.zip(parts.drop(1)).foreach((a, b) => assertEqualsDouble(a.until, b.from, 1e-9))
    // A part is a short video of its own: as many frames as its length asks for, at their usual
    // size, and the times written with them go on from where the part begins.
    val shown   = Video.read(video, eyes, ears, 1024, Some(parts(1))).ok
    val stamped = shown.collect { case VideoPiece.Words(text) => text.filter(c => c.isDigit || c == '.').toDouble }
    assert(stamped.nonEmpty && stamped.forall(t => t >= parts(1).from && t <= parts(1).until), s"$stamped in ${parts(1)}")
    assertEquals(shown.count(_.isInstanceOf[VideoPiece.Picture]), Math.max(2, Math.rint(parts(1).seconds).toInt))
    // The frames of a part are not taken for those of another, or of the whole.
    def names(part: Option[scallama.tokenizer.Segment]) = Video.read(video, eyes, ears, 1024, part).ok.collect { case VideoPiece.Picture(image) => image.digest }.toSet
    assert(names(Some(parts(0))).intersect(names(Some(parts(1)))).isEmpty && names(None).intersect(names(Some(parts(0)))).isEmpty)
  }

  test("a model answers about a long video from notes on its parts and a second look, also over HTTP") {
    val model = "lfm3-vl:2b"
    assume(Ffmpeg.available && scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"needs ffmpeg, a CUDA device and $model")
    val video = colours(8, "red", "green", "blue", "yellow")
    // In a context this small the half minute does not fit at once.
    Using.resource(Engine.load(model, EngineOptions(contextSize = 1536))) { engine =>
      val noted   = scala.collection.mutable.ArrayBuffer.empty[Int]
      val watched = engine.watch(video, "Which colour fills the picture at the very end of the video? Answer with one word.")((i, _) => noted += i).ok
      assert(watched.notes.length > 2, watched.notes)
      assertEquals(noted.toSeq, (1 to watched.notes.length).toSeq)
      assert(watched.notes.head.text.toLowerCase.contains("red") && watched.notes.last.text.toLowerCase.contains("yellow"), watched.notes.map(_.text))
      assert(watched.answer.toLowerCase.contains("yellow"), watched)
      assert(watched.looked.nonEmpty && watched.looked.forall(i => i >= 1 && i <= watched.notes.length), watched.looked)
      // The notes are made once: another question about the same video makes none.
      val again = engine.watch(video, "Which colour is shown first in the video? Answer with one word.")((i, _) => noted += i).ok
      assert(again.answer.toLowerCase.contains("red"), again)
      assertEquals(noted.length, watched.notes.length)
      // A time that the question names is looked at by itself.
      val timed = engine.watch(video, "Which colour fills the picture at 0:20 in the video? Answer with one word.")().ok
      assert(timed.answer.toLowerCase.contains("blue") && timed.found.exists(_.startsWith("Around 0:20")), timed)

      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        def post(body: String): HttpResponse[String] =
          HttpClient.newHttpClient().send(
            HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/chat/completions")).POST(HttpRequest.BodyPublishers.ofString(body)).build(),
            HttpResponse.BodyHandlers.ofString(),
          )
        val data  = java.util.Base64.getEncoder.encodeToString(video)
        val reply = post(s"""{"messages":[{"role":"user","content":[{"type":"text","text":"Which colour comes right after green in the video? Answer with one word."},{"type":"input_video","input_video":{"data":"$data"}}]}],"video_parts":true}""")
        assertEquals(reply.statusCode, 200, reply.body)
        val json = ujson.read(reply.body)
        assert(json("choices")(0)("message")("content").str.toLowerCase.contains("blue"), reply.body.take(600))
        assertEquals(json("video_notes").arr.length, watched.notes.length)
        assertEquals(post("""{"messages":[{"role":"user","content":"No video here."}],"video_parts":true}""").statusCode, 400)
      }
    }
  }

  test("the watcher shares a request's decoded pixels among its visits, so a long video is seen to its end") {
    val model = "lfm3-vl:2b"
    assume(Ffmpeg.available && scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"needs ffmpeg, a CUDA device and $model")
    val video = colours(8, "red", "green", "blue", "yellow")
    Using.resource(Engine.load(model, EngineOptions(contextSize = 1536))) { engine =>
      val plenty = ServingLimits.resolve(8L << 30, Map.empty)
      def watched(pixels: Long) = Preparation.during(plenty.copy(pixels = pixels), 0) {
        val result = engine.watch(video, "Which colour fills the picture at the very end of the video? Answer with one word.")()
        (result, pixels - Preparation.current.get.pixelRoom)
      }
      val (first, spent) = watched(plenty.pixels)
      assert(first.ok.notes.length > 2 && spent > 0, (first, spent))
      // With half the pixels that took, every part is still seen, in fewer frames.
      val (half, _) = watched(spent / 2)
      val notes = half.ok.notes
      assertEquals(notes.map(_.part), first.ok.notes.map(_.part))
      assert(notes.head.text.toLowerCase.contains("red") && notes.last.text.toLowerCase.contains("yellow"), notes.map(_.text))
    }
  }

  test("a model with ears hears what is said in a video, also over HTTP") {
    val model = "lfm3-omni:2b"
    assume(Ffmpeg.available && scallama.model.ModelStore.resolve(model).isRight && Fixtures.hasCuda, s"needs ffmpeg, a CUDA device and $model")
    val video    = withSpeech(sound => clip("blue", 11, Some(sound)))
    val question = "Write down exactly the words spoken in this video, nothing else."
    Using.resource(Engine.load(model)) { engine =>
      val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + question, media = Seq(Media.Video(video)))))
      val heard  = engine.complete(CompletionRequest(prompt, scallama.sampling.SamplingParams.Greedy, maxTokens = 60))().ok
      assert(heard.text.toLowerCase.replace(",", "").contains("ask what you can do for your country"), heard.text)
      // Eleven pairs of eighty rows and the rows of eleven seconds of sound.
      assert(heard.promptTokens > 11 * 80 + 130, heard.promptTokens)

      Using.resource(OpenAiServer(engine, new java.net.InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        def post(part: String): HttpResponse[String] =
          HttpClient.newHttpClient().send(
            HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/chat/completions"))
              .POST(HttpRequest.BodyPublishers.ofString(s"""{"messages":[{"role":"user","content":[$part,{"type":"text","text":"$question"}]}],"think":false,"temperature":0,"max_tokens":60}""")).build(),
            HttpResponse.BodyHandlers.ofString(),
          )
        val data = java.util.Base64.getEncoder.encodeToString(video)
        for part <- Seq(s"""{"type":"input_video","input_video":{"data":"$data"}}""", s"""{"type":"video_url","video_url":{"url":"data:video/mp4;base64,$data"}}""") do
          val said = post(part)
          assertEquals(said.statusCode, 200, said.body)
          assert(ujson.read(said.body)("choices")(0)("message")("content").str.toLowerCase.replace(",", "").contains("ask what you can do for your country"), said.body)
        assertEquals(post("""{"type":"input_video","input_video":{"data":"AAAA"}}""").statusCode, 400)
      }
    }
  }
