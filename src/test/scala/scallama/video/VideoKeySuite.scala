package scallama.video

import scallama.Fixtures.ok
import scallama.audio.AudioInput
import scallama.model.{BigHeaders, ModelStore}
import scallama.gguf.GgufFile
import scallama.tokenizer.Segment
import scallama.vision.ImageInput
import java.nio.file.Files
import scala.jdk.CollectionConverters.*

/** What a frame or a sound of a video is known again by: the same excerpt asked twice has the
  * same names, and excerpts that take other frames do not share one. A warm slot keeps the
  * rows of what was named, so a name that two different frames share gives the wrong rows.
  * Reads files and the image encoder's settings only; no device.
  */
class VideoKeySuite extends munit.FunSuite:
  private def opened(file: GgufFile): Option[(ImageInput, Option[AudioInput])] =
    ImageInput.open(file, 1024, 4096, 8).map(_ -> AudioInput.open(file))
  /** The encoders' settings, from the head of the published file. */
  private def inputs(model: String): (ImageInput, Option[AudioInput]) = BigHeaders.projector(model)(file => opened(file).get)

  /** A video of `names.length` seconds, one colour a second, 320 × 240 at twelve frames a second, with a tone. */
  private def colours(names: String*): Array[Byte] =
    val pictures = names.flatMap(colour => Seq("-f", "lavfi", "-i", s"color=c=$colour:s=320x240:r=12:d=1"))
    val tone     = Seq("-f", "lavfi", "-i", s"sine=frequency=440:sample_rate=16000:duration=${names.length}")
    val joined   = names.indices.map(i => s"[$i:v]").mkString + s"concat=n=${names.length}:v=1[out]"
    val out      = Files.createTempFile("scallama-test", ".mp4")
    try
      val command = Seq(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error") ++ pictures ++ tone ++ Seq("-filter_complex", joined, "-map", "[out]", "-map", s"${names.length}:a", "-shortest", "-pix_fmt", "yuv420p", out.toString)
      assertEquals(ProcessBuilder(command.asJava).inheritIO().start().waitFor(), 0, command.mkString(" "))
      Files.readAllBytes(out)
    finally Files.deleteIfExists(out): Unit

  private lazy val video = colours("red", "green", "blue", "yellow", "white", "black")

  test("two excerpts that begin together and differ in length do not share the names of their pairs of frames or their sound") {
    val model = "lfm3-omni:2b"
    assume(Ffmpeg.available, "needs ffmpeg")
    val (eyes, ears) = inputs(model)
    def read(seconds: Double, from: Double = 0.0) = Video.read(video, eyes, ears, 4096, Some(Segment(from, seconds))).ok
    def pictures(shown: Seq[VideoPiece]) = shown.collect { case VideoPiece.Picture(image) => image }
    def sounds(shown: Seq[VideoPiece]) = shown.collect { case VideoPiece.Sound(audio, _, _) => audio.digest }.distinct
    val (one, two) = (read(1.0), read(2.0))
    // They look at different frames, so no pair is taken for one of the other excerpt.
    assertEquals(pictures(one).map(_.digest).toSet.intersect(pictures(two).map(_.digest).toSet), Set.empty[String])
    assertNotEquals(sounds(one), sounds(two))
    // What is asked twice is known again; a part that begins elsewhere is not the same.
    assertEquals(pictures(read(2.0)).map(_.digest), pictures(two).map(_.digest))
    assertEquals(sounds(read(2.0)), sounds(two))
    assertEquals(pictures(read(2.0, 3.0)).map(_.digest).toSet.intersect(pictures(two).map(_.digest).toSet), Set.empty[String])
    // Whatever shares a name is the same picture.
    val all = Seq(one, two, read(2.0, 3.0), read(1.5), read(6.0)).flatMap(pictures)
    all.groupBy(_.digest).foreach { (name, same) =>
      assert(same.forall(p => p.image.rgb.sameElements(same.head.image.rgb) && p.later.map(_.rgb.toSeq) == same.head.later.map(_.rgb.toSeq)), name)
    }
  }

  test("frames one by one identify both the decoded stretch and its sampling rate") {
    val model = "gemma4:e2b"
    assume(Ffmpeg.available, "needs ffmpeg")
    val (eyes, _) = inputs(model)
    def digests(seconds: Double, room: Int) = Video.read(video, eyes, None, room, Some(Segment(0.0, seconds))).ok.collect { case VideoPiece.Picture(image) => image.digest }
    val one = digests(1.0, 100000)
    assertEquals(one.size, 4)
    assertEquals(digests(1.0, 100000), one)
    assertEquals(digests(2.0, 100000).toSet.intersect(one.toSet), Set.empty[String])
    // With room for fewer the excerpts are sampled at other times and share none.
    val tight = 3 * (eyes.rowsOf(eyes.targetSize(320, 240)) + 8)
    assertEquals(digests(1.0, tight).toSet.intersect(one.toSet), Set.empty[String])
  }

  test("fractional stretches with the same rounded frame count identify their own sound and frames") {
    val model = "lfm3-omni:2b"
    assume(Ffmpeg.available, "needs ffmpeg")
    val (eyes, ears) = inputs(model)
    def read(seconds: Double) = Video.read(video, eyes, ears, 4096, Some(Segment(0.0, seconds))).ok
    val short = read(1.0)
    val long = read(1.03)
    def audio(shown: Seq[VideoPiece]) = shown.collectFirst { case VideoPiece.Sound(a, _, _) => a }.get
    def frames(shown: Seq[VideoPiece]) = shown.collect { case VideoPiece.Picture(p) => p.digest }
    assert(audio(short).samples.length < audio(long).samples.length)
    assertNotEquals(audio(short).digest, audio(long).digest)
    assertEquals(frames(short).toSet.intersect(frames(long).toSet), Set.empty[String])
  }

  test("audio sources distinguish counts when two frame budgets split the same recording") {
    import scallama.{Preparation, Prepared, Prompt, PromptEncoder, ServingLimits}
    import scallama.tokenizer.{ChatTemplate, Media, Message, Role, Tokenizer}
    val model = "lfm3-omni:2b"
    assume(Ffmpeg.available && ModelStore.resolve(model).isRight, s"needs ffmpeg and the tokenizer of $model")
    val (eyes, ears) = inputs(model)
    scala.util.Using.resource(GgufFile.open(ModelStore.resolve(model).ok)) { weights =>
      val tokenizer = Tokenizer.fromGguf(weights)
      val encoder = PromptEncoder(model, tokenizer, Some(ChatTemplate.Lfm3), Some(eyes), ears, false, 4096)
      val prompt = Prompt.Chat(Seq(Message(Role.User, Message.MediaMark + "?", media = Seq(Media.Video(video)))))
      def first(pixels: Long) = Preparation.during(ServingLimits.resolve(3L << 30, Map.empty).copy(pixels = pixels), 0) {
        encoder.encode(prompt).ok.sources.collectFirst { case (id, Prepared.Sound(a, 0, count)) => (id, a.digest, count) }.get
      }
      val short = first(320L * 240 * 16)
      val long = first(320L * 240 * 4)
      assertEquals(short._2, long._2)
      assert(short._3 < long._3, clues(short, long))
      assertNotEquals(short._1, long._1)
      assertEquals(first(320L * 240 * 4), long)
    }
  }

  test("a video's length comes from its average rate, not from ffprobe's guess from timestamps") {
    // What ffprobe 6.0 says of a 192-second MKV at two frames a second that FFmpeg 6.0 wrote.
    val said = Seq("width=128", "height=128", "r_frame_rate=500/1", "avg_frame_rate=2/1", "start_time=0.000000", "nb_frames=N/A", "nb_read_packets=384")
    assertEqualsDouble(Ffmpeg.videoInfo(said.iterator).ok.seconds, 192.0, 1e-9)
    // Without an average rate, the guessed one is all there is.
    val unknown = said.map(line => if line.startsWith("avg") then "avg_frame_rate=0/0" else line)
    assertEqualsDouble(Ffmpeg.videoInfo(unknown.iterator).ok.seconds, 0.768, 1e-9)
    assert(Ffmpeg.videoInfo(Iterator("width=128", "height=128", "avg_frame_rate=0/0", "r_frame_rate=0/0", "nb_read_packets=3")).isLeft)
  }
