package scallama.video

import java.nio.file.Files
import scallama.Fixtures.ok
import scallama.backend.Backend
import scallama.model.Reading
import scallama.vision.{ImageEncoder, ImageInput, Size, VideoReading}

/** What a video loses when there is not room for all of it. */
class VideoRoomSuite extends munit.FunSuite:
  test("with less room the pictures of a video get smaller, and only the smallest get fewer") {
    assume(Ffmpeg.available, "needs ffmpeg 6.0 or newer with the fd protocol")
    val file  = Files.createTempFile("scallama-video", ".mp4")
    val video =
      try
        val command = Seq(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=12:d=6", "-pix_fmt", "yuv420p", file.toString)
        assertEquals(ProcessBuilder(command*).inheritIO().start().waitFor(), 0)
        Files.readAllBytes(file)
      finally Files.delete(file)
    for how <- Seq(VideoReading.Stills, VideoReading.Pairs(768)) do
      // A reader of pictures that needs no model: every picture as it is, in whole cells.
      val eyes = new ImageInput:
        def cell: Int = 16
        def targetSize(width: Int, height: Int): Size = Size(width / cell * cell, height / cell * cell)
        def reading: Reading = Reading.InOrder
        override def video: VideoReading = how
        def encoder(backend: Backend): ImageEncoder = throw new UnsupportedOperationException("not encoded here")
      def rows(room: Int) = Video.read(video, eyes, None, room).ok.collect { case VideoPiece.Picture(image) => image.tokens }
      val all = rows(1_000_000)
      // What each picture takes beside its own rows is the same whatever its size: the time in front of it.
      val around = 8
      val rooms  = Iterator.iterate(all.map(_ + around).sum)(_ * 4 / 5).takeWhile(_ >= 2 * (eyes.frameFloor + around)).toSeq
      val seen   = rooms.map(room => room -> rows(room))
      for (room, shown) <- seen do
        assert(shown.map(_ + around).sum <= room, s"$how: ${shown.size} pictures of ${shown.headOption} rows in $room")
        // One more of about the smallest size that a model still makes sense of would not have fitted.
        val more = (shown.size + 1) * (eyes.frameFloor * 5 / 4 + around)
        assert(shown.size == all.size || more > room, s"$how: ${shown.size} of ${all.size} pictures in $room, each with ${shown.head} rows")
      assert(seen.exists((_, shown) => shown.size == all.size && shown.head < all.head), s"$how: no room in which they are only smaller")
      assert(seen.last(1).size < all.size, s"$how: never fewer")
  }
