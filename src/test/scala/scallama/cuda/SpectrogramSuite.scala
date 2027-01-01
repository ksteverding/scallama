package scallama.cuda

import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend, Loudness}

class SpectrogramSuite extends CardSuite:
  // An identity filter exposes each frequency before any two bins can
  // cancel in a comparison. Include silence, DC and the Nyquist bin.
  private def check(b: Backend, size: Int): Unit =
    val bins = size / 2 + 1
    val random = Fixtures.randomVector(size, 211)
    val sound = random ++ Array.fill(size)(0f) ++ Array.fill(size)(1f) ++ Array.tabulate(size)(i => if i % 2 == 0 then -1f else 1f)
    val frames = sound.length / size
    val samples = b.alloc(sound.length)
    b.write(samples, sound, sound.length)
    val window = b.weight(Fixtures.f32Tensor("window", 1, size, Array.fill(size)(1f)))
    val diagonal = Array.tabulate(bins * bins)(i => if i / bins == i % bins then 1f else 0f)
    val filters = b.weight(Fixtures.f32Tensor("bins", bins, bins, diagonal))
    val out = b.alloc(frames * bins)
    val reference = Array.tabulate(frames * bins) { index =>
      val start = index / bins * size
      val k = index % bins
      def dot(turn: Double => Double): Double =
        (0 until size).iterator.map(i => sound(start + i) * turn(2 * Math.PI * ((i * k) % size) / size)).sum
      val re = dot(Math.cos)
      val im = dot(Math.sin)
      re * re + im * im
    }
    for law <- Seq(Loudness.LogPower(1e-12), Loudness.LogMagnitude(1e-6), Loudness.LogPowerAnd(1e-5)) do
      b.spectrogram(samples, frames, size, size, window, filters, bins, law, out)
      val heard = new Array[Float](reference.length)
      b.read(out, 0, heard)
      for i <- heard.indices do
        val expected = law.heard(law.measured(reference(i)))
        assertEqualsDouble(heard(i).toDouble, expected, 3e-6, clues(size, law, i / bins, i % bins))

  test("CPU spectrogram bins agree with the direct transform") {
    Using.resource(CpuBackend())(b => Seq(400, 512, 257, 1024).foreach(check(b, _)))
  }

  test("CPU mel bands handle empty filters and reuse storage through overlapping frames") {
    Using.resource(CpuBackend()) { b =>
      val (size, frames, hop) = (8, 17, 3)
      val samples = Array.tabulate((frames - 1) * hop + size)(i => (i % 17 - 8).toFloat)
      samples(0) = Float.NaN
      val window = b.weight(Fixtures.f32Tensor("window", 1, size, Array.fill(size)(1f)))
      val bins = size / 2 + 1
      val data = Array.fill(2 * bins)(0f)
      data(bins) = 1f
      data(2 * bins - 1) = 0.5f
      val filters = b.weight(Fixtures.f32Tensor("bands", 2, bins, data))
      val out = b.alloc(2 * frames)
      val law = Loudness.LogPowerAnd(1e-5)
      b.spectrogram(samples, frames, hop, size, window, filters, 2, law, out)
      assert(out(0).isNaN && out(1).isNaN)
      for frame <- 1 until frames do
        val row = samples.slice(frame * hop, frame * hop + size)
        val dc = row.sum
        val last = row.indices.map(i => if i % 2 == 0 then row(i) else -row(i)).sum
        assertEquals(out(2 * frame), law.heard(0).toFloat)
        assertEquals(out(2 * frame + 1), law.heard(dc * dc + 0.5 * last * last).toFloat)
    }
  }

  test("CUDA spectrogram bins agree with the direct transform") {
    assume(Fixtures.hasCuda, "requires CUDA")
    Using.resource(CudaBackend())(b => Seq(400, 512, 257, 1024).foreach(check(b, _)))
  }
