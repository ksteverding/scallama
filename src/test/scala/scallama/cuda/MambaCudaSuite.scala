package scallama.cuda

import scallama.{CardSuite, SoftCard}
import scallama.Fixtures.{f32Tensor, hasCuda, randomVector, relativeError}
import scallama.backend.{Backend, CpuBackend, KeptAfter, MambaShape, MambaWeights, Span}
import scala.util.Using

class MambaCudaSuite extends CardSuite:
  // Several backends, each of which compiles its kernels on a machine that never ran them.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private def weights(b: Backend, shape: MambaShape): MambaWeights[b.Weight] =
    import shape.*
    MambaWeights(
      b.weight(f32Tensor("taps", mixedDim, kernel, randomVector(mixedDim * kernel, 1, 0.4f))),
      b.weight(f32Tensor("bias", 1, mixedDim, randomVector(mixedDim, 2, 0.3f))),
      b.weight(f32Tensor("dt", 1, heads, randomVector(heads, 3))),
      b.weight(f32Tensor("a", heads, 1, randomVector(heads, 4).map(v => -0.2f - Math.abs(v)))),
      b.weight(f32Tensor("d", heads, 1, randomVector(heads, 5))),
      b.weight(f32Tensor("gain", groups, groupDim, randomVector(inner, 6).map(_ + 1f))))

  private def compare(card: CudaBackend, cpu: CpuBackend, shape: MambaShape): Unit =
    import shape.*
    val w = weights(card, shape)
    val reference = weights(cpu, shape)
    val raw = randomVector(17 * projected, 7, 0.6f)
    raw(projected - 2) = -1000f
    raw(projected - 1) = 1000f
    val projectedRows = card.alloc(raw.length)
    val expected = cpu.alloc(17 * inner)
    val actual = card.alloc(expected.length)
    def advance(runs: card.Continued*): Unit =
      card.write(projectedRows, raw, raw.length)
      card.write(actual, Array.fill(expected.length)(Float.NaN), expected.length)
      card.mamba(projectedRows, runs.toSeq, 1, w, shape, 1e-5f, actual)
    def serial(live: cpu.Memory, span: Span): Unit =
      cpu.mamba(raw, Seq(cpu.Continued(live, span)), 1, reference, shape, 1e-5f, expected)
    def output(first: Int, rows: Int): Unit =
      val got = new Array[Float](rows * inner)
      card.read(actual, first * inner, got)
      val error = relativeError(got, expected.slice(first * inner, (first + rows) * inner))
      assert(error < 5e-5, clues(shape, first, rows, error))
    def planes(live: card.Memory, want: cpu.Memory): Unit =
      val history = new Array[Float](memory.window)
      val matrix = new Array[Float](memory.matrices)
      for slot <- 0 to 1 do
        card.setup.driver.download(live.inputs + slot * live.inputBytes, history)
        card.setup.driver.download(live.maps + slot * live.mapBytes, matrix)
        assert(history.sameElements(want.inputs(slot)), clues(shape, slot))
        val error = relativeError(matrix, want.maps(slot))
        assert(error < 1e-5, clues(shape, slot, error))

    val left = card.memory(2, memory)
    val right = card.memory(2, memory)
    val one = cpu.memory(2, memory)
    val two = cpu.memory(2, memory)
    // Two independent sequences share one launch.
    val a = Span(0, 1, 0)
    val b = Span(1, 3, 0)
    advance(card.Continued(left, a), card.Continued(right, b))
    serial(one, a)
    serial(two, b)
    planes(left, one)
    planes(right, two)
    output(0, 4)

    // The stretches of the first sequence surround a check on the second.
    val before = Span(4, 2, 1)
    val check = Span(6, 8, 3)
    val after = Span(14, 3, 3)
    val marks = Vector(1, 5).map(n => KeptAfter(n, card.memory(2, memory)))
    advance(card.Continued(left, before), card.Continued(card.keepingAfter(right, marks), check), card.Continued(left, after))
    serial(one, before)
    serial(two, Span(6, 1, 3))
    planes(marks.head.state, two)
    serial(two, Span(7, 4, 4))
    planes(marks.last.state, two)
    serial(two, Span(11, 3, 8))
    planes(right, two)
    serial(one, after)
    planes(left, one)
    output(4, 13)

    // Rewind to the deepest surviving mark for every rejection position.
    // Replay accepted rows, then read one new row from the same projections.
    val replay = card.memory(2, memory)
    for accepted <- 1 to check.n do
      val saved = (marks :+ KeptAfter(check.n, right)).filter(_.rows <= accepted).last
      card.remember(saved.state, replay)
      val offset = check.row0 + saved.rows
      advance(card.Continued(replay, Span(offset, accepted + 1 - saved.rows, check.pos0 + saved.rows)))
      cpu.clear(two)
      serial(two, b)
      serial(two, check.copy(n = accepted + 1))
      planes(replay, two)
      output(check.row0 + accepted, 1)

  for exact <- Seq(true, false) do
    test(s"Mamba-2 on independent and repeated sequences, two checkpoints and every rejection, exact=$exact") {
      assume(hasCuda, "needs CUDA")
      Using.resources(CudaBackend(exact = exact), CpuBackend()) { (card, cpu) =>
        compare(card, cpu, MambaShape(32, 8, 8, 4, 4))
        compare(card, cpu, MambaShape(15, 3, 35, 3, 4))
        compare(card, cpu, MambaShape(4096, 64, 128, 8, 4))
      }
    }

  test("NVRTC builds the three Mamba kernels with the launch signatures on each supported target") {
    assume(!SoftCard.present, SoftCard.Reason)
    val available = scala.util.Try(Nvrtc.supportedArchs).toOption
    assume(available.isDefined, "requires NVRTC")
    val targets = available.get.getOrElse(Seq(52, 61, 75, 80))
    assert(targets.nonEmpty)
    println(s"Mamba NVRTC ${Nvrtc.version} targets ${targets.mkString(" ")}")
    val file = "mamba.cu"
    for arch <- targets do
      val target = CompileTarget(arch / 10, arch % 10)
      val ptx = Nvrtc.compile(Kernels.sourceOf(file), file, target, device = true).ptx
      val counts = KernelCode.parameters(ptx)
      for (name, count) <- Map("mamba_prepare" -> 9, "mamba_scan" -> 10, "mamba_norm" -> 5) do
        assertEquals(counts.get(name), Some(count), clues(target, name))
  }
