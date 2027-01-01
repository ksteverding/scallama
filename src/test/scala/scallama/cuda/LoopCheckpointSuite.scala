package scallama.cuda

import scallama.{CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend, KeptAfter, MemorySize, Span}
import scala.concurrent.duration.*
import scala.util.Using

class LoopCheckpointSuite extends CardSuite:
  override val cardLimit = 4.minutes

  test("a verification saves both convolution checkpoints and the live state in one launch") {
    CountDriver.withDriver("loop-checkpoints") { root =>
      val trace = CountDriver.walk(root, "scallama.cuda.LoopCheckpointProbe", List("checking"))
      val saves = CountDriver.calls(trace, "checking").filter(_.startsWith("launch loop_conv_keep "))
      assertEquals(saves.length, 1, saves)
    }
  }

  test("resuming a convolution after one, three and five rows agrees with the processor") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resources(CpuBackend(), CudaBackend(exact = true)) { (cpu, gpu) =>
      val expected = LoopCheckpointProbe.resume(cpu)
      val actual = LoopCheckpointProbe.resume(gpu)
      assertEquals(actual.length, expected.length)
      for (got, want) <- actual.zip(expected) do assert(Fixtures.relativeError(got, want) < 1e-5)
    }
  }

object LoopCheckpointProbe:
  def resume(b: Backend, recording: Boolean = false): Seq[Array[Float]] =
    val channels = 259
    val offset = 3
    val kernel = 5
    def state() =
      val memory = b.memory(2, MemorySize(0, (channels + offset) * (kernel - 1)))
      b.clear(memory)
      memory
    val ops = b.loopOps.get
    val live = state()
    val marks = Vector(1, 3).map(n => KeptAfter(n, state()))
    val taps = b.weight(Fixtures.f32Tensor("taps", channels, kernel, Fixtures.randomVector(channels * kernel, 11)))
    val input = Fixtures.upload(b, Fixtures.randomVector(10 * channels, 31))
    val out = b.alloc(10 * channels)
    def pass(memory: b.Memory, start: Int, rows: Int): Unit =
      ops.convolve(input, Seq(memory -> Span(start, rows, start)), 1, offset, channels, taps, kernel, None, out)
    pass(live, 0, 4)
    println("checking")
    pass(b.keepingAfter(live, marks), 4, 5)
    println("end")
    if recording then Nil
    else (marks.map(_.state) :+ live).map { memory =>
      pass(memory, 9, 1)
      b.readArray(out, 9 * channels, channels)
    }

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    Using.resource(CudaBackend(exact = true))(gpu => resume(gpu, recording = true): Unit)
    println("finished")
