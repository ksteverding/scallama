package scallama.model

import java.lang.foreign.ValueLayout
import java.nio.{ByteBuffer, ByteOrder}
import java.util.concurrent.atomic.AtomicInteger
import scala.util.Using
import scallama.{CardSuite, MadeUpGguf}
import scallama.backend.{Backend, CpuBackend, KvCacheType, StablePass}
import scallama.cuda.CudaBackend
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}

object MarkedPassSuite:
  /** The same model with the matrices it multiplies in 8 bits, as decision models have them. */
  private[scallama] def packed(file: GgufFile)(run: GgufFile => Unit): Unit =
    def eights(t: TensorInfo): Seq[Byte] =
      val out = ByteBuffer.allocate(GgmlType.Q8_0.byteSize(t.elems).toInt).order(ByteOrder.LITTLE_ENDIAN)
      for block <- t.data.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED).grouped(32) do
        val scale = block.map(_.abs).max / 127
        out.putShort(java.lang.Float.floatToFloat16(scale))
        block.foreach(v => out.put(Math.round(v / scale).toByte))
      out.array.toIndexedSeq
    val tensors = file.tensors.values.map { t =>
      if t.shape.length == 2 && t.shape(1) % 32 == 0 && !t.name.matches(".*conv(1d)?.weight") then MadeUpGguf.Tensor(t.name, t.shape, GgmlType.Q8_0, raw = eights(t))
      else MadeUpGguf.Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)
    }
    MadeUpGguf.withFile(file.metadata.toSeq.map((key, value) => key -> MadeUpGguf.meta(value)), tensors.toSeq)(run)

/** A question and the text before it, read in one pass that marks the place between them (`MarkedPrompt`). */
class MarkedPassSuite extends CardSuite with TinyRecurrentFiles:
  import MarkedPassSuite.packed
  // The first test on a card may have to compile the kernels.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")
  private val backends = Seq[(String, Boolean, () => Backend)](
    ("the processor", false, () => CpuBackend()),
    ("a card in 16 bits", true, () => CudaBackend()),
    ("a card in 8 bits", true, () => CudaBackend(kvCacheType = KvCacheType.Q8)),
  )

  private def sessionOf(model: Transformer) = model.newSession(512, paged = false, first = 16, cuts = false, pages = false)

  for (kind, file) <- files; (device, card, backendOf) <- backends do
    test(s"a question of $kind has the same numbers read with the text before it and alone behind it, on $device") {
      assume(!card || scallama.Fixtures.hasCuda, "no CUDA device")
      file(whole => packed(whole) { gguf =>
        Using.resource(backendOf()) { backend =>
          val model = Transformer(backend, gguf, maxBatch = 256)
          for (length, asked) <- Seq((103, 57), (20, 64), (7, 150)) do
            val (text, one, two) = (said(1, length), said(2, asked), said(3, 30))
            val (first, again) = (sessionOf(model), sessionOf(model))
            val together = first.evalMarking(text, one).toList
            assertEquals(first.position, length + asked)
            again.evalMarking(text, two): Unit
            assertEquals(again.truncate(length), length)
            assertEquals(again.evalMarking(Array.empty, one).toList, together, clues(length, asked))
            // Both go on from behind the question alike, and from the mark, which no pass has written since.
            assertEquals(first.eval(said(4, 9)).toList, again.eval(said(4, 9)).toList)
            assertEquals(Seq(first, again).map(_.truncate(length)), Seq(length, length))
            assertEquals(first.evalMarking(Array.empty, two).toList, again.evalMarking(Array.empty, two).toList)
            // The states of the question's rows, which other decisions are made from.
            assertEquals(Seq(first, again).map(_.truncate(0)), Seq(0, 0))
            val states = first.statesMarking(text, one).toList
            assertEquals(states.length % asked, 0)
            again.evalMarking(text, two): Unit
            assertEquals(again.truncate(length), length)
            assertEquals(again.statesMarking(Array.empty, one).toList, states, clues(length, asked))
            Seq(first, again).foreach(_.close())
        }
      })
    }

  /** How many passes multiply alike: for a text and a question, and for the next question about the text. */
  private def alikePasses(gguf: GgufFile): (Seq[Int], Seq[Int]) =
    Using.resource(CudaBackend()) { cuda =>
      val passes  = AtomicInteger()
      val backend = RecordingBackend(cuda) { (name, args, run) =>
        if name == "stablePass" && args.headOption.contains(StablePass.Alike) then passes.incrementAndGet(): Unit
        run()
      }
      val session = sessionOf(Transformer(backend, gguf, maxBatch = 256))
      def asked(first: Array[Input], rest: Array[Input]) =
        session.evalMarking(first, rest): Unit
        passes.getAndSet(0)
      val seen = Seq(asked(said(1, 40), said(2, 30)), { session.truncate(40): Unit; asked(Array.empty, said(3, 20)) })
      (seen, session.recurrentState.places.toSeq)
    }

  test("the text and the first question are one pass, and every later question is one") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    for (kind, file) <- files if kind != "Qwen4" do file(packed(_)(gguf => assertEquals(alikePasses(gguf), (Seq(1, 1), Seq(40)), kind)))
  }

  test("a model with matrices that have no integer tiles reads a question apart from its text") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    for (kind, file) <- files if kind != "Qwen4" do file(gguf => assertEquals(alikePasses(gguf), (Seq(0, 0), Seq(40)), kind))
  }

  test("a text too long for one pass with its question, and a question too long, are read all the same") {
    RecurrentModelFile.file(delta = false, context = 1024) { gguf =>
      Using.resource(CpuBackend()) { backend =>
        val model = Transformer(backend, gguf, maxBatch = 64)
        for (length, asked) <- Seq((60, 20), (200, 30), (30, 100)) do
          val (text, one) = (said(1, length), said(2, asked))
          val (marked, plain) = (model.newSession(1024), model.newSession(1024))
          val numbers = marked.evalMarking(text, one).toList
          plain.eval(text): Unit
          plain.mark()
          assertEquals(numbers, plain.eval(one).toList, clues(length, asked))
          assertEquals(marked.truncate(length), length)
          Seq(marked, plain).foreach(_.close())
      }
    }
  }
