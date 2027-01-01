package scallama.model

import scala.concurrent.duration.*
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend, KvCacheType}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile

class LensCompareCudaSuite extends CardSuite:
  override val cardLimit = 5.minutes

  private val prompt = Input.tokens(Array(1, 3, 0))
  private val context = 16

  private def read(backend: Backend, file: GgufFile, plan: LensPlan): Unit =
    Using.resource(backend) { device =>
      val model = Transformer(device, file, maxBatch = prompt.length, positions = context)
      device.prefetch(0L)
      val reading = Using.resource(model.newSession(context))(session => Lens.read(model)(session, plan))
      assertEquals(reading.cells.map(c => LensTap(c.layer, c.position)), plan.taps)
      assertEquals(reading.cells.last.top, reading.output)
    }

  private enum Mode:
    case CPU, Default, Exact

  private def family(name: String)(fixture: (GgufFile => Unit) => Unit): Unit =
    for (source, reference) <- Seq(Mode.CPU -> Mode.Exact, Mode.Default -> Mode.Exact, Mode.Default -> Mode.CPU) do
      test(s"$name has no unusual residual jump between $source and $reference") {
        assume(Fixtures.hasCuda, "needs CUDA")
        fixture { file =>
          val config = ModelConfig.fromGguf(file)
          val dense = Option.when(config.experts.nonEmpty)(DenseRequest(file, config, prompt.length, context, slots = 1))
          val ask = LensAsk(positions = LensPositions.All, top = 10.min(config.vocabSize))
          val taps = Lens.taps(config, ask, prompt.length).fold(fail(_), identity)
          val plan = LensPlan(prompt, taps, ask.top)
          def backend(mode: Mode): Backend = mode match
            case Mode.CPU     => CpuBackend()
            case Mode.Default => CudaBackend(dense = dense)
            case Mode.Exact   => CudaBackend(exact = true, kvCacheType = KvCacheType.Native, dense = dense)
          LensResiduals.comparing(config, taps) { store =>
            read(backend(source), file, plan.copy(residuals = Some(store.save)))
            read(backend(reference), file, plan.copy(residuals = Some(store.compare)))
            val result = store.result
            assertEquals(result.cells.keySet, taps.toSet)
            for change <- result.cells.values do
              assert(change.relative.isFinite, clues(change))
              assert((0 until config.streams.fold(1)(_.count)).contains(change.stream), clues(change))
            assertEquals(result.first, None)
          }
        }
      }

  family("Mistral 3")(run => Mistral3Fixture.withModel(run))
  family("Qwen3 with experts")(LensMixtures.qwen3)
  family("Qwen3.5 with recurrent layers")(run => RecurrentModelFile.file(delta = true)(run))
  family("Qwen4")(Qwen4File(_))
