package scallama

import scallama.sampling.SamplingParams
import scallama.tokenizer.{Message, Role}
import scala.concurrent.duration.Duration

/** One GPU engine of `qwen3:0.6b` for the suites that share it. Skipped without the model or a CUDA device. */
trait GpuEngineFixture extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  protected val Model  = "qwen3:0.6b"
  protected val prompt = Prompt.Chat(Seq(Message(Role.User, "What is the capital of France? Answer in one sentence.")))
  protected val greedy = SamplingParams.Greedy

  protected def ready(): Unit =
    assume(Fixtures.quantized.isDefined, s"model $Model is not available locally")
    assume(Fixtures.hasCuda, "no CUDA device")

  protected val gpu = new Fixture[Engine]("gpu engine"):
    private var engine = Option.empty[Engine]
    def apply(): Engine =
      ready()
      engine.getOrElse {
        val loaded = Engine.load(Model)
        engine = Some(loaded)
        loaded
      }
    override def afterAll(): Unit =
      engine.foreach(_.close())
      engine = None

  override def munitFixtures = List(gpu)
