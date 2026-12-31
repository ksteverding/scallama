package scallama

import scallama.backend.{ExpertLoad, KvCacheType, MemoryFault}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile
import scallama.model.{CheckStates, ContextOverflow, DFlashReplay, DenseRequest, DeviceNeeds, ModelConfig, ModelStore, Transformer}
import scallama.tokenizer.Tokenizer
import scala.annotation.tailrec
import scala.collection.mutable
import scala.util.Using

/** The test JVM runs one model at a time. The Python driver records each completed
  * step before reading the next one, and charges the stated time per draft batch.
  */
object DFlashTrial:
  private val prompts = Vector(
    "Write a Python function to merge two sorted lists.\n\ndef merge(left, right):",
    "Why does ice float on water? Explain the reason to a child.\n",
    "Here is a recipe for a loaf of rye bread.\nIngredients\n",
    "A train travels 90 km in 45 minutes. At this speed, how far will it go in three hours?\n"
  )
  private val batch = 64

  private final case class Step(requests: Int, kind: String, proposals: Int, mean: Double):
    require(Set(1, 2, 4)(requests))

  private def parse(tag: String): Step = tag.split(":") match
    case Array(width, kind, n, mean) => Step(width.toInt, kind, n.toInt, mean.toDouble)
    case _ => throw IllegalArgumentException(tag)

  private[scallama] def mismatch(expected: Vector[Vector[Int]], actual: Vector[Vector[Int]]): Option[String] =
    require(expected.map(_.size) == actual.map(_.size))
    expected.indices.find(i => expected(i) != actual(i)).map { i =>
      val at = expected(i).indices.find(j => expected(i)(j) != actual(i)(j)).get
      s"request ${i + 1} token ${at + 1} expected ${expected(i)(at)} got ${actual(i)(at)}"
    }

  /** Hold the real head resident for all arms. A resumed run needs the same
    * placement even if the only steps left are synthetic.
    */
  private[scallama] def measure(model: Transformer, inputs: Vector[Array[Int]], tokens: Int, tags: Seq[String])(
      write: (String, String) => Unit): Unit =
    val context = inputs.map(_.length).max + tokens
    val trial = DFlashReplay(model)
    Using.resource(trial.Prediction(context)) { prediction =>
      val card = model.backend
      val state = card.recurrentBytes(model.config.statePlanes(context), inputs.size)
      card.reserve(model.cacheBytes(context) * inputs.size + state)
      if model.config.memory.isDefined && !CheckStates.ready(model, context) then throw Shortage("no room for verification states")
      if !card.holdsExperts(0L) then throw Shortage("the experts do not all fit alongside the caches")
      model.calibrate(if model.config.memory.isDefined then CheckStates.Rows else Transformer.MaxLogitRows, context)
      card.prefetchAtLoad(0L).foreach {
        case ExpertLoad.Fill(_) => ()
        case other => throw Shortage(other.line(context))
      }
      card.servingReady()

      val references = mutable.Map.empty[Int, Vector[Vector[Int]]]
      val warmed = mutable.Set.empty[Step]
      val settled = mutable.Map.empty[Step, Vector[Vector[Int]]]
      def time(step: Step): String =
        val prompts = inputs.take(step.requests)
        def plain = DFlashReplay.plain(model, prompts, tokens)
        val reference = references.getOrElseUpdate(step.requests, plain.answer)
        // A pass of another shape rounds differently and can turn a near tie. The draft then
        // follows the answer of its own passes, and the lead at the first difference is printed.
        @tailrec def settle(answer: Vector[Vector[Int]], left: Int): Vector[Vector[Int]] =
          val got = DFlashReplay.synthetic(model, prompts, answer, step.proposals, step.mean).answer
          if got == answer || left == 0 then answer
          else
            for i <- got.indices if got(i) != answer(i) do
              val at = got(i).indices.find(j => got(i)(j) != answer(i)(j)).get
              val lead = trial.lead(prompts(i), answer(i).take(at))
              println(s"TIE ${step.requests}:${step.proposals}:${step.mean} request ${i + 1} token ${at + 1} lead $lead")
            settle(got, left - 1)
        val expected =
          if step.kind == "synthetic" then settled.getOrElseUpdate(step, settle(reference, 6)) else reference
        def run() = step.kind match
          case "plain" => plain
          case "prediction" =>
            require(step.requests == 1)
            prediction(prompts.head, tokens)
          case "synthetic" => DFlashReplay.synthetic(model, prompts, expected, step.proposals, step.mean)
          case _ => throw IllegalArgumentException(step.kind)
        def check(result: DFlashReplay.Result) = mismatch(expected, result.answer)
        val warmup = if warmed.add(step) && step.kind != "plain" then check(run()) else None
        warmup.map(reason => s"fail\twarmup $reason").getOrElse {
          val result = run()
          check(result).map(reason => s"fail\t$reason").getOrElse {
            val total = step.requests * (tokens - 1)
            Seq(total, result.nanos, result.rounds, result.accepted, result.drafts, result.drafted, result.passes).mkString("\t")
          }
        }

      for tag <- tags do
        val step = parse(tag)
        val fields =
          if step.kind == "prediction" && !prediction.available then "skip\tno prediction block"
          else time(step)
        write(tag, fields)
    }

  private final class Shortage(message: String) extends RuntimeException(message)

  private def onCard(file: GgufFile, tokens: Int, tags: Seq[String], write: (String, String) => Unit): Unit =
    val config = ModelConfig.fromGguf(file)
    val tokenizer = Tokenizer.fromGguf(file)
    val inputs = prompts.map(text => tokenizer.bos.toArray ++ tokenizer.encode(text))
    val context = inputs.map(_.length).max + tokens
    require(context <= config.trainedContext && inputs.forall(_.length <= batch))
    val needs = DeviceNeeds(file, None, config, batch, context, _ * 2L)
    val request = DenseRequest(file, config, batch, context, inputs.size,
      overrides = DenseRequest.Overrides(forced = Some(0)), predictionMode = DenseRequest.Prediction.Layer)
    Using.resource(CudaBackend(kvCacheType = KvCacheType.Native, scoreCap = config.attentionSoftCap, adapting = false,
      model = Some(file.tensors.values.mkString("\n")), footprint = Some(needs), expertFiles = Seq(file),
      dense = Some(request), situ = config.looping.map(_.activation))) { card =>
      val model = Transformer(card, file, batch, positions = context)
      measure(model, inputs, tokens, tags)(write)
    }

  def main(args: Array[String]): Unit =
    val tags = args.drop(2).toVector
    val tokens = args(1).toInt
    require(tags.nonEmpty && tokens >= 16 && tokens <= 1024)
    val remaining = mutable.Queue.from(tags)
    def write(tag: String, result: String): Unit =
      require(remaining.dequeue() == tag)
      println(s"DFLASH\t$tag\t$result")
      System.out.flush()
    def skip(reason: String): Unit =
      val line = reason.replaceAll("\\s+", " ")
      remaining.toVector.foreach(tag => write(tag, s"skip\t$line"))
    ModelStore.resolve(args.head) match
      case Left(reason) => skip(reason)
      case Right(path) =>
        try Using.resource(GgufFile.open(path))(onCard(_, tokens, tags, write))
        catch
          case e: Shortage => skip(e.getMessage)
          case _: ContextOverflow => skip("insufficient space for the requested context")
          case e if EngineLoader.refusedByCard(e) || MemoryFault.shortage(e).isDefined =>
            skip(s"insufficient card memory. ${Messages.text(e)}")
