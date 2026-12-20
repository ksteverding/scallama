package scallama.properties

import java.lang.reflect.{InvocationTargetException, Proxy}
import java.util.concurrent.{LinkedBlockingQueue, TimeUnit}
import java.util.concurrent.atomic.AtomicInteger
import scallama.*
import scallama.backend.{Backend, CpuBackend, KvPages}
import scallama.cuda.CudaError
import scallama.gguf.GgufFile
import scallama.model.{Input, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer

/** The scheduler with prompt lookup on the CPU backend against the same scheduler without it, request
  * after request on one persistent engine. A command submits one to four requests together; in
  * the faulty variant the n-th widened scoring pass of that command fails for lack of memory,
  * as a verification does on a card, and the engine has to retry it plain.
  */
final class VerificationTarget(file: GgufFile, paged: Boolean, faulty: Boolean) extends Target:
  type Setup = Unit
  final case class Request(length: Int, period: Int, offset: Int, maxTokens: Int)
  final case class Cmd(requests: Vector[Request], fault: Option[Int])
  type Ref = Int

  /** One scheduler on its own thread, with a backend that fails a widened pass on demand. */
  final class Server(lookup: Boolean):
    val lanes = AtomicInteger(1)
    val armed = AtomicInteger(-1)
    val wide  = AtomicInteger(0)
    val fired = AtomicInteger(0)
    private val inbox   = new LinkedBlockingQueue[Command]
    private val metrics = Metrics()
    private val tokenizer = Tokenizer.fromGguf(file)
    private val backend: Backend =
      val cpu = CpuBackend()
      Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
        val passed = Option(args).toList.flatten
        passed match
          case _ :: (rows: Integer) :: _ if method.getName == "top" && rows.intValue > lanes.get && armed.get >= 0 =>
            if wide.getAndIncrement == armed.get then
              fired.incrementAndGet()
              Injected.count.incrementAndGet()
              throw CudaError("no scratch for extra output rows", outOfMemory = true)
          case _ => ()
        try method.invoke(cpu, Option(args).getOrElse(Array.empty[AnyRef])*)
        catch case error: InvocationTargetException => throw error.getCause
      ) match
        case b: Backend => b
        case _          => throw IllegalStateException("no backend")
    private val model = Transformer(backend, file, maxBatch = if paged then 2 * KvPages.BlockSize else 8)
    private val scheduler =
      val options = EngineOptions(device = Device.Cpu, parallel = 4, contextSize = model.config.trainedContext)
      Scheduler(model, None, None, None, None, options, paged, metrics, Set.empty, inbox, lookup = lookup)
    private val thread = Thread(() => scheduler.run())
    thread.start()

    def submit(requests: Vector[Request], fault: Option[Int]): Vector[String] =
      lanes.set(requests.length)
      wide.set(0)
      armed.set(fault.getOrElse(-1))
      val jobs = requests.map { r =>
        val tokens = Array.tabulate(r.length)(i => (r.offset + i % r.period) % 16 + 1)
        val request = CompletionRequest(Prompt.Raw("x" * r.length), SamplingParams.Greedy, r.maxTokens, pastEnd = true)
        Job(request, Encoded(Input.tokens(tokens), Nil), _ => (), metrics, tokenizer)
      }
      jobs.foreach(job => inbox.put(Command.Generate(job)))
      jobs.map { job =>
        try job.result.get(60, TimeUnit.SECONDS).fold(e => s"refused: $e", r => s"'${r.text}' ${r.completionTokens} tokens, ${r.finish}")
        catch case e: java.util.concurrent.TimeoutException => s"no answer in 60 s"
      }

    def stop(): Unit =
      inbox.put(Command.Shutdown)
      thread.join(30000)

  final class Pair(val live: Server, val twin: Server, var last: Option[(Vector[String], Vector[String])])
  type Real = Pair

  val properties = Seq(if faulty then VerificationTarget.Retry else VerificationTarget.Verified)

  def setup(draw: Draw): Unit = ()
  def fresh(s: Unit): (Pair, Int) = (Pair(Server(lookup = true), Server(lookup = false), None), 0)

  override def finish(pair: Pair): Unit =
    pair.live.stop()
    pair.twin.stop()

  def draw(s: Unit, ref: Int, rnd: Draw): Option[Cmd] =
    val count = rnd.between(1, 4)
    val requests = Vector.fill(count) {
      if paged then Request(rnd.pick(Seq(61, 62, 63, 64, 65)), rnd.between(1, 3), rnd.below(16), rnd.between(1, 4))
      else Request(rnd.between(2, 24), rnd.between(1, 6), rnd.below(16), rnd.between(1, 6))
    }
    Some(Cmd(requests, Option.when(faulty)(rnd.between(0, 3))))

  def legal(s: Unit, ref: Int, cmd: Cmd): Boolean =
    cmd.requests.nonEmpty && cmd.requests.length <= 4 && cmd.requests.forall(r => r.length >= 1 && r.period >= 1 && r.maxTokens >= 1) && cmd.fault.isEmpty != faulty

  def run(s: Unit, pair: Pair, ref: Int, cmd: Cmd): Int =
    val live = pair.live.submit(cmd.requests, cmd.fault)
    val twin = pair.twin.submit(cmd.requests, None)
    pair.last = Some((live, twin))
    ref + 1

  def verify(property: String, s: Unit, pair: Pair, before: Int, cmd: Cmd, after: Int): Option[Failure] =
    pair.last.collect { case (live, twin) if live != twin =>
      Failure(property, s"plain twin answered ${twin.mkString(" | ")}", s"with lookup${cmd.fault.fold("")(n => s" and the failure of wide pass $n")}: ${live.mkString(" | ")} (failures injected so far: ${pair.live.fired.get})")
    }

  def smaller(s: Unit, cmd: Cmd): Seq[Cmd] =
    val fewer = if cmd.requests.length > 1 then cmd.requests.indices.map(i => cmd.copy(requests = cmd.requests.patch(i, Nil, 1))) else Nil
    val shorter = cmd.requests.indices.flatMap { i =>
      val r = cmd.requests(i)
      Seq(r.copy(length = r.length - 1), r.copy(maxTokens = r.maxTokens - 1), r.copy(period = r.period - 1))
        .filter(n => n.length >= 1 && n.maxTokens >= 1 && n.period >= 1).map(n => cmd.copy(requests = cmd.requests.updated(i, n)))
    }
    fewer ++ cmd.fault.filter(_ > 0).map(n => cmd.copy(fault = Some(n - 1))) ++ shorter

  def show(cmd: Cmd): String =
    s"submit ${cmd.requests.map(r => s"[prompt ${r.length} of period ${r.period} from ${r.offset}, ${r.maxTokens} tokens]").mkString(" + ")}" +
      cmd.fault.fold("")(n => s", fail widened pass $n")
  def showSetup(s: Unit): String = s"paged $paged, faults ${if faulty then "injected" else "none"}"

object VerificationTarget:
  val Retry    = "a recoverable failure of a widened pass followed by a plain retry answers as the plain twin does"
  val Verified = "verified drafts commit what scalar decoding would, with the same finish"

/** How many failures the generators injected, so that a suite can say it did not pass by never failing anything. */
object Injected:
  val count = AtomicInteger(0)
