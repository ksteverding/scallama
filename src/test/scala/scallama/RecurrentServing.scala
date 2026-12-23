package scallama

import scallama.Fixtures.ok
import scallama.backend.CpuBackend
import scallama.model.{Input, RecurrentFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import scala.collection.mutable
import scala.util.Using

/** Conversations with a small model with recurrent state on the processor, through a scheduler: prompts of many agents behind one system message. */
trait RecurrentServing:
  protected val End = 31
  protected def said(seed: Int, n: Int): Array[Int] = Array.tabulate(n)(i => 1 + (seed * 7 + i * (3 + seed % 5) + i / 11) % 29)
  protected def turn(seed: Int, n: Int): Array[Int] = said(seed, n - 1) :+ End
  protected val opening = said(5, 4)

  protected final case class Asked(prompt: Array[Int], salt: String = "", tokens: Int = 3)

  /** Answers the requests of each group together, a group when the one before it is answered. `givenUp` of the first ones are
    * given up before they are answered, by whoever got the first of them (`started`). What the engine says of itself at the end goes to `ended`.
    */
  protected def serve(groups: Seq[Seq[Asked]], parallel: Int, backend: CpuBackend = CpuBackend(), options: EngineOptions = EngineOptions(device = Device.Cpu, contextSize = 4096),
      batch: Int = 256, started: Job => Unit = _ => (), givenUp: Int = 0, ended: Occupancy => Unit = _ => ()): Seq[CompletionResult] =
    RecurrentFixture.modelFile(4096) { file =>
      Using.resource(backend) { cpu =>
        val metrics = Metrics()
        val inbox   = LinkedBlockingQueue[Command]()
        val jobs = groups.map(_.map { asked =>
          val inputs = Input.tokens(asked.prompt)
          val request = CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = asked.tokens, pastEnd = true, cacheSalt = asked.salt)
          Job(request, Encoded(inputs, Nil), _ => (), metrics, Tokenizer.fromGguf(file), Job.resting(inputs, Set(End)))
        })
        started(jobs.head.head)
        def send(group: Seq[Job]): Unit = group.foreach(job => inbox.add(Command.Generate(job)))
        for (group, i) <- jobs.zipWithIndex do
          CompletableFuture.allOf(group.map(_.result)*).whenComplete((_, _) => jobs.lift(i + 1).fold(inbox.add(Command.Shutdown): Unit)(send)): Unit
        send(jobs.head)
        Scheduler(Transformer(cpu, file, maxBatch = batch), None, None, None, None, options.copy(parallel = parallel), false, metrics, Set.empty, inbox).run()
        ended(metrics.occupancy)
        jobs.flatten.drop(givenUp).map(_.result.join().ok)
      }
    }

  protected val system = turn(1, 300) ++ turn(2, 400)
  /** What agent `who` asks in turn `turns` of its conversation. */
  protected def agent(who: Int, turns: Int = 1): Asked =
    val talk = (1 to turns).map(i => turn(who * 10 + i, 40) ++ turn(who * 10 + i + 5, 30))
    Asked(system ++ talk.init.flatten ++ talk.last.take(40) ++ opening)
  /** The answers of slots that nobody shares: each request is the only one of its server. */
  protected lazy val alone: Asked => String =
    val known = mutable.Map.empty[(Seq[Int], Int), String]
    asked => known.getOrElseUpdate(asked.prompt.toSeq -> asked.tokens, serve(Seq(Seq(asked)), parallel = 1).head.text)

  /** The next turn of the conversation `asked`, which goes on behind its answer. */
  protected def goesOn(asked: Asked, seed: Int): Asked =
    val answer = "t(\\d+)".r.findAllMatchIn(alone(asked)).map(_.group(1).toInt).toArray
    asked.copy(prompt = asked.prompt ++ answer ++ turn(seed, 30) ++ opening)
