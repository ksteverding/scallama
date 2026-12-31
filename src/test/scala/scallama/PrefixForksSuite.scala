package scallama

import scallama.backend.{CpuBackend, KvLayout}
import scallama.cuda.CudaError
import scallama.model.{Input, LensPlan, LensReading, LensTap, Pooling, RecurrentFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.Tokenizer
import java.util.concurrent.{CompletableFuture, LinkedBlockingQueue}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.collection.mutable
import scala.util.Using

/** Many agents on one prompt, of a model with recurrent state: what they have in common is read once, and each goes on in a slot of its own. */
class PrefixForksSuite extends munit.FunSuite with RecurrentServing:
  /** Answers, and how many sequences and rows each pass had. */
  private final case class Served(answers: Seq[CompletionResult], passes: Seq[(Int, Int)]):
    /** Rows of prompts that were read, beside the one row for each further token of an answer. */
    def read: Int = passes.map(_(1)).sum - answers.map(_.completionTokens - 1).sum
    def cached: Seq[Int] = answers.map(_.cachedTokens)

  /** Counts the rows of passes, and calls `after` with how many there have been. */
  private class Counting(after: Int => Unit = _ => ()) extends CpuBackend():
    val passes = mutable.ArrayBuffer.empty[(Int, Int)]
    override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
      passes += sequences -> rows
      after(passes.length)

  /** Answers the requests of each group together, a group when the one before it is answered. A request may be
    * given up, by `cancels`, after so many passes.
    */
  private def served(groups: Seq[Seq[Asked]], parallel: Int, cancels: Option[Int] = None): Served =
    val first   = java.util.concurrent.atomic.AtomicReference(Option.empty[Job])
    val backend = Counting(passes => if cancels.contains(passes) then first.get.foreach(_.result.cancel(false)))
    val answers = serve(groups, parallel, backend, batch = 64, started = job => first.compareAndSet(None, Some(job)): Unit, givenUp = cancels.size)
    Served(answers, backend.passes.toSeq)

  test("a second agent begins behind the system message in a slot of its own, and the first goes on where it was") {
    // The third agent's question begins as the second one's. It takes the slot that was idle longest all the same, the first one's.
    val third = Asked(system ++ turn(21, 40).take(20) ++ turn(31, 20) ++ opening)
    val asked = Seq(agent(1), agent(2), agent(1, turns = 2), agent(2, turns = 2), third, agent(2, turns = 3))
    val answers = serve(asked.map(Seq(_)), parallel = 2)
    assertEquals(answers.map(_.cachedTokens), Vector(0, 700, 740, 740, 700, 810))
    assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("what an agent read goes to no other salt, and to no other slot where sharing is off") {
    val salted = Seq(agent(1).copy(salt = "a"), agent(2).copy(salt = "b"), agent(3).copy(salt = "a"))
    assertEquals(serve(salted.map(Seq(_)), parallel = 3).map(_.cachedTokens), Vector(0, 0, 700))
    val off = EngineOptions(device = Device.Cpu, contextSize = 4096, prefixSharing = Some(false))
    // The second agent takes the first one's slot, which has to read its own question again.
    assertEquals(serve(Seq(agent(1), agent(2), agent(1, turns = 2)).map(Seq(_)), parallel = 2, options = off).map(_.cachedTokens), Vector(0, 700, 700))
  }

  test("a shortage while a slot is copied takes no memory of the slot that gives, and a copy without memory costs time only") {
    for refused <- Seq(false, true) do
      val reclaimed = mutable.ArrayBuffer.empty[Boolean]
      val backend = new CpuBackend():
        private val lenders = mutable.ArrayBuffer.empty[() => Boolean]
        override def onKvShortage(reclaim: () => Boolean, last: Boolean): Unit = lenders += reclaim: Unit
        override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit =
          reclaimed += lenders.exists(_())
          if refused then throw CudaError("the copy", outOfMemory = true)
          super.copyKv(from, to, rows)
      val asked   = Seq(agent(1), agent(2), agent(1, turns = 2))
      val answers = serve(asked.map(Seq(_)), parallel = 2, backend)
      assertEquals(reclaimed.toSeq, Seq(false))
      assertEquals(answers.map(_.cachedTokens), Vector(0, if refused then 0 else 700, 740))
      assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("of six agents that come at once one reads the system message and the others wait for it") {
    val asked = (1 to 6).map(agent(_))
    val seen  = served(Seq(asked), parallel = 6)
    assertEquals(seen.cached, Vector(0, 700, 700, 700, 700, 700))
    assertEquals(seen.read, system.length + asked.map(_.prompt.length - system.length).sum)
    assertEquals(seen.answers.map(_.text), asked.map(alone))
  }

  test("agents of two system messages have a reader each, and none waits for another salt's") {
    val other = turn(3, 600)
    val asked = Seq(agent(1), Asked(other ++ turn(41, 40) ++ opening), agent(2), Asked(other ++ turn(42, 40) ++ opening), agent(3).copy(salt = "b"))
    val seen  = served(Seq(asked), parallel = 5)
    assertEquals(seen.cached, Vector(0, 0, 700, 600, 0))
    assertEquals(seen.passes.head(0), 3)
    assertEquals(seen.answers.map(_.text), asked.map(alone))
  }

  /** A system message of which only the first 500 inputs are the same for all agents. */
  private def part(who: Int): Asked = Asked(said(9, 500) ++ turn(who, 300) ++ turn(who + 1, 40) ++ opening)

  test("where prompts part inside a turn the reader leaves a mark for those that wait, and the second prompt for the third") {
    val together = served(Seq((1 to 3).map(part)), parallel = 3)
    assertEquals(together.cached, Vector(0, 500, 500))
    assertEquals(together.read, 3 * 844 - 1000)
    val inTurn = served((1 to 4).map(who => Seq(part(who))), parallel = 4)
    assertEquals(inTurn.cached, Vector(0, 0, 500, 500))
    for seen <- Seq(together, inTurn) do assertEquals(seen.answers.map(_.text), (1 to seen.answers.length).map(who => alone(part(who))))
  }

  test("what a reader has read when it is given up is not read again") {
    val asked = (1 to 3).map(agent(_))
    // Passes of 256 rows at most, the first two up to the end of the first turn: 556 are read after the third.
    val seen = served(Seq(asked), parallel = 3, cancels = Some(3))
    assertEquals(seen.passes.take(3), Seq(1 -> 256, 1 -> 44, 1 -> 256))
    // The rest of the system message is too short for one of the two to wait for the other.
    assertEquals(seen.cached, Vector(556, 556))
    assertEquals(seen.read, 556 + asked.tail.map(_.prompt.length - 556).sum)
    assertEquals(seen.answers.map(_.text), asked.tail.map(alone))
  }

  test("a prompt that ends with a turn gets all of it but its last input from one that goes on behind that turn") {
    // The mark behind the turn, one input further, is of no use to it: it waits for one where it can begin.
    val asked = Seq(Asked(turn(1, 600) ++ turn(2, 400) ++ opening), Asked(turn(1, 600)))
    val answers = serve(Seq(asked), parallel = 2)
    assertEquals(answers.map(_.cachedTokens), Vector(0, 599))
    assertEquals(answers.map(_.text), asked.map(alone))
  }

  test("an embedding command takes no fork into its slot") {
    RecurrentFixture.modelFile(4096) { file =>
      val inbox = new LinkedBlockingQueue[Command]()
      val reply = new CompletableFuture[Either[Rejection, Embedding]]()
      val prompt = turn(1, 64) ++ said(2, 100)
      val embedTokens = prompt.take(64) ++ said(3, 10)
      val metrics = Metrics()
      val source = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 20, pastEnd = true),
        Encoded(Input.tokens(prompt), Nil), _ => (), metrics, Tokenizer.fromGguf(file), rests = Seq(64))
      val copies = new AtomicInteger()
      val once = new AtomicBoolean()
      val backend = new CpuBackend:
        private var read = 0
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          read += rows
          if read >= 64 && once.compareAndSet(false, true) then inbox.add(Command.Embed(Input.tokens(embedTokens), Pooling.Mean, reply)): Unit
        override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit =
          copies.incrementAndGet()
          super.copyKv(from, to, rows)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 64)
        inbox.add(Command.Generate(source))
        CompletableFuture.allOf(source.result, reply).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 4096, parallel = 2),
          false, metrics, Set.empty, inbox).run()
        assert(source.result.join().isRight)
        assert(reply.join().isRight)
        assertEquals(copies.get(), 0)
      }
    }
  }

  test("a lens command takes no fork into its slot") {
    RecurrentFixture.modelFile(4096) { file =>
      val inbox = new LinkedBlockingQueue[Command]()
      val reply = new CompletableFuture[Either[Rejection, LensReading]]()
      val prompt = turn(1, 64) ++ said(2, 100)
      val lensTokens = prompt.take(64) ++ said(3, 10)
      val metrics = Metrics()
      val source = Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 20, pastEnd = true),
        Encoded(Input.tokens(prompt), Nil), _ => (), metrics, Tokenizer.fromGguf(file), rests = Seq(64))
      val copies = new AtomicInteger()
      val once = new AtomicBoolean()
      val backend = new CpuBackend:
        private var read = 0
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          read += rows
          if read >= 64 && once.compareAndSet(false, true) then inbox.add(Command.Lens(LensPlan(Input.tokens(lensTokens), IndexedSeq(LensTap(0, 0)), 1), reply, salt = "")): Unit
        override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit =
          copies.incrementAndGet()
          super.copyKv(from, to, rows)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 256)
        inbox.add(Command.Generate(source))
        CompletableFuture.allOf(source.result, reply).whenComplete((_, _) => inbox.put(Command.Shutdown)): Unit
        Scheduler(model, None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 4096, parallel = 2),
          false, metrics, Set.empty, inbox).run()
        assert(source.result.join().isRight)
        assert(reply.join().isRight)
        assertEquals(copies.get(), 0)
      }
    }
  }

  test("a request waits for a slot in use where there is no memory for another, and goes on in it") {
    val caches = java.util.concurrent.atomic.AtomicInteger()
    val backend = new CpuBackend():
      override def kvCache(layout: KvLayout): KvCache =
        if caches.incrementAndGet() == 2 then throw CudaError("another slot", outOfMemory = true) else super.kvCache(layout)
    val asked = Seq(agent(1), agent(2))
    val answers = serve(Seq(asked), parallel = 2, backend)
    assert(caches.get() >= 2, "no second slot was asked for")
    assertEquals(answers.map(_.cachedTokens), Vector(0, 700))
    assertEquals(answers.map(_.text), asked.map(alone))
  }
