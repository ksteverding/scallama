package scallama

import scallama.Fixtures.ok
import scallama.backend.{CpuBackend, MemorySize}
import scallama.cuda.CudaError
import scallama.model.{Input, RecurrentFixture, Transformer}
import scallama.sampling.SamplingParams
import scallama.tokenizer.{ChatTemplate, Message, Role, Tokenizer}
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.atomic.AtomicInteger
import scala.util.Using

/** Where a model with recurrent state can go back to in a prompt: behind what the prompts of other
  * conversations have in common with it.
  */
class PromptMarksSuite extends munit.FunSuite:
  private val End = 31

  /** A letter an input, and the end of a turn one. */
  private def letters(text: String): Array[Input] =
    text.split("(?<=<\\|im_end\\|>)").flatMap { turn =>
      val said = turn.stripSuffix("<|im_end|>")
      said.map(c => Input.token(1000 + c)) ++ Option.when(turn != said)(Input.token(End))
    }

  test("a Qwen4 prompt is marked behind the caller's system message, and behind its tools where it has some") {
    val template = ChatTemplate.select("qwen4exp", _ => true).get
    val system   = Message(Role.System, "You are one of many. " * 15)
    val tools    = Seq(ujson.Obj("type" -> "function", "function" -> ujson.Obj("name" -> "look", "description" -> "Look. " * 50)))
    val turns    = Seq.tabulate(4)(i => Seq(Message(Role.User, s"Question $i?"), Message(Role.Assistant, s"Answer $i.")))
    def rendered(messages: Seq[Message], tools: Seq[ujson.Value]) = template.render(messages, thinking = true, tools)
    def places(text: String) = Job.resting(letters(text), Set(End)).map(at => letters(text).take(at)).map(_.length)
    def behind(text: String, last: String) = letters(text.take(text.lastIndexOf(last) + last.length) + "<|im_end|>").length
    for said <- 0 to 3; own <- Seq(Nil, tools) do
      val text = rendered(system +: (turns.take(said).flatten :+ turns(said).head), own)
      val task = behind(text, system.content)
      assertEquals(places(text), Option.when(own.nonEmpty)(behind(text, "</tool_call>")).toSeq ++ Seq(task, behind(text, s"Question $said?")), text)
  }

  test("a turn that saves too little to go back to is no place of its own") {
    def prompt(turns: Int*) = turns.toArray.flatMap(n => Array.fill(n - 1)(Input.token(1)) :+ Input.token(End)) :+ Input.token(2)
    val least = Job.LeastGain
    assertEquals(Job.resting(prompt(least - 1, 1, 40, 9), Set(End)), Seq(least, least + 49))
    assertEquals(Job.resting(prompt(least, least - 1, 40), Set(End)), Seq(least, 2 * least + 39))
    assertEquals(Job.resting(prompt(least, least, 40), Set(End)), Seq(least, 2 * least, 2 * least + 40))
    // Where no turn is long, the first keeps its place.
    assertEquals(Job.resting(prompt(12, 40, 30), Set(End)), Seq(12, 82))
    assertEquals(Job.resting(prompt(12), Set(End)), Seq(12))
    assertEquals(Job.resting(Array.fill(9)(Input.token(1)), Set(End)), Nil)
  }

  private def said(seed: Int, n: Int): Array[Int] = Array.tabulate(n)(i => 1 + (seed * 7 + i * (3 + seed % 5) + i / 11) % 29)
  private def turn(seed: Int, n: Int): Array[Int] = said(seed, n - 1) :+ End

  /** Answers `prompts` one after another in one slot, and says how much of each was not read again. */
  private def inOneSlot(backend: CpuBackend, prompts: Seq[Array[Int]]): Seq[CompletionResult] = RecurrentFixture.modelFile(4096) { file =>
    Using.resource(backend) { cpu =>
      val metrics = Metrics()
      val inbox   = LinkedBlockingQueue[Command]()
      val jobs = prompts.map { tokens =>
        val inputs = Input.tokens(tokens)
        Job(CompletionRequest(Prompt.Raw(""), SamplingParams.Greedy, maxTokens = 3, pastEnd = true), Encoded(inputs, Nil), _ => (), metrics, Tokenizer.fromGguf(file), Job.resting(inputs, Set(End)))
      }
      for (job, next) <- jobs.zip(jobs.drop(1).map(Command.Generate(_)) :+ Command.Shutdown) do job.result.whenComplete((_, _) => inbox.add(next): Unit): Unit
      inbox.add(Command.Generate(jobs.head))
      Scheduler(Transformer(cpu, file, maxBatch = 256), None, None, None, None, EngineOptions(device = Device.Cpu, contextSize = 4096, parallel = 1), false, metrics, Set.empty, inbox).run()
      jobs.map(_.result.join().ok)
    }
  }

  test("three turns later another conversation still goes on from behind the tools and the system message") {
    val (tools, system) = (turn(1, 300), turn(2, 400))
    val talk = (1 to 4).map(i => turn(10 + i, 40) ++ turn(20 + i, 30))
    def conversation(turns: Int) = tools ++ system ++ talk.take(turns - 1).flatten ++ talk(turns - 1).take(40) ++ said(5, 4)
    val answers = inOneSlot(CpuBackend(), (1 to 4).map(conversation) :+ (tools ++ system ++ turn(50, 60) ++ said(5, 4)) :+ (tools ++ turn(51, 400) ++ said(5, 4)))
    // A turn goes on from the end of the question before it.
    assertEquals(answers.map(_.cachedTokens), Vector(0, 740, 810, 880, 700, 300))
  }

  test("a place to come back to that finds no memory is left out, and the request is answered") {
    val prompts = Seq(300, 280, 40).scanLeft(Array.empty[Int])((before, n) => before ++ turn(n, n)).drop(1).map(_ ++ said(5, 4))
    val whole = inOneSlot(CpuBackend(), prompts)
    val made  = AtomicInteger()
    // The live state and one place find memory, and no more do.
    val short = new CpuBackend():
      override def memory(layers: Int, size: MemorySize): Memory =
        if made.incrementAndGet() > 2 then throw CudaError("no state", outOfMemory = true)
        super.memory(layers, size)
    val answers = inOneSlot(short, prompts)
    assert(made.get > 2)
    assertEquals(answers.map(_.text), whole.map(_.text))
    assertEquals(answers.map(_.cachedTokens), Vector(0, 300, 300))
    assertEquals(whole.map(_.cachedTokens), Vector(0, 300, 580))
  }
