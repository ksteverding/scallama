package scallama

import scallama.Fixtures.ok
import scallama.model.ModelStore
import scallama.sampling.SamplingParams
import scallama.tokenizer.{Message, Role}
import scala.concurrent.{Await, Future}
import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.duration.Duration
import scala.util.Using

/** Agents behind one system prompt on whole models with recurrent state, more of them than the engine has slots: each reads on
  * from what another has read, or from host memory, and is answered as if it were alone. In exact mode an answer does not
  * depend on how the rows of its prompt were batched, so any difference is a fault of the copies.
  */
class AgentsOnOnePromptSuite extends munit.FunSuite:
  override val munitTimeout = Duration(5, "min")

  private val system = Message(Role.System, (1 to 40).map(i => s"Rule $i: a question about item $i of the store is answered in one short sentence, with the number ${i * 7}.").mkString("\n"))
  /** Each agent has notes of its own, long enough that its conversation is worth bringing back from host memory. */
  private val asked  = Seq("What is the capital of France?", "Name three uses of copper.", "Which number belongs to item 5?", "Why is the sky blue?", "What do bees make?")
    .zipWithIndex.map((question, who) => (1 to 30).map(i => s"Note $i of agent $who: shelf ${i * (who + 2)} holds ${i + who} boxes.").mkString("\n") + "\n" + question)

  private def request(messages: Message*) = CompletionRequest(Prompt.Chat(system +: messages), SamplingParams.Greedy, maxTokens = 24, logProbs = Some(0))
  /** What was said, and how likely each token was. */
  private def said(answer: CompletionResult) = answer.text -> answer.logProbs.map(_.logProb)

  private val Models = Seq("qwen3.5:0.8b", "lfm3:1.7b")
  private def available(name: String): Unit =
    assume(ModelStore.resolve(name).isRight, s"model $name is not available locally")
    assume(Fixtures.ownDeviceMemory && Fixtures.parksOnHost, "needs a CUDA device and host memory to park in")

  for name <- Models do test(s"five agents on one system prompt are answered on three slots of $name as each would be alone") {
    available(name)
    // With a store, as `serve` has one, and not adapting: what loses its slot is parked, whatever a copy costs on the host at hand.
    val options = EngineOptions(exact = true, contextSize = 4096, parallel = 3, adapting = false, parkedBytes = None)
    Using.resource(Engine.load(name, options)) { engine =>
      def together(requests: Seq[CompletionRequest]) = requests.map(r => Future(engine.complete(r)().ok)).map(Await.result(_, Duration(2, "min")))
      val first  = asked.map(q => request(Message(Role.User, q)))
      val opened = together(first)
      // One read the system prompt, whichever came first, and nobody else read it again.
      val shared = opened.map(_.cachedTokens).sorted
      assertEquals(shared.head, 0)
      assert(shared(1) >= 600 && shared.forall(_ < opened.map(_.promptTokens).min), shared)
      val next = asked.zip(opened).map((q, answer) => request(Message(Role.User, q), Message(Role.Assistant, answer.text), Message(Role.User, "Say it again in other words.")))
      val went = together(next)
      // Two of them had lost their slots. Each goes on behind its own question at least.
      assert(went.map(_.cachedTokens).min > shared.last, went.map(_.cachedTokens))
      for ((request, answer), i) <- (first ++ next).zip(opened ++ went).zipWithIndex do
        val alone = engine.complete(request.copy(cacheSalt = s"alone $i"))().ok
        assertEquals(alone.cachedTokens, 0)
        // A card that answers the same request alone in two ways says nothing about the copies (model.ExactPassesSuite).
        if said(answer) != said(alone) then
          assertEquals(said(engine.complete(request.copy(cacheSalt = s"again $i"))().ok), said(alone), "the same request alone, twice: this card does not repeat itself")
        assertEquals(said(answer), said(alone))
    }
  }

  for name <- Models do test(s"agents one after another read the same passes on $name as alone, so in 16 bits too nothing in their answers differs") {
    available(name)
    Using.resource(Engine.load(name, EngineOptions(contextSize = 4096, parallel = 3, adapting = false))) { engine =>
      // With a seed the engine does not try other kernels at work.
      val requests = asked.map(q => request(Message(Role.User, q))).map(r => r.copy(sampling = r.sampling.copy(seed = Some(1))))
      val shared = requests.map(engine.complete(_)().ok)
      assert(shared.tail.forall(_.cachedTokens >= 600), shared.map(_.cachedTokens))
      // Each began with a copy in a slot of its own: the third still has all of its prompt, though two came after it.
      val again = engine.complete(requests(2))().ok
      assert(again.cachedTokens > shared.map(_.cachedTokens).max, again.cachedTokens)
      assertEquals(said(again), said(shared(2)))
      for ((request, answer), i) <- requests.zip(shared).zipWithIndex do assertEquals(said(answer), said(engine.complete(request.copy(cacheSalt = s"alone $i"))().ok))
    }
  }
