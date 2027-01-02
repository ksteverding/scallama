package scallama

import scallama.backend.CpuBackend
import scallama.model.SlidingWindowFixture
import scallama.server.OpenAiServer
import scallama.tokenizer.{Message, Role, Segment}
import scallama.video.Ffmpeg
import scallama.Fixtures.ok
import java.io.{ByteArrayOutputStream, PrintStream}
import java.net.{InetSocketAddress, URI}
import java.net.http.{HttpClient, HttpRequest, HttpResponse}
import java.nio.file.Files
import scala.util.Using

/** Conversations and questions about videos as a user meets them. */
class ChatSuite extends munit.FunSuite:
  private def withVideo(seconds: Int, context: Int, tokens: Iterator[Int])(use: (Engine, Array[Byte]) => Unit): Unit =
    assume(Ffmpeg.available, "needs ffmpeg and ffprobe")
    val path = Files.createTempFile("watch-times", ".mp4")
    try
      val made = ProcessBuilder(Ffmpeg.program("ffmpeg"), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        s"color=red:size=16x16:rate=4:duration=$seconds", path.toString).inheritIO().start()
      assertEquals(made.waitFor(), 0)
      SlidingWindowFixture.modelFile(42, family = "gemma3", independent = true, assistant = true,
          trained = context, firstToken = "red", eos = 1) { model =>
        SlidingWindowFixture.gemmaProjector { projector =>
          val options = EngineOptions(device = Device.Cpu, contextSize = context)
          val backend = new CpuBackend():
            override def top(x: Buf, n: Int, width: Int, k: Int): IndexedSeq[Top] =
              // All requests are greedy, one lane at a time. Supply the next word or EOS.
              IndexedSeq.fill(n)(Top(Array(tokens.next()), Array(1f)))
          Using.resource(new Engine("watch-times", model, _ => None, Some(projector), options, Some(() => backend))) { engine =>
            use(engine, Files.readAllBytes(path))
          }
        }
      }
    finally Files.deleteIfExists(path): Unit

  private def partAt(parts: Seq[Segment], time: Double): Int =
    val index = parts.indexWhere(part => part.from <= time && time < part.until)
    assert(index >= 0, s"no part contains $time in $parts")
    index + 1

  test("a timed revisit is attributed to its own video part"):
    // The first note names RED and the second note does not. The question's time is in the second part.
    val tokens = Iterator(0, 1, 2, 1) ++ Iterator.continually(Seq(2, 1)).flatten
    withVideo(12, 512, tokens) { (engine, video) =>
      val parts = engine.videoParts(video).ok
      assertEquals(parts.length, 2)
      val timed = partAt(parts, 9)
      assertEquals(timed, 2)
      val watched = engine.watch(video, "What does RED do at 0:09?")().ok
      assertEquals(watched.notes.map(_.text), Seq("red", "c"))
      assertEquals((watched.looked, watched.found.length), (Seq(timed), 1))
    }

  test("a capped video answer reports a length finish over HTTP"):
    // The note and the revisit both stop. The final answer always has another ordinary token.
    val tokens = Iterator(0, 1, 0, 1) ++ Iterator.continually(0)
    withVideo(1, 1024, tokens) { (engine, video) =>
      Using.resource(OpenAiServer(engine, InetSocketAddress("127.0.0.1", 0))) { server =>
        server.start()
        val data = java.util.Base64.getEncoder.encodeToString(video)
        val body = s"""{"video_parts":true,"messages":[{"role":"user","content":[{"type":"text","text":"What happens at 0:00?"},{"type":"input_video","input_video":{"data":"$data"}}]}]}"""
        val request = HttpRequest.newBuilder(URI.create(s"http://127.0.0.1:${server.address.getPort}/v1/chat/completions"))
          .POST(HttpRequest.BodyPublishers.ofString(body)).build()
        val reply = HttpClient.newHttpClient().send(request, HttpResponse.BodyHandlers.ofString())
        assertEquals(reply.statusCode(), 200, reply.body())
        val answer = ujson.read(reply.body())("choices")(0)
        assert(answer("message")("content").str.nonEmpty)
        assertEquals(answer("finish_reason").str, FinishReason.Length.tag)
      }
    }

  test("two distant named times each get a video revisit"):
    withVideo(30, 512, Iterator.continually(Seq(2, 1)).flatten) { (engine, video) =>
      val parts = engine.videoParts(video).ok
      val first = partAt(parts, 3)
      val last = partAt(parts, 27)
      assert(last > first + 1, parts)
      val watched = engine.watch(video, "What happens at 0:03 and at 0:27?")().ok
      assertEquals((watched.looked, watched.found.length), (Seq(first, last), 2))
    }

  /** Lines as a terminal gives them: each with whether more was waiting behind it. */
  private final class Typed(entries: (String, Boolean)*) extends Lines:
    private val left                  = entries.iterator
    private var behind                = false // whether the line read last had another waiting behind it
    def next(): Option[String]        = left.nextOption().map { (line, more) => behind = more; line }
    def waiting: Boolean              = behind

  private def typed(lines: String*): Typed = Typed(lines.map(_ -> false)*)

  /** Answers with the number of messages it was given; `context` positions, of which each message takes ten. */
  private class Echo(context: Int = 100, finish: FinishReason = FinishReason.Stop) extends Partner(context, 400, Int.MaxValue):
    val asked = Vector.newBuilder[Vector[Message]]
    def length(messages: Vector[Message]): Option[Int] = Some(messages.length * 10).filter(_ <= context)
    def answer(messages: Vector[Message])(onText: String => Unit): Either[Rejection, CompletionResult] =
      asked += messages
      val text = s"answer ${messages.count(_.role == Role.User)}"
      onText(text)
      Right(CompletionResult(text, finish, messages.length * 10, 0, if finish == FinishReason.Stop then 10 else context - messages.length * 10, 1, 1))
    def figures(result: CompletionResult): String = s"[figures ${result.completionTokens}]"

  /** What a conversation wrote: the answers, and everything else. */
  private def held(partner: Partner, lines: Lines, system: Vector[Message] = Vector.empty): (String, String) =
    val (out, notes) = (ByteArrayOutputStream(), ByteArrayOutputStream())
    Chat(partner, system, lines, PrintStream(out), PrintStream(notes)).run()
    (out.toString, notes.toString)

  test("a processor memory shortage rejects the current turn"):
    val short = new RuntimeException("layer state") with scallama.backend.MemoryFault:
      val outOfMemory = true
      val terminal = false
    assertEquals(Main.chatTurn(throw short), Left(Rejection.Unsupported("\nlayer state")))

  test("a turn that failed to release memory reports the error"):
    val error = scallama.cuda.CudaError("scratch", outOfMemory = true)
    assertEquals(Main.chatTurn(throw error), Left(Rejection.Unsupported("\nscratch")))
    error.addSuppressed(IllegalStateException("release"))
    assert(intercept[scallama.cuda.CudaError](Main.chatTurn(throw error)) eq error)

  test("a line whose first word is a slash and letters is a command, anything else a message"):
    assertEquals(Chat.entry("/help"), Entry.Help)
    assertEquals(Chat.entry("/clear"), Entry.Clear)
    assertEquals(Chat.entry("/context"), Entry.Context)
    assertEquals(Chat.entry("/bye"), Entry.Bye)
    assertEquals(Chat.entry("/CLEAR now"), Entry.Clear)
    assertEquals(Chat.entry(""), Entry.Bye)
    assertEquals(Chat.entry("/exit"), Entry.Bye)
    assertEquals(Chat.entry("/quit"), Entry.Bye)
    assertEquals(Chat.entry("/frobnicate"), Entry.Unknown("/frobnicate"))
    assertEquals(Chat.entry("/"), Entry.Unknown("/"))
    assertEquals(Chat.entry("What is 1/2?"), Entry.Say("What is 1/2?"))
    assertEquals(Chat.entry("/etc/fstab is what?"), Entry.Say("/etc/fstab is what?"))
    assertEquals(Chat.entry("/help\nme with this"), Entry.Say("/help\nme with this"))

  test("lines that were waiting behind a line are one message with it, and a typed line is its own"):
    val pasted = Typed("first" -> true, "" -> true, "third " -> false, "typed" -> false)
    assertEquals(Chat.read(pasted), Some("first\n\nthird"))
    assertEquals(Chat.read(pasted), Some("typed"))
    assertEquals(Chat.read(pasted), None)
    // The input may end while more was said to wait.
    assertEquals(Chat.read(Typed("only" -> true)), Some("only"))

  test("a file or a pipe is a message a line, a terminal joins what is waiting"):
    def reader = java.io.BufferedReader(java.io.StringReader("a\nb\n"))
    val piped  = Lines.of(reader, terminal = false)
    assertEquals(Seq(Chat.read(piped), Chat.read(piped), Chat.read(piped)), Seq(Some("a"), Some("b"), None))
    assertEquals(Chat.read(Lines.of(reader, terminal = true)), Some("a\nb"))

  test("pasted-line joining is decided by the input stream alone"):
    assertEquals(Lines.inputIsTerminal(_ => Some(true)), true)
    assertEquals(Lines.inputIsTerminal(_ => Some(false)), false)

  test("a pasted paragraph is one turn, and three typed lines are three"):
    val one = Echo()
    held(one, Typed("a" -> true, "b" -> true, "c" -> false))
    assertEquals(one.asked.result().map(_.map(_.content)), Vector(Vector("a\nb\nc")))
    val three = Echo()
    val (out, notes) = held(three, typed("a", "b", "c"))
    assertEquals(three.asked.result().length, 3)
    assert(out.contains("answer 3") && notes.contains("[figures 10]"), out + notes)

  test("a turn of the conversation is what the partner says of an answer, not its text with the reasoning"):
    val partner = new Echo:
      override def said(messages: Vector[Message], result: CompletionResult): Message =
        Message(Role.Assistant, "", reasoning = Some(result.text))
    held(partner, typed("a", "b"))
    val answer = partner.asked.result().last(1)
    assertEquals((answer.content, answer.reasoning), ("", Some("answer 1")))

  test("/help lists the commands and an unknown one names /help; neither reaches the model"):
    val partner      = Echo()
    val (out, notes) = held(partner, typed("/help", "/frobnicate", "/bye", "never read"))
    assertEquals(partner.asked.result(), Vector.empty)
    assert(Seq("/help", "/clear", "/context", "/bye").forall(Chat.Commands.contains) && notes.contains(Chat.Commands), notes)
    assert(notes.contains("'/frobnicate' is not a command of the conversation, and was not sent to the model: /help lists the commands."), notes)
    assertEquals(out, "\n> \n> \n> ")

  test("/clear forgets the turns and keeps the system prompt"):
    val partner = Echo()
    val system  = Vector(Message(Role.System, "Be terse."))
    val (_, notes) = held(partner, typed("one", "two", "/clear", "three"), system)
    assertEquals(partner.asked.result().map(_.map(_.content)), Vector(
      Vector("Be terse.", "one"),
      Vector("Be terse.", "one", "answer 1", "two"),
      Vector("Be terse.", "three"),
    ))
    assert(notes.contains("The conversation is forgotten; the system prompt stays. The next message begins a new one."), notes)
    assertEquals(Messages.cleared(system = false), "The conversation is forgotten. The next message begins a new one.")

  test("/context says how much of the context the conversation takes"):
    val (_, notes) = held(Echo(), typed("/context", "one", "/context"))
    assert(notes.contains("The conversation takes 0 of the 100 positions it can reach (0%)."), notes)
    assert(notes.contains("The conversation takes 20 of the 100 positions it can reach (20%)."), notes)

  test("a conversation that is full stays open: a message is turned away until /clear begins anew"):
    val partner    = Echo(context = 30, finish = FinishReason.Context)
    val (_, notes) = held(partner, typed("one", "two", "/context", "/clear", "three"))
    assertEquals(partner.asked.result().map(_.map(_.content)), Vector(Vector("one"), Vector("three")))
    assert(notes.contains(Messages.conversationFull(30, 30, 400)), notes)
    assert(notes.linesIterator.contains(Messages.stillFull), notes)
    assert(notes.contains("The conversation takes 30 of the 30 positions it can reach (100%). No further message can be taken: /clear begins a new conversation."), notes)

  test("the end of the input ends the conversation and the line the prompt left open"):
    assertEquals(held(Echo(), typed())._1, "\n> \n")

  test("the banner names the model, the context and /help"):
    assertEquals(
      Messages.banner("llama3.2:1b", "cuda", 131072, asked = false),
      "llama3.2:1b on cuda, context of up to 131072 positions, taken as the conversation grows. /help lists the commands; an empty line or Ctrl-D ends.",
    )

  test("an option that goes with a prompt is not passed over in a conversation"):
    val error = intercept[UsageError](Args.parseFor("chat", List("--image", "photo.jpg")))
    assertEquals(error.message, "chat does not take --image. Use it with generate, run with a prompt.")

  test("an answer is a turn with its reasoning apart, and reasoning a limit cut stays reasoning"):
    import scallama.tokenizer.{ChatTemplate, ResponseReader}
    def said(text: String) = Chat.said(ResponseReader(ChatTemplate.Qwen3, thinking = true, Nil), text)
    val whole = said("<think>\nCounting.\n</think>\n\nFour.")
    assertEquals((whole.content.trim, whole.reasoning.map(_.trim)), ("Four.", Some("Counting.")))
    val cut = said("<think>\nCounting, and counting on")
    assertEquals((cut.content, cut.reasoning.map(_.trim)), ("", Some("Counting, and counting on")))
    // So the next turn shows neither an answer it did not give nor a block it did not close.
    val next = ChatTemplate.Qwen3.render(Seq(Message(Role.User, "Count."), cut, Message(Role.User, "Again.")), thinking = true, stableHistory = true)
    assert(!next.contains("counting on") && !next.contains("<think>\n\n</think>\n\n<think>"), next)

  test("--stable-history is on alone, on or off, and nothing else"):
    def history(args: String*) = Args.parse("--stable-history" :: args.toList).switch(CliOption.StableHistory)
    assertEquals(Seq(history(), history("on"), history("off")), Seq(Some(true), Some(true), Some(false)))
    assertEquals(intercept[UsageError](history("yes")).message, "--stable-history is on or off, not 'yes'")

  test("rows that go for want of memory say the memory, and those that go at the context the context"):
    assert(Messages.leftOut(300, 0, 40960, held = 34816).exists(_.contains("34816 positions the card's memory holds")))
    assert(Messages.leftOut(300, 0, 1024, held = 1024).exists(_.contains("1024 positions that are held")))
    assertEquals(Messages.leftOut(300, 300, 1024), None)
