package scallama

/** The command line's options: what was given without its value is said, not passed over. */
class ArgsSuite extends munit.FunSuite:
  /** What a child `scallama.Main` writes, and the status it ends with. */
  private def mainExit(status: Int, arguments: String*): String =
    val child = Fixtures.testJvm("scallama.Main", arguments*).start()
    try
      // Read while it runs: a system short of pipe memory gives a pipe of 4 KiB, which the help does not fit.
      val written = java.util.concurrent.CompletableFuture.supplyAsync(() => child.getInputStream.readAllBytes())
      assertWaited(child.waitFor(20, java.util.concurrent.TimeUnit.SECONDS), arguments.mkString(" "))
      val output = new String(written.get(20, java.util.concurrent.TimeUnit.SECONDS), java.nio.charset.StandardCharsets.UTF_8)
      assertEquals(child.exitValue(), status, if status == 0 then output.take(200) else output)
      output
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit

  /** The one line a refused command writes. */
  private def refusal(arguments: String*): String =
    val output = mainExit(2, arguments*)
    val lines  = output.linesIterator.toList
    assertEquals(lines.length, 1, output)
    lines.head

  /** What a child `scallama.Main` prints for help. */
  private def helped(arguments: String*): String = mainExit(0, arguments*)

  test("the removed command stops before help, option parsing or a model load"):
    val message = "The tune command was removed in 0.4.1. The engine measures kernels at first start and keeps comparing them while serving requests, and bench shows its choices."
    for args <- Seq(Seq("--model", "missing.gguf", "--backend", "cpu"), Seq("--paged-attention-at", "128"), Seq("--help")) do
      assertEquals(refusal(("tune" +: args)*), message)
    val launcher = ProcessBuilder("bin/scallama", "tune", "--help").redirectErrorStream(true)
    launcher.environment().put("JAVA_HOME", "missing-jdk"): Unit
    launcher.environment().put("SCALLAMA_VECTOR", "1"): Unit
    val child = launcher.start()
    assertEquals(child.waitFor(), 2)
    assertEquals(new String(child.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8), message + "\n")

  test("an option with a value is read, one that was not given is none"):
    val opts = Args.parse(List("--model", "m", "--think"))
    assertEquals(opts.get(CliOption.Model), Some("m"))
    assertEquals(opts.get(CliOption.Image), None)
    assert(opts.flag(CliOption.Think))

  test("an option given without its value is an error, not the same as not given"):
    val opts = Args.parse(List("--model", "m", "--image"))
    assertEquals(intercept[UsageError](opts.get(CliOption.Image)).message, "--image needs a value")
    assertEquals(intercept[UsageError](opts.required(CliOption.Image)).message, "--image needs a value")

  test("a number given without its value is said as a number"):
    val opts = Args.parse(List("--context"))
    assertEquals(intercept[UsageError](opts.int(CliOption.Context, 1, least = 0)).message, "--context needs a number")

  test("an empty text is the same as none"):
    assertEquals(Args.parse(List("--system", "", "--prompt", "p")).text(CliOption.System), None)

  test("a range of layers that ends in a dash is refused"):
    intercept[UsageError](LensCommand.ask(Args.parse(List("--layers", "8-"))))
    assertEquals(LensCommand.ask(Args.parse(List("--layers", "8-12"))).layers, Some(model.LensLayers(8, 12)))
    assertEquals(LensCommand.ask(Args.parse(List("--layers", "8"))).layers, Some(model.LensLayers(8, 8)))
    assertEquals(LensCommand.ask(Args.parse(List("--layers", "every:4"))).layers, Some(model.LensLayers.Every(4)))
    for wrong <- Seq("every:0", "every:", "12-8", "-1") do intercept[UsageError](LensCommand.ask(Args.parse(List("--layers", wrong))))
    assertEquals(LensCommand.ask(Args.parse(List("--positions", "last:7"))).positions, model.LensPositions.Latest(7))
    for wrong <- Seq("last:0", "last:", "-1", "generated") do intercept[UsageError](LensCommand.ask(Args.parse(List("--positions", wrong))))
    assertEquals(Seq(List("--mask-punctuation"), Nil).map(args => LensCommand.ask(Args.parse(args)).maskPunctuation), Seq(true, false))

  test("a single lens position parses as itself and a negative one is refused"):
    assertEquals(model.LensPositions.parse("3"), Some(model.LensPositions.Selected(Seq(3))))
    assertEquals(model.LensPositions.parse("-1"), None)
    assertEquals(LensCommand.ask(Args.parse(List("--positions", "3"))).positions, model.LensPositions.Selected(Seq(3)))
    val (most, usual) = (LensPicture.MostPositions, LensCommand.ReplyTokens)
    def asked(options: String*) = LensCommand.ask(Args.parse(options.toList)).positions
    for unfit <- Seq(Nil, List("--json", "--positions", "last:3"), List("--json", "--steer", "Paris@0-1=0.5", "--lens", "lens.gguf")) do
      val error = intercept[UsageError](Args.parseFor("lens", List("--model", "m", "--prompt", "p", "--max-tokens", "9") ++ unfit))
      assert(error.message.contains("--max-tokens"), error.message)
    assertEquals(asked("--html", "page.html"), model.LensPositions.Conversation(most, usual))
    assertEquals(asked("--html", "page.html", "--max-tokens", "9"), model.LensPositions.Conversation(most, 9))
    assertEquals(asked("--html", "page.html", "--max-tokens", "0"), model.LensPositions.Latest(most))
    assertEquals(asked("--json", "--max-tokens", "9"), model.LensPositions.Conversation(most, 9))
    assertEquals(asked("--json"), model.LensPositions.Last)
    intercept[UsageError](LensCommand.ask(Args.parse(List("--positions", "-1"))))

  test("a number outside what an option takes is refused with what it takes"):
    val opts = Args.parse(List("--parallel", "33", "--context", "0"))
    assertEquals(intercept[UsageError](opts.int(CliOption.Parallel, 1, least = 1, most = 32)).message, "--parallel must be 1 to 32, and 33 was given")
    assertEquals(intercept[UsageError](opts.int(CliOption.Context, 4096, least = 1)).message, "--context must be 1 or more, and 0 was given")
    assertEquals(opts.int(CliOption.MaxTokens, 512, least = 1), 512)

  test("an option may be given with its value after an equals sign, whatever the value begins with"):
    val opts = Args.parse(List("--prompt=--think", "--think", "--temp=0.5"))
    assertEquals(opts.get(CliOption.Prompt), Some("--think"))
    assertEquals(opts.double(CliOption.Temp, 1.0), 0.5)
    assert(opts.flag(CliOption.Think))
    assert(Args.isOption("--think") && Args.isOption("--prompt=x y") && !Args.isOption("-h") && !Args.isOption("--"))
    assert(Args.givesPrompt(List("--think", "--prompt=x")) && Args.givesPrompt(List("--prompt", "x")) && !Args.givesPrompt(List("--prompts")))

  test("an option that never takes a value does not take -h as its value"):
    assertEquals(CommandLine.options.filter(_.value == CliValue.Flag).map(_.name).toSet,
      Set("english", "exact", "json", "logprobs", "mask-punctuation", "raw", "stable-batching", "think", "video-parts"))
    // -h after a no-value option is not swallowed, so it is not that option's value.
    val opts = Args.parse(List("--json"))
    assert(opts.flag(CliOption.Json))
    assertEquals(intercept[UsageError](Args.parse(List("--json", "-h"))).message, "unexpected argument '-h'")
    // A value option still takes -h as its value.
    assertEquals(Args.parse(List("--prompt", "-h")).get(CliOption.Prompt), Some("-h"))

  test("help follows either bare optional switch"):
    for flag <- Seq("--prefix-sharing", "--stable-history"); help <- Seq("-h", "--help") do
      assert(Help.asked("serve", List("--model", "M", flag, help)))
      assert(!Args.takesValue(flag, help))

  test("a no-value flag never takes the next word as its value"):
    val e = intercept[UsageError](Args.parse(List("--think", "false")))
    assertEquals(e.message, "unexpected argument 'false'")
    val withModel = Args.parse(List("--json", "--model", "m"))
    assert(withModel.flag(CliOption.Json))
    assertEquals(withModel.get(CliOption.Model), Some("m"))
    val withPrompt = Args.parse(List("--think", "--prompt", "x"))
    assert(withPrompt.flag(CliOption.Think))
    assertEquals(withPrompt.get(CliOption.Prompt), Some("x"))
    assertEquals(intercept[UsageError](Args.parse(List("--think=false"))).message, "--think takes no value")

  test("prefix sharing can be automatic, bare, on or off"):
    def options(args: String*) = EngineArgs(Args.parse(args.toList), defaultParallel = 4)
    assertEquals(options().prefixSharing, None)
    assertEquals(options("--prefix-sharing", "--context", "64").prefixSharing, Some(true))
    assertEquals(options("--prefix-sharing", "on").prefixSharing, Some(true))
    assertEquals(options("--prefix-sharing", "off").prefixSharing, Some(false))
    assertEquals(options("--prefix-sharing=off").prefixSharing, Some(false))
    assertEquals(intercept[UsageError](options("--prefix-sharing", "auto")).message, "--prefix-sharing is on or off, not 'auto'")

  test("only stop at the context end lets the engine choose shared pages"):
    for end <- Seq("stop", "go-on", "page", "forget") do
      val options = EngineArgs(Args.parse(List("--at-context-end", end)), defaultParallel = 4)
      assertEquals(options.pastContext, end != "stop")

  test("every command takes or refuses each declared option"):
    val engine = Set("model", "backend", "gpu", "context", "parallel", "at-context-end", "exact",
      "kv-cache", "prefix-sharing", "stable-batching", "projector", "ngram-table", "image-tokens")
    val draft = Set("draft", "assistant", "draft-length", "draft-min-confidence")
    val sampling = Set("temp", "top-k", "top-p", "min-p", "seed")
    val chat = engine ++ draft ++ sampling ++ Set("system", "max-tokens", "think", "reasoning-effort", "stable-history")
    val generate = engine ++ draft ++ sampling ++ Set("system", "max-tokens", "think", "reasoning-effort", "prompt", "image", "audio", "video",
      "video-parts", "speak", "read-out", "voice", "language", "raw", "logprobs", "top", "json")
    val uses = Map(
      "run" -> (chat ++ generate), "chat" -> chat, "generate" -> generate,
      "serve" -> (engine ++ draft ++ Set("stable-history", "host", "port", "embedding-model", "lens")),
      "bench" -> (engine ++ draft ++ Set("tokens", "requests", "runs")),
      "pull" -> Set.empty[String], "list" -> Set("json", "drafts-for"), "embed" -> (engine + "prompt"),
      "decide" -> (engine + "request"), "tokenize" -> Set("model", "prompt"), "inspect" -> Set("model"),
      "lens" -> (engine ++ Set("prompt", "system", "think", "reasoning-effort", "raw", "json", "top", "layers", "positions", "mask-punctuation", "lens", "steer", "watch", "html", "from", "gloss", "compare", "max-tokens", "port", "beside", "english")),
      "stats" -> Set("host", "port", "watch", "json"), "help" -> Set.empty[String], "version" -> Set.empty[String],
    )
    assertEquals(CommandLine.Commands.toSet, uses.keySet)
    assertEquals(CommandLine.options.map(_.name).sorted, uses.valuesIterator.flatten.toSet.toSeq.sorted)

    def words(command: String, option: CliOption): List[String] =
      val argument = option.value match
        case CliValue.Flag => option.flag
        case CliValue.Switch => s"${option.flag}=on"
        case CliValue.Value =>
          val value = option match
            case CliOption.Voice => "male"
            case CliOption.ReasoningEffort => "low"
            case _ => "1"
          s"${option.flag}=$value"
      val withMode = option match
        case CliOption.Top if command == "generate" || command == "run" => List("--logprobs")
        case CliOption.Voice | CliOption.Language => List("--read-out=file.wav")
        case CliOption.VideoParts => List("--video=clip.mp4")
        case CliOption.DraftLength | CliOption.DraftMinConfidence if command == "bench" =>
          List("--assistant=auto")
        case CliOption.From => List("--html=out.html")
        case CliOption.Gloss | CliOption.Beside | CliOption.English if command == "lens" => List("--html=out.html", "--prompt=p")
        case CliOption.Steer if command == "lens" => List("--lens=lens.gguf", "--prompt=p")
        case CliOption.Html | CliOption.Json | CliOption.Positions if command == "lens" => List("--prompt=p")
        case _ => Nil
      argument :: withMode

    def check(command: String, option: CliOption, accepted: Boolean, parse: => Args): Unit =
      val clue = s"$command ${option.flag}"
      if accepted then assert(parse.flag(option), clue)
      else
        val message = intercept[UsageError](parse).message
        assert(message.startsWith(s"$command does not take ${option.flag}. Use it with "), message)
        val places = uses.collect { case (name, names) if name != "run" && names(option.name) => name }.toSet
        assertEquals(message.stripPrefix(s"$command does not take ${option.flag}. Use it with ").stripSuffix(".")
          .split(", ").filterNot(_.startsWith("run")).toSet, places, clue)

    for command <- CommandLine.Commands; option <- CommandLine.options do
      val args = words(command, option)
      if command == "run" then
        if option != CliOption.Prompt then
          check("run without a prompt", option, chat(option.name), CommandLine.run("m", args).options)
          check("run with a prompt", option, generate(option.name), CommandLine.run("m", "p" :: args).options)
        else
          val invocation = CommandLine.run("m", args)
          assertEquals(invocation.command, "generate")
          assert(invocation.options.flag(option))
      else check(command, option, uses(command)(option.name), Args.parseFor(command, args))

  test("lens without a prompt takes the questions from a page, and refuses what only one reading has"):
    for fit <- Seq(Nil, List("--port", "0"), List("--max-tokens", "9"), List("--gloss", "words.json"), List("--watch", "a,b")) do
      assert(LensCommand.live(Args.parseFor("lens", List("--model", "m") ++ fit)))
    for unfit <- Seq(List("--html", "page.html"), List("--json"), List("--positions", "all"), List("--steer", "a@0-1=0.1", "--lens", "lens.gguf"), List("--beside", "q"), List("--english")) do
      assertEquals(refusal("lens" :: "--model" :: "m" :: unfit*), s"${unfit.head} needs --prompt. Without one the questions come from a page in the browser.")
    assert(refusal("lens", "--model", "m", "--prompt", "p", "--port", "9").startsWith("--port is for the page"))
    assertEquals(refusal("lens", "--model", "m", "--prompt", "p", "--beside", "q"), "--beside requires --html FILE.")
    assertEquals(refusal("lens", "--model", "m", "--prompt", "p", "--english"), "--english requires --html FILE.")
    val asked = LensCommand.asPage(Args.parse(List("--max-tokens", "9")), model.LensAsk())
    assertEquals((asked.positions, asked.top), (model.LensPositions.Conversation(LensPicture.MostPositions, 9), LensPicture.Searched))

  test("list --drafts-for takes a model name or a GGUF path and accepts --json"):
    val args = Args.parseFor("list", List("--drafts-for", "large:latest", "--json"))
    assertEquals(args.required(CliOption.DraftsFor), "large:latest")
    assert(args.flag(CliOption.Json))
    assertEquals(refusal("list", "--drafts-for", "--json"), "--drafts-for needs a value")
    assertEquals(refusal("list", "--drafts-for=/nowhere/at/all.gguf"), "no such file: /nowhere/at/all.gguf")

  test("chat refuses --voice and raw generate refuses --system before loading"):
    assertEquals(refusal("chat", "--model", "absent", "--voice", "male"),
      "chat does not take --voice. Use it with generate, run with a prompt.")
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--raw", "--system", "s"),
      "--system requires a chat prompt, but --raw bypasses the chat template and media.")
    assertEquals(refusal("run", "absent", "--voice", "male"),
      "run without a prompt does not take --voice. Use it with generate, run with a prompt.")
    for command <- Seq("pull", "help", "version", "list") do
      assert(refusal(command, "--voice", "male").startsWith(s"$command does not take --voice."))

  test("a bare --system is refused, while an explicitly empty one stays empty"):
    assertEquals(intercept[UsageError](Args.parse(List("--prompt", "p", "--system"))).message, "--system needs a value")
    assertEquals(Args.parse(List("--prompt", "p", "--system=")).text(CliOption.System), None)
    assertEquals(Args.parse(List("--prompt", "p", "--system", "")).text(CliOption.System), None)
    assertEquals(refusal("run", "absent", "q", "--system"), "--system needs a value")

  test("arguments are checked before a model is opened"):
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--temp", "0,7"),
      "--temp: '0,7' is not a valid number")
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--max-tokens", "x"),
      "--max-tokens: 'x' is not a valid number")
    assertEquals(refusal("chat", "--model", "absent", "--max-tokens", "x"),
      "--max-tokens: 'x' is not a valid number")
    assertEquals(refusal("tokenize", "--model", "absent"), "missing option --prompt")

  test("help after an option that takes no value is help, while the prompt after run MODEL may be -h"):
    assert(Help.asked("run", List("M", "--think", "-h")))
    assert(Help.asked("run", List("M", "--prompt", "p", "-h")))
    assert(!Help.asked("run", List("M", "-h")))
    assert(!Help.asked("run", List("M", "--", "-h")))
    assert(helped("run", "absent", "--think", "-h").contains("usage: scallama run"))
    assertEquals(refusal("run", "absent", "-h"), "error: 'absent' is neither a file nor a model in a local store: scallama pull absent fetches it")

  test("run accepts help after a quoted prompt"):
    for flag <- Seq("--help", "-h") do
      assert(helped("run", "absent", "--", "--think", flag).nonEmpty)

  test("stats refuses a watch interval below a second before it calls a server"):
    for value <- Seq("0", "-3") do
      assertEquals(refusal("stats", "--watch", value), s"--watch must be 1 or more, and $value was given")

  test("an image takes at least one position of the context"):
    for value <- Seq("0", "-1") do
      assertEquals(intercept[UsageError](EngineArgs(Args.parse(List("--image-tokens", value)), defaultParallel = 1)).message,
        s"--image-tokens must be 1 or more, and $value was given")

  test("sampling values that the sampler cannot take are refused before a model is opened"):
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--temp", "NaN"),
      "--temp must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38), and NaN was given")
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--temp", "-1"),
      "--temp must be a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38), and -1 was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "-1"),
      "--top-p must be a finite number from 0 to 1 that a 32-bit float holds, and -1 was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "Infinity"),
      "--top-p must be a finite number from 0 to 1 that a 32-bit float holds, and Infinity was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "1.0000001"),
      "--top-p must be a finite number from 0 to 1 that a 32-bit float holds, and 1.0000001 was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "1e-50"),
      "--top-p must be a finite number from 0 to 1 that a 32-bit float holds, and 1e-50 was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-k", "-2"),
      "--top-k must be a whole number from 0 to 2147483647, and -2 was given")
    assertEquals(refusal("chat", "--model", "absent", "--top-k", "1.5"),
      "--top-k must be a whole number from 0 to 2147483647, and 1.5 was given")
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "-0.1"),
      "--min-p must be a finite number from 0 to 1 that a 32-bit float holds, and -0.1 was given")
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "Infinity"),
      "--min-p must be a finite number from 0 to 1 that a 32-bit float holds, and Infinity was given")
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "1.0000001"),
      "--min-p must be a finite number from 0 to 1 that a 32-bit float holds, and 1.0000001 was given")
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "1e-50"),
      "--min-p must be a finite number from 0 to 1 that a 32-bit float holds, and 1e-50 was given")

  test("zero temperature, zero top-k, zero top-p and zero min-p keep their meanings"):
    val missing = "error: 'absent' is neither a file nor a model in a local store: scallama pull absent fetches it"
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "0"), missing)
    assertEquals(refusal("chat", "--model", "absent", "--top-p", "1"), missing)
    assertEquals(refusal("chat", "--model", "absent", "--top-k", "0"), missing)
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "0"), missing)
    assertEquals(refusal("chat", "--model", "absent", "--min-p", "1"), missing)

  test("a lens option that does not need the model is refused before the model is opened"):
    assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--top", "0"),
      "--top must be 1 or more, and 0 was given")
    assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--positions", "-1"),
      "--positions: '-1' is not last, last:200, all or a position at or after 0")
    assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--layers", "8-3"),
      "--layers: '8-3' is not all, a layer, a range such as 10-20 or every:4")
    assertEquals(refusal("lens", "--model", "absent", "--json"), "--json needs --prompt. Without one the questions come from a page in the browser.")
    assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--html", "/no-such-folder/out.html"),
      "--html: there is no folder /no-such-folder to write /no-such-folder/out.html into")
    assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--html", "out.html", "--json"),
      "--html cannot be combined with --json; choose one output format.")
    assertEquals(refusal("lens", "--from", "resp.json"),
      "--from requires --html FILE.")
    assertEquals(refusal("lens", "--from", "resp.json", "--html", "out.html", "--model", "absent"),
      "--model does not apply with --from, which draws a saved reading and loads no model.")

  test("a gloss file is a JSON object of words and meanings and a wrong one is refused before the model is opened"):
    val folder = java.nio.file.Files.createTempDirectory("scallama-gloss")
    try
      val good = folder.resolve("gloss.json")
      java.nio.file.Files.writeString(good, """{"抗议": "protest"}""")
      val parsed = Args.parseFor("lens", List("--from", "resp.json", "--html", "out.html", "--gloss", good.toString))
      assertEquals(LensCommand.gloss(parsed).get("抗议"), Some("protest"))
      for content <- Seq("[]", "{\"word\": 1}", "not json") do
        val bad = folder.resolve("bad.json")
        java.nio.file.Files.writeString(bad, content)
        val said = refusal("lens", "--model", "absent", "--prompt", "p", "--html", folder.resolve("out.html").toString, "--gloss", bad.toString)
        assert(said.startsWith(s"--gloss: $bad must be a JSON object that maps each word to its meaning in English"), said)
      assertEquals(refusal("lens", "--model", "absent", "--prompt", "p", "--gloss", good.toString), "--gloss requires --html FILE.")
    finally
      java.nio.file.Files.deleteIfExists(folder.resolve("gloss.json")): Unit
      java.nio.file.Files.deleteIfExists(folder.resolve("bad.json")): Unit
      java.nio.file.Files.deleteIfExists(folder.resolve("out.html")): Unit
      java.nio.file.Files.deleteIfExists(folder): Unit

  test("the lens command keeps the entry that takes an engine and its options"):
    val method = LensCommand.getClass.getMethod("run", classOf[Engine], classOf[Args])
    assertEquals(method.getParameterCount, 2)

  test("serve takes port 0 for a free one, while stats needs a port to connect to"):
    for value <- Seq("70000", "-1") do
      assertEquals(refusal("serve", "--model", "absent", "--port", value), s"--port must be 0 to 65535, and $value was given")
    assertEquals(refusal("stats", "--port", "0"), "--port must be 1 to 65535, and 0 was given")
    // Port 0 is accepted and goes on to the model, which is absent here.
    assertEquals(refusal("serve", "--model", "absent", "--port", "0"),
      "error: 'absent' is neither a file nor a model in a local store: scallama pull absent fetches it")

  test("a server that cannot listen names the host and port and keeps the cause"):
    val nonlocal = refusal("serve", "--model", "absent", "--host", "203.0.113.1", "--port", "8099")
    assert(nonlocal.startsWith("cannot listen on 203.0.113.1 port 8099: "), nonlocal)
    assert(nonlocal.contains("Cannot assign requested address"), nonlocal)
    assert(!nonlocal.contains("already in use"), nonlocal)
    val unnamed = refusal("serve", "--model", "absent", "--host", "no-such-host.invalid", "--port", "8099")
    assert(unnamed.startsWith("there is no address for 'no-such-host.invalid'"), unnamed)

  test("a URL of the figures put an IPv6 address in brackets"):
    // A listener of this test's own, on ::1: not a port that 8099 happened to leave quiet.
    val listener = java.net.ServerSocket(0, 1, java.net.InetAddress.getByName("::1"))
    val port     = listener.getLocalPort
    val answer = Thread(() =>
      try
        val socket = listener.accept()
        try
          val out = socket.getOutputStream
          out.write("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n".getBytes(java.nio.charset.StandardCharsets.US_ASCII))
          out.flush(): Unit
        finally socket.close(): Unit
      catch case _: java.io.IOException => ()
    )
    answer.setDaemon(true)
    try
      answer.start()
      val said = refusal("stats", "--host", "::1", "--port", port.toString)
      assert(said.contains(s"http://[::1]:$port/stats"), said)
    finally
      listener.close(): Unit
      answer.join(20000): Unit

  test("a sound file that cannot be written is found before the model is opened"):
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", "/no-such-folder/x.wav"),
      "--speak: there is no folder /no-such-folder to write /no-such-folder/x.wav into")
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--read-out", "/no-such-folder/y.wav"),
      "--read-out: there is no folder /no-such-folder to write /no-such-folder/y.wav into")

  test("a writable device or pipe is a destination, while a folder is not"):
    val missing = "error: 'absent' is neither a file nor a model in a local store: scallama pull absent fetches it"
    assume(java.nio.file.Files.isWritable(java.nio.file.Path.of("/dev/null")), "/dev/null is not writable here")
    assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", "/dev/null"), missing)
    val dir  = java.nio.file.Files.createTempDirectory("scallama-pipe")
    val fifo = dir.resolve("sound.wav")
    val made = scala.util.Try(ProcessBuilder("mkfifo", fifo.toString).start())
    try
      assume(made.toOption.exists(process => process.waitFor(20, java.util.concurrent.TimeUnit.SECONDS) && process.exitValue() == 0), "mkfifo is unavailable")
      assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", fifo.toString), missing)
      assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", dir.toString),
        s"--speak: $dir is a folder, not a file")
    finally
      java.nio.file.Files.deleteIfExists(fifo): Unit
      java.nio.file.Files.deleteIfExists(dir): Unit

  test("the destination is checked where the writer will put it, through a symbolic link and .."):
    val root   = java.nio.file.Files.createTempDirectory("scallama-link")
    val locked = java.nio.file.Files.createDirectories(root.resolve("locked"))
    val place  = java.nio.file.Files.createDirectories(locked.resolve("place"))
    val link   = root.resolve("link")
    val linked = scala.util.Try(java.nio.file.Files.createSymbolicLink(link, place)).isSuccess
    try
      assume(linked, "symbolic links are unavailable here")
      java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("r-xr-xr-x"))
      assume(!java.nio.file.Files.isWritable(locked), "this user writes everywhere")
      val path = link.resolve("..").resolve("sound.wav")
      val said = refusal("generate", "--model", "absent", "--prompt", "p", "--speak", path.toString)
      assert(said.contains("no permission") && said.contains(path.toString), said)
    finally
      java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x")): Unit
      java.nio.file.Files.deleteIfExists(link): Unit
      java.nio.file.Files.deleteIfExists(place): Unit
      java.nio.file.Files.deleteIfExists(locked): Unit
      java.nio.file.Files.deleteIfExists(root): Unit

  test("a chain of two symbolic links through a read-only folder to a new file in a writable one is left to the write"):
    val missing = "error: 'absent' is neither a file nor a model in a local store: scallama pull absent fetches it"
    val root    = java.nio.file.Files.createTempDirectory("scallama-link-chain")
    val locked  = java.nio.file.Files.createDirectories(root.resolve("locked"))
    val open    = java.nio.file.Files.createDirectories(root.resolve("open"))
    val first   = root.resolve("sound.wav")
    val second  = locked.resolve("sound.wav")
    val target  = open.resolve("sound.wav")
    val back    = root.resolve("back.wav")
    val made    = scala.util.Try {
      java.nio.file.Files.createSymbolicLink(first, second): Unit
      java.nio.file.Files.createSymbolicLink(second, target): Unit
      java.nio.file.Files.createSymbolicLink(back, locked.resolve("other.wav")): Unit
    }.isSuccess
    try
      assume(made, "symbolic links are unavailable here")
      java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("r-xr-xr-x"))
      assume(!java.nio.file.Files.isWritable(locked), "this user writes everywhere")
      // The write follows the chain and makes the target, as it did on main; checking one link
      // here would stop at the second link and take the read-only folder for the destination's.
      assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", first.toString), missing)
      assert(!java.nio.file.Files.exists(target), "the check made the target")
      // A link whose target is in a read-only folder is left to the write too, which reports it.
      assertEquals(refusal("generate", "--model", "absent", "--prompt", "p", "--speak", back.toString), missing)
    finally
      java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x")): Unit
      java.nio.file.Files.deleteIfExists(first): Unit
      java.nio.file.Files.deleteIfExists(second): Unit
      java.nio.file.Files.deleteIfExists(back): Unit
      java.nio.file.Files.deleteIfExists(open): Unit
      java.nio.file.Files.deleteIfExists(locked): Unit
      java.nio.file.Files.deleteIfExists(root): Unit

  test("a file this user may not read says so, not its bare path or invalid JSON"):
    val dir    = java.nio.file.Files.createTempDirectory("scallama-permission")
    val file   = java.nio.file.Files.writeString(dir.resolve("secret.gguf"), "x")
    val locked = java.nio.file.Files.createDirectories(dir.resolve("locked"))
    val media  = java.nio.file.Files.writeString(locked.resolve("secret.png"), "x")
    val request = java.nio.file.Files.writeString(locked.resolve("secret.json"), "x")
    java.nio.file.Files.setPosixFilePermissions(file, java.nio.file.attribute.PosixFilePermissions.fromString("---------"))
    java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("---------"))
    try
      assume(!java.nio.file.Files.isReadable(file), "this user reads every file")
      val checkpoint = refusal("inspect", "--model", file.toString)
      assert(checkpoint.contains("no permission") && checkpoint.contains(file.toString), checkpoint)
      val unreadable = refusal("decide", "--model", "absent", "--request", request.toString)
      assert(unreadable.contains("no permission") && unreadable.contains(request.toString), unreadable)
      assert(!unreadable.contains("not valid JSON"), unreadable)
      // A path behind a folder this user cannot search is not a missing file.
      for option <- Seq("--image", "--projector") do
        val said = refusal("generate", "--model", "absent", "--prompt", "p", option, media.toString)
        assert(said.contains("no permission") && said.contains(media.toString), said)
    finally
      java.nio.file.Files.setPosixFilePermissions(file, java.nio.file.attribute.PosixFilePermissions.fromString("rw-r--r--")): Unit
      java.nio.file.Files.setPosixFilePermissions(locked, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x")): Unit
      java.nio.file.Files.deleteIfExists(media): Unit
      java.nio.file.Files.deleteIfExists(request): Unit
      java.nio.file.Files.deleteIfExists(locked): Unit
      java.nio.file.Files.deleteIfExists(file): Unit
      java.nio.file.Files.deleteIfExists(dir): Unit

  test("the installer's usage ends before its shell settings"):
    val root = java.nio.file.Path.of("").toAbsolutePath
    val process = ProcessBuilder("bash", root.resolve("install.sh").toString, "--help").directory(root.toFile).redirectErrorStream(true).start()
    assertWaited(process.waitFor(20, java.util.concurrent.TimeUnit.SECONDS), "install.sh --help")
    val output = new String(process.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8)
    assertEquals(process.exitValue(), 2, output)
    assert(output.contains("./install.sh --uninstall"), output)
    assert(!output.contains("set -euo pipefail"), output)

  private val launcher = FunFixture[java.nio.file.Path](
    _ => java.nio.file.Files.createTempDirectory("scallama-launcher"),
    dir => scala.util.Using.resource(java.nio.file.Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(java.nio.file.Files.delete(_))),
  )

  launcher.test("the launcher records a chat but not a run with a prompt"): dir =>
    val root = java.nio.file.Path.of("").toAbsolutePath
    java.nio.file.Files.createDirectories(dir.resolve("bin"))
    java.nio.file.Files.createDirectories(dir.resolve("lib"))
    java.nio.file.Files.createDirectories(dir.resolve("jdk/bin"))
    java.nio.file.Files.copy(root.resolve("bin/scallama"), dir.resolve("bin/scallama"))
    java.nio.file.Files.createFile(dir.resolve("lib/scallama_3-test.jar"))
    java.nio.file.Files.writeString(dir.resolve("jdk/release"), "JAVA_VERSION=\"25.0.1\"\n")
    val javaExe = dir.resolve("jdk/bin/java")
    java.nio.file.Files.writeString(javaExe, "#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> \"$SCALLAMA_TEST_JAVA_LOG\"\nexit 0\n")
    java.nio.file.Files.setPosixFilePermissions(javaExe, java.nio.file.attribute.PosixFilePermissions.fromString("rwxr-xr-x"))
    val log = dir.resolve("java.log")
    def launched(arguments: String*): String =
      java.nio.file.Files.writeString(log, "")
      val builder = ProcessBuilder((Seq("bash", dir.resolve("bin/scallama").toString) ++ arguments)*).directory(root.toFile).redirectErrorStream(true)
      builder.environment().put("JAVA_HOME", dir.resolve("jdk").toString)
      builder.environment().put("SCALLAMA_CACHE_DIR", dir.resolve("cache").toString)
      builder.environment().put("SCALLAMA_TEST_JAVA_LOG", log.toString)
      val process = builder.start()
      assertWaited(process.waitFor(20, java.util.concurrent.TimeUnit.SECONDS), arguments.mkString(" "))
      val output = new String(process.getInputStream.readAllBytes(), java.nio.charset.StandardCharsets.UTF_8)
      assertEquals(process.exitValue(), 0, output)
      java.nio.file.Files.readString(log)
    assert(launched("run", "M").contains("-XX:AOTMode=record"))
    for arguments <- Seq(Seq("run", "M", "--prompt", "P"), Seq("run", "M", "--think", "--prompt=P"), Seq("run", "M", "P")) do
      val calls = launched(arguments*)
      assert(!calls.contains("-XX:AOTMode=record"), s"$arguments: $calls")

  test("run routes explicit and positional prompts without reinterpreting the prompt as an option"):
    for words <- Seq(List("--", "--help"), List("--prompt=--help")) do
      val invocation = CommandLine.run("m", words)
      assertEquals(invocation.command, "generate")
      assertEquals(invocation.options.required(CliOption.Prompt), "--help")
    assertEquals(CommandLine.run("m", List("--model", "other")).options.required(CliOption.Model), "other")
    assert(intercept[UsageError](CommandLine.run("m", List("p", "--prompt=q"))).message.contains("given twice"))
    assert(refusal("run", "absent", "one", "--prompt", "two").contains("given twice"))

  test("an option bypassed by another mode is refused with the reason"):
    for (command, words, contains) <- Seq(
      ("lens", "--raw --think", "--think requires a chat prompt"),
      ("lens", "--prompt=p --steer=Japan@18-25=0.02", "--steer requires --lens FILE"),
      ("generate", "--raw --image=missing", "--image requires a chat prompt"),
      ("generate", "--voice=male", "--voice requires --read-out"),
      ("generate", "--speak=file.wav --language=de", "--language requires --read-out"),
      ("generate", "--video-parts", "--video-parts requires --video"),
      ("generate", "--video-parts --video=missing --seed=1", "--seed does not apply with --video-parts"),
      ("generate", "--top=10", "--top requires --logprobs"),
      ("generate", "--logprobs --top-k=1", "--top-k does not apply with --logprobs"),
      ("generate", "--logprobs --min-p=0.5", "--min-p does not apply with --logprobs"),
      ("generate", "--logprobs --read-out=file.wav", "--logprobs cannot be combined with --read-out"),
      ("generate", "--read-out=file.wav --max-tokens=1", "--max-tokens does not apply with --read-out"),
      ("embed", "--backend=cpu --gpu=0", "--gpu requires --backend cuda"),
      ("bench", "--draft-length=2", "--draft-length requires an active draft model"),
      ("generate", "--backend=cpu --draft-length=2", "--draft-length requires an active draft model"),
    ) do
      val message = intercept[UsageError](Args.parseFor(command, words.split(" ").toList)).message
      assert(message.contains(contains), message)

  test("embed, decide and lens reject speculative decoder options before loading"):
    for (command, input) <- Seq("embed" -> "--prompt=p", "decide" -> "--request=request.json", "lens" -> "--prompt=p") do
      val arguments = List("--model=target.gguf", input)
      Args.parseFor(command, arguments): Unit
      for decoder <- Seq("--draft=draft.gguf", "--draft=on", "--assistant=auto") do
        intercept[UsageError](Args.parseFor(command, arguments :+ decoder)): Unit

  test("one option says what drafts, and its earlier name means the same"):
    def options(words: String*) = EngineArgs(Args.parseFor("serve", "--model=target.gguf" :: words.toList), EngineOptions.DefaultServerSlots, speculating = true)
    def asked(words: String*) =
      val o = options(words*)
      (o.draftModel, o.assistantModel, o.assistantAsComes, o.parallel)
    assertEquals(asked(), (None, None, true, EngineOptions.DefaultServerSlots))
    assertEquals(asked("--draft=off"), (None, None, false, EngineOptions.DefaultServerSlots))
    assertEquals(asked("--draft=on"), (None, Some("auto"), false, 1))
    assertEquals(asked("--draft=nosuch-model:1b"), (Some("nosuch-model:1b"), None, false, 1))
    assertEquals(asked("--assistant=off"), asked("--draft=off"))
    assertEquals(asked("--assistant=auto"), asked("--draft=on"))
    assertEquals(asked("--assistant=helper.gguf"), (None, Some("helper.gguf"), false, 1))
    assert(intercept[UsageError](asked("--assistant=off", "--draft=on")).message.contains("earlier name"))

  test("--draft sees that a file is a Gemma 4 assistant"):
    MadeUpGguf.withFile(Seq("general.architecture" -> MadeUpGguf.Meta.Str("gemma4-assistant")), Nil) { gguf =>
      val file = gguf.path
      assertEquals(DraftChoice.of(Args.parseFor("serve", List("--model=target.gguf", s"--draft=$file"))), DraftChoice.Assistant(file.toString))
    }

  test("generate rejects explicit speculative decoders in incompatible modes before loading"):
    val arguments = List("--model=target.gguf", "--prompt=p")
    for mode <- Seq("--image=photo.png", "--audio=clip.wav", "--video=clip.mp4", "--speak=out.wav", "--read-out=out.wav", "--logprobs") do
      Args.parseFor("generate", arguments :+ mode): Unit
      intercept[UsageError](Args.parseFor("generate", arguments ++ List(mode, "--draft=draft.gguf"))): Unit
    for on <- Seq("--draft=on", "--assistant=auto") do
      intercept[UsageError](Args.parseFor("generate", arguments ++ List("--logprobs", on))): Unit
    for mode <- Seq("--image=photo.png", "--logprobs") do Args.parseFor("generate", arguments ++ List(mode, "--draft=off")): Unit
