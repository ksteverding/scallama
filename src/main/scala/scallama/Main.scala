package scallama

import scallama.gguf.GgufFile
import scallama.model.ModelStore
import scallama.sampling.{SamplingParams, SamplingRange}
import scallama.server.OpenAiServer
import scallama.tokenizer.{Media, Message, Role, Tokenizer}
import scala.io.Source
import scala.util.{Try, Using}
import scala.util.control.NonFatal

object Main:
  /** The likeliest first tokens `--logprobs` prints where `--top` does not say how many. */
  private[scallama] val TopTokens = 10

  /** A TCP port is an unsigned 16-bit number. */
  private[scallama] inline val MaxPort = 65535

  def main(args: Array[String]): Unit = HeapRestart.atBoundary(VectorModule.atBoundary(body(args)))

  private def body(args: Array[String]): Unit =
    try
      args.toList match
        case ("help" | "--help" | "-h") :: rest =>
          val requested = rest.filterNot(word => word == "--help" || word == "-h")
          CommandLine.withoutOptions("help", requested)
          requested match
            case "all" :: _ => print(Help.all)
            case _          => print(Help.short)
        case _ :: ("--help" | "-h") :: Nil => print(Help.all)
        case command :: _ if !CommandLine.Commands.contains(command) && command != "--version" => fail(Messages.unknownCommand(command))
        case command :: rest if Help.asked(command, rest) => print(Help.all)
        case ("version" | "--version") :: rest =>
          CommandLine.withoutOptions("version", rest)
          println(version)
        case "run" :: model :: rest if !model.startsWith("--") =>
          val invocation = CommandLine.run(model, rest)
          dispatch(invocation.command, invocation.options)
        case "pull" :: rest =>
          CommandLine.withoutOptions("pull", rest)
          scallama.pull.PullCommand.run(rest, agent)
        case "run" :: _ => fail("usage: scallama run MODEL [\"PROMPT\"] [options]: a conversation with MODEL, or its answer to PROMPT")
        case command :: rest => dispatch(command, Args.parseFor(command, rest))
        case Nil => fail(Help.short.stripLineEnd)
    catch
      case e: VectorModule.Requirement         => throw e
      case e: VectorModule.CpuServer           => throw e
      case e: HeapRestart.Requirement          => throw e
      case e: UsageError                       => fail(e.getMessage)
      case e: OutOfMemoryError                 => fail(Messages.outOfMemory(e, Runtime.getRuntime.maxMemory))
      case e: java.nio.file.NoSuchFileException => fail(Messages.missingFile(Option(e.getFile).getOrElse(e.getMessage)))
      case e: java.nio.file.AccessDeniedException => fail(Messages.notPermitted(Option(e.getFile).getOrElse(e.getMessage)))
      case NonFatal(e)                         => fail(s"error: ${Messages.text(e)}")

  private def dispatch(command: String, opts: Args): Unit = command match
    case "serve"    => serve(opts)
    case "generate" => generate(opts)
    case "chat"     => chat(opts)
    case "tokenize" => tokenize(opts)
    case "embed"    => embed(opts)
    case "decide"   => decide(opts)
    case "inspect"  => inspect(opts)
    case "lens"     =>
      val ask    = LensCommand.ask(opts)
      val prompt = LensCommand.prompt(opts)
      Using.resource(loadEngine(opts))(engine => LensCommand.run(engine, LensCommand.withDefaultEffort(prompt, engine), ask, opts.flag(CliOption.Json)))
    case "bench"    => reported(EngineArgs.bench(opts))(Bench.run(opts.required(CliOption.Model), _, workload = EngineArgs.benchWorkload(opts)))
    case "tune" if opts.flag(CliOption.PagedAttentionAt) =>
      val options = tuneOptions(opts, defaultParallel = EngineOptions.DefaultServerSlots)
      reported(options)(TunePaged.run(opts.required(CliOption.Model), _, opts.int(CliOption.PagedAttentionAt, 0)))
    case "tune" =>
      val options = tuneOptions(opts, defaultParallel = EngineArgs.DefaultParallel)
      reported(options)(Tune.run(opts.required(CliOption.Model), _))
    case "stats"    => stats(opts)
    case "list"     => ListCommand.run(opts.flag(CliOption.Json))
    case _          => fail(Messages.unknownCommand(command))

  /** What the build wrote down: the version, and the commit where it was built from one. */
  private def built: Option[String] =
    Try(Using.resource(Source.fromResource("scallama/version.txt", Main.getClass.getClassLoader))(_.mkString.trim)).toOption

  private def version: String = built.fold("scallama, version unknown")(written => s"scallama $written")

  /** What a request to a registry says of its sender: the program and its version, and nothing
    * of the user or the machine.
    */
  private def agent: String = s"scallama/${built.flatMap(_.split(' ').headOption).getOrElse("unknown")}"

  private def fail(message: String): Nothing =
    Console.err.println(message)
    sys.exit(2)

  private def openFile(opts: Args): GgufFile =
    GgufFile.open(ModelStore.resolve(opts.required(CliOption.Model)).fold(msg => throw UsageError(msg), identity))

  /** Calls `use` with options under which a long start reports its progress (`StartReport`). */
  private def reported[A](options: EngineOptions)(use: EngineOptions => A): A =
    Using.resource(StartReport.onErrorStream()) { report =>
      // An interrupt during a load ends the line that is drawn, as the end of the load does.
      val atExit = Thread(() => report.close())
      Runtime.getRuntime.addShutdownHook(atExit)
      try use(options.copy(preparing = report))
      finally Try(Runtime.getRuntime.removeShutdownHook(atExit)): Unit
    }

  /** @param speculating whether the command writes text for someone who waits for it. Then the
    *                    engine takes the assistant that comes with a model by itself, and says once
    *                    of a model without one that a small model could draft for it
    * @param telling     whether a user reads what is said. Then the engine says once what it does
    *                    not know about the model (`Support.notes`)
    */
  private def loadEngine(opts: Args, defaultParallel: Int = EngineArgs.DefaultParallel, speculating: Boolean = false, telling: Boolean = false, serving: Boolean = false): Engine =
    // A server parks the conversations whose slots are taken, in host memory of the engine's
    // choice. The variable sets another size, for tests and comparisons. A value that is not a
    // whole number of MiB at or above 0 is reported and ignored.
    val asked   = Option.when(serving)(sys.env.get(Messages.ParkedVariable)).flatten
    val parked  = asked.flatMap(value => Messages.parkedBytes(value).fold(said => { Console.err.println(said); None }, Some(_)))
    val options = EngineArgs(opts, defaultParallel, speculating = speculating).copy(parkedBytes = Option.when(serving)(parked).getOrElse(Some(0L)))
    val engine  = reported(options)(Engine.load(opts.required(CliOption.Model), _))
    if telling then Support.notes(engine, chosen = opts.flag(CliOption.Assistant) || opts.flag(CliOption.Draft)).foreach(Console.err.println)
    if engine.supportsImages || engine.supportsAudio then scallama.video.Ffmpeg.notice.foreach(Console.err.println)
    // Every command that writes text says when a copy lacks its assistant layer, for one request
    // or several (a Gemma 4 assistant drafts for them together). It says this in place of the
    // hint of a draft model, which it makes pointless.
    val missing = if speculating then DraftHint.missingAssistant(engine.modelName, options, engine.prefixSharing, engine.speculating) else None
    missing.foreach(Console.err.println)
    val split = engine.denseSaid
    if speculating && (defaultParallel == 1 || (split.nonEmpty && options.parallel == 1)) && missing.isEmpty then
      DraftHint.line(engine, options).foreach(Console.err.println)
    Option.when(opts.flag(CliOption.Context))(opts.int(CliOption.Context, 0)).flatMap(Messages.contextLowered(_, engine.contextSize)).foreach(Console.err.println)
    if !opts.flag(CliOption.Context) then
      engine.config.longRope.filter(_ => engine.contextSize < engine.config.trainedContext).foreach(_ => Console.err.println(Messages.shortRange(engine.modelName, engine.contextSize, engine.config.trainedContext)))
    engine.kvCacheSaid.foreach(Console.err.println)
    split.foreach(Console.err.println)
    engine.expertsSaid.foreach(Console.err.println)
    engine.assistantLeftOut.foreach { why =>
      val notice = options.draftModel.fold("The assistant that comes with the model is not used: ")(name => s"Named draft $name is not used because ")
      Console.err.println(s"$notice${why.stripSuffix(".")}.")
    }
    if engine.stableBatchingUnmet.nonEmpty then
      Console.err.println(s"Stable batching is unavailable with ${engine.stableBatchingUnmet.mkString(", ")}.")
    Messages.sharingSaid(engine).foreach(Console.err.println)
    engine.parkedIn.map(Messages.parkedSaid).foreach(Console.err.println)
    engine

  /** Whether the engine took the assistant that comes with its model. The engine's first line
    * says so.
    */
  private def assisted(engine: Engine, opts: Args): Boolean = !opts.flag(CliOption.Assistant) && engine.draftsAsComes

  /** Options for tune: the CPU backend is refused before a model is loaded. */
  private[scallama] def tuneOptions(opts: Args, defaultParallel: Int): EngineOptions =
    val options = EngineArgs(opts, defaultParallel = defaultParallel, chosen = false)
    if options.device == Device.Cpu then throw UsageError(Tune.CpuRefusal)
    options

  private def sampling(opts: Args): SamplingParams =
    val defaults    = SamplingParams()
    // Read as the caller wrote them, before they are narrowed to the float and integer that the
    // sampler keeps. A value that rounds to 0 or to 1 is not the value that was asked for.
    val temperature = opts.double(CliOption.Temp, defaults.temperature.toDouble)
    val topK        = opts.double(CliOption.TopK, defaults.topK.toDouble)
    val topP        = opts.double(CliOption.TopP, defaults.topP.toDouble)
    val minP        = opts.double(CliOption.MinP, defaults.minP.toDouble)
    SamplingRange.of(temperature, topK, topP, minP).foreach { range =>
      val (option, shown) = range match
        case SamplingRange.Temperature => (CliOption.Temp, opts.get(CliOption.Temp).getOrElse(temperature.toString))
        case SamplingRange.TopK        => (CliOption.TopK, opts.get(CliOption.TopK).getOrElse(topK.toString))
        case SamplingRange.TopP        => (CliOption.TopP, opts.get(CliOption.TopP).getOrElse(topP.toString))
        case SamplingRange.MinP        => (CliOption.MinP, opts.get(CliOption.MinP).getOrElse(minP.toString))
      throw UsageError(range.refused(option.flag, shown))
    }
    SamplingParams(
      temperature = temperature.toFloat,
      topK = topK.toInt,
      topP = topP.toFloat,
      seed = opts.long(CliOption.Seed),
      minP = minP.toFloat,
    )

  private def figuresOf(engine: Engine, r: CompletionResult): String =
    f"[${engine.backendName}] prompt ${r.promptTokens} tokens (${r.cachedTokens} cached) in ${r.promptMillis}%.0f ms | " +
      f"${r.completionTokens} tokens, ${r.tokensPerSecond}%.1f tokens/s" +
      (if r.draftedTokens > 0 then f" | drafts accepted ${r.acceptedDraftTokens}/${r.draftedTokens}" else "")

  private def printPiece(text: String): Unit =
    print(text)
    Console.out.flush()

  private def stats(opts: Args): Unit =
    // The interval and the port are checked before anything is fetched, so a wrong one sends no request.
    val watch  = Option.when(opts.flag(CliOption.Watch))(opts.int(CliOption.Watch, 1, least = 1))
    val host   = opts.get(CliOption.Host).getOrElse("127.0.0.1")
    val port   = opts.int(CliOption.Port, EngineOptions.DefaultPort, least = 1, most = MaxPort)
    val url    = Messages.httpUrl(host, port, "/stats")
    val client = java.net.http.HttpClient.newHttpClient()
    def fetch(): String =
      val request = java.net.http.HttpRequest.newBuilder(java.net.URI.create(url)).timeout(java.time.Duration.ofSeconds(10)).build()
      val response =
        try client.send(request, java.net.http.HttpResponse.BodyHandlers.ofString())
        catch case _: java.io.IOException => throw UsageError(s"no server answered at $url; pass --host and --port if it listens elsewhere")
      if response.statusCode != 200 then throw UsageError(s"$url answered ${response.statusCode}")
      if opts.flag(CliOption.Json) then response.body else scallama.server.MetricsReport.text(ujson.read(response.body))
    watch match
      case None => println(fetch())
      case Some(seconds) =>
        Iterator.continually(fetch()).foreach { view =>
          print("\u001b[H\u001b[2J") // back to the top of a cleared screen
          println(view)
          Thread.sleep(seconds * 1000L)
        }

  private def inspect(opts: Args): Unit =
    Using.resource(openFile(opts)) { gguf =>
      println(s"${gguf.path}\nGGUF v${gguf.version}, ${gguf.metadata.size} metadata entries, ${gguf.storedTensors.size} tensors")
      gguf.metadata.foreach((k, v) => println(s"  $k = ${v.render}"))
      println("tensors by type: " + gguf.storedTensors.values.groupMapReduce(_.tpe)(_ => 1)(_ + _).mkString(", "))
      gguf.storedTensors.values.foreach(t => println(s"  $t"))
    }

  private def tokenize(opts: Args): Unit =
    val prompt = opts.required(CliOption.Prompt) // asked for before the model is opened
    Using.resource(openFile(opts)) { gguf =>
      val tok = Tokenizer.fromGguf(gguf)
      val ids = tok.encode(prompt)
      println(ids.mkString("[", ", ", "]"))
      println(ids.map(i => tok.decode(Seq(i))).mkString("|"))
    }

  private def embed(opts: Args): Unit =
    val text = opts.required(CliOption.Prompt) // asked for before the model is loaded
    Using.resource(loadEngine(opts)) { engine =>
      engine.embed(text) match
        case Right(embedding) => println(embedding.vector.mkString("[", ", ", "]"))
        case Left(rejection)  => throw UsageError(rejection.message)
    }

  /** The request is a file as `POST /v1/systemone` takes it: a state and questions. */
  private def decide(opts: Args): Unit =
    val path = opts.required(CliOption.Request)
    val request = readDecision(path).fold(msg => throw UsageError(msg), identity)
    Using.resource(loadEngine(opts)) { engine =>
      engine.decide(request) match
        case Right(decided) =>
          println(ujson.write(ujson.Obj.from(decided.answers.map((id, answer) => id -> answer.toJson)), indent = 2))
          Console.err.println(s"[${engine.backendName}] ${decided.tokens} tokens read")
        case Left(rejection) => throw UsageError(rejection.message)
    }

  private def readDecision(path: String): Either[String, scallama.decision.DecisionRequest] =
    Try(java.nio.file.Files.readAllBytes(java.nio.file.Path.of(path))).toEither.left.map {
      case _: java.nio.file.NoSuchFileException   => Messages.missingFile(path)
      // A file that may not be read is reported as that, not as wrong JSON.
      case _: java.nio.file.AccessDeniedException => Messages.notPermitted(path)
      case error                                  => s"--request: $path: ${Messages.text(error)}"
    }.flatMap(bytes => scallama.server.RequestParser.document(bytes).left.map(e => s"--request: $path: ${e.message}"))
      .flatMap(scallama.decision.DecisionRequest.parse)

  /** Writes what was spoken to a WAV file and prints how long it is. */
  private def saved(engine: Engine, said: Spoken, path: String, maxSteps: Int = EngineLimits.MostSpeech): Unit =
    java.nio.file.Files.write(java.nio.file.Path.of(path), scallama.audio.Waveform.encode(said.samples, said.rate))
    Console.err.println(f"[${engine.backendName}] prompt ${said.promptTokens} tokens | ${said.seconds}%.1f s of speech in ${said.steps} steps -> $path")
    (if said.finish == FinishReason.Length && maxSteps == EngineLimits.MostSpeech then Some(s"The answer was cut at $maxSteps steps, the most a spoken answer has.")
     else Messages.cut(said.finish, maxSteps, said.promptTokens + said.steps, engine.slotContext, engine.config.trainedContext)).foreach(Console.err.println)

  /** A sound file that `--speak` or `--read-out` writes. Its folder must exist to receive the
    * file, and this is checked before the model is loaded. The file itself is neither made nor
    * emptied here. A plain path is checked where it is. A destination that is a symbolic link is
    * left to the write, which follows the whole chain to where the bytes go, as it does without
    * this check.
    */
  private def writableDestination(opts: Args, option: CliOption): Unit =
    opts.get(option).foreach { path =>
      val file = java.nio.file.Path.of(path)
      if !java.nio.file.Files.isSymbolicLink(file) then
        val folder = Option(file.getParent).getOrElse(java.nio.file.Path.of("."))
        if java.nio.file.Files.exists(file) then
          if java.nio.file.Files.isDirectory(file) then throw UsageError(s"${option.flag}: $path is a folder, not a file")
          else if !java.nio.file.Files.isWritable(file) then throw UsageError(Messages.notPermitted(path))
        else if !java.nio.file.Files.exists(folder) then throw UsageError(s"${option.flag}: there is no folder $folder to write $path into")
        else if !java.nio.file.Files.isDirectory(folder) then throw UsageError(s"${option.flag}: $folder is not a folder, so nothing can be written into it")
        else if !java.nio.file.Files.isWritable(folder) then throw UsageError(Messages.notPermitted(path))
    }

  /** A file that `generate` reads before the model is loaded. A file that is gone is told apart
    * from one that this user may not look at.
    */
  private def readableMedia(path: String): Unit =
    val regular =
      try java.nio.file.Files.readAttributes(java.nio.file.Path.of(path), classOf[java.nio.file.attribute.BasicFileAttributes]).isRegularFile
      catch
        case _: java.nio.file.AccessDeniedException => throw UsageError(Messages.notPermitted(path))
        case _: java.nio.file.NoSuchFileException   => false
        case _: java.io.IOException                 => false
    if !regular then throw UsageError(Messages.missingFile(path))

  private def generate(opts: Args): Unit =
    // A file that is not there is found before the model is loaded.
    Seq(CliOption.Image, CliOption.Audio, CliOption.Video, CliOption.Projector).flatMap(opts.get).foreach(readableMedia)
    // So is a sound file that cannot be written, without making or emptying it.
    Seq(CliOption.Speak, CliOption.ReadOut).foreach(writableDestination(opts, _))
    opts.required(CliOption.Prompt): Unit // and a prompt that is missing
    val top = Option.unless(opts.text(CliOption.Top).contains("all"))(opts.int(CliOption.Top, TopTokens, least = 1))
    val params = sampling(opts) // sampling and the token limit are read before the model is loaded
    val most   = if opts.get(CliOption.Speak).isDefined then Math.min(opts.int(CliOption.MaxTokens, EngineLimits.MostSpeech, least = 1), EngineLimits.MostSpeech)
                 else opts.int(CliOption.MaxTokens, Int.MaxValue, least = 1)
    // Text for a person: not an image, a sound or a voice, which speculative decoding does not take.
    val plain = CommandLine.plainGeneration(opts)
    Using.resource(loadEngine(opts, speculating = plain, telling = !opts.flag(CliOption.Json))) { engine =>
      /** Reads the prompt out loud into a sound file. */
      def readOut(path: String) =
        engine.readOut(opts.required(CliOption.Prompt), opts.get(CliOption.Voice).getOrElse("female"), opts.get(CliOption.Language).getOrElse("en"), params)().map(saved(engine, _, path))
      val prompt =
        if opts.flag(CliOption.Raw) then Prompt.Raw(opts.required(CliOption.Prompt))
        else
          def file(option: CliOption) = opts.get(option).map(path => java.nio.file.Files.readAllBytes(java.nio.file.Path.of(path)))
          val media = file(CliOption.Image).map(Media.Image(_)).toSeq ++ file(CliOption.Video).map(Media.Video(_)) ++ file(CliOption.Audio).map(Media.Audio(_))
          Prompt.Chat(
            opts.text(CliOption.System).map(text => Message(Role.System, Message.plain(text))).toSeq :+
              Message(Role.User, Message.MediaMark * media.length + Message.plain(opts.required(CliOption.Prompt)), media = media),
            thinking = opts.flag(CliOption.Think),
            reasoningEffort = opts.reasoningEffort.orElse(engine.template.flatMap(_.defaultEffort)),
          )
      val outcome =
        if opts.flag(CliOption.Logprobs) then
          engine.nextTokenLogProbs(prompt, top.getOrElse(engine.config.vocabSize)).map { rows =>
            if top.isEmpty && opts.flag(CliOption.Json) then println(ujson.Arr.from(rows.sortBy(_._1).map(_._2)).render())
            else rows.foreach { (id, logProb) =>
              println(f"$id%7d  $logProb%9.4f  ${engine.tokenizer.decode(Seq(id)).replace("\n", "\\n")}")
            }
          }
        else if opts.get(CliOption.ReadOut).isDefined then readOut(opts.required(CliOption.ReadOut))
        else if opts.flag(CliOption.VideoParts) then
          val video = java.nio.file.Files.readAllBytes(java.nio.file.Path.of(opts.required(CliOption.Video)))
          engine.watch(video, opts.required(CliOption.Prompt))((i, note) => Console.err.println(s"part $i: ${note.text}")).map { watched =>
            println(watched.answer)
            watched.found.foreach(found => Console.err.println(s"looked again: $found"))
            Console.err.println(s"[${engine.backendName}] ${watched.notes.length} parts, looked again at ${watched.looked.mkString(", ")}")
            watched.finish match
              case FinishReason.Length  => Console.err.println(s"The video answer was cut at ${Watching.LongestAnswer} tokens.")
              case FinishReason.Context => Console.err.println("The video answer was cut because it ran out of context.")
              case FinishReason.Stop    => ()
          }
        else if opts.get(CliOption.Speak).isDefined then
          // A spoken answer has 2,000 steps at most in the engine, words and frames of speech together.
          engine.completeAloud(CompletionRequest(prompt, params, most))(printPiece).map { said =>
            println()
            saved(engine, said, opts.required(CliOption.Speak), most)
          }
        else
          // No limit unless one is given, as in a conversation and over HTTP: the model's end or
          // a full context ends it.
          Chat.complete(engine, CompletionRequest(prompt, params, most), opts.flag(CliOption.Think))(printPiece).map { result =>
            println()
            Console.err.println(figuresOf(engine, result) + (if assisted(engine, opts) then s" | ${Messages.assisted}" else ""))
            Messages.cut(result.finish, most, result.promptTokens + result.completionTokens, engine.slotContext, engine.config.trainedContext).foreach(Console.err.println)
            Messages.leftOut(result.leftOut, 0, engine.slotContext, result.held).foreach(Console.err.println)
          }
      outcome.left.foreach(rejection => throw UsageError(rejection.message))
    }

  /** A turn that runs out of memory leaves the conversation as it was. */
  private[scallama] def chatTurn(answer: => Either[Rejection, CompletionResult]): Either[Rejection, CompletionResult] =
    try answer
    catch case e if scallama.backend.MemoryFault.allocationFailed(e) => Left(Rejection.Unsupported(s"\n${e.getMessage}"))

  private def chat(opts: Args): Unit =
    val params = sampling(opts)
    val most   = opts.int(CliOption.MaxTokens, Int.MaxValue, least = 1)
    Using.resource(loadEngine(opts, speculating = true, telling = true)) { engine =>
      Console.err.println(Messages.banner(engine.modelName, engine.backendName, engine.slotContext, opts.flag(CliOption.Context), assisted(engine, opts)))
      val effort = opts.reasoningEffort.orElse(engine.template.flatMap(_.defaultEffort))
      val partner = new Partner(engine.slotContext, engine.config.trainedContext, most):
        def length(messages: Vector[Message]): Option[Int] = engine.promptLength(Prompt.Chat(messages, opts.flag(CliOption.Think), reasoningEffort = effort)).toOption
        def answer(messages: Vector[Message])(onText: String => Unit): Either[Rejection, CompletionResult] =
          chatTurn(Chat.complete(engine, CompletionRequest(Prompt.Chat(messages, opts.flag(CliOption.Think), reasoningEffort = effort), params, maxTokens), opts.flag(CliOption.Think))(onText))
        def figures(result: CompletionResult): String = figuresOf(engine, result)
        override def said(messages: Vector[Message], result: CompletionResult): Message =
          Chat.said(engine.reader(Prompt.Chat(messages, opts.flag(CliOption.Think), reasoningEffort = effort)), result)
      // Where a person types, lines that arrive together are one message: a pasted paragraph.
      val typed = Lines.inputIsTerminal(Lines.isatty)
      Chat(partner, opts.text(CliOption.System).map(text => Message(Role.System, Message.plain(text))).toVector, Lines.of(Console.in, typed), Console.out, Console.err).run()
    }

  /** The server, listening on the address that the preflight resolved. A port that is taken is
    * reported with its name and the option that changes it.
    */
  private def listening(engine: Engine, host: String, port: Int, address: java.net.InetSocketAddress, encoder: Option[Engine]): OpenAiServer =
    // The address is passed as it was resolved, so no name is looked up a second time.
    try OpenAiServer(engine, address, encoder)
    catch case e: java.net.SocketException => throw UsageError(Messages.cannotListen(host, port, e))

  private def serve(opts: Args): Unit =
    val host = opts.get(CliOption.Host).getOrElse("127.0.0.1")
    // `serve --port 0` asks the system for a free port; the startup line names the one it bound.
    val port = opts.int(CliOption.Port, EngineOptions.DefaultPort, least = 0, most = MaxPort)
    // Found before the model is loaded, which takes a while. The address is resolved once here
    // and the listener binds it, so a later lookup cannot fail or find another host.
    val address =
      try java.net.InetSocketAddress(java.net.InetAddress.getByName(host), port)
      catch case e: java.net.UnknownHostException => throw UsageError(Messages.cannotListen(host, port, e))
    try Using.resource(java.net.ServerSocket())(_.bind(address))
    catch case e: java.net.SocketException => throw UsageError(Messages.cannotListen(host, port, e))
    Using.Manager { use =>
      val encoder = opts.get(CliOption.EmbeddingModel).map { ref =>
        val model = use(reported(EngineArgs.embedding(opts))(Engine.load(ref, _)))
        require(model.config.architecture.textEncoder, s"$ref must be a bidirectional text encoder")
        Console.err.println(s"embeddings: ${model.modelName} on ${model.backendName}, context ${model.slotContext}")
        model
      }
      val engine = use(loadEngine(opts, defaultParallel = EngineOptions.DefaultServerSlots, speculating = true, telling = true, serving = true))
      require(encoder.isEmpty || engine.config.causal, "--embedding-model needs a decoder as the primary --model")
      val server = use(listening(engine, host, port, address, encoder))
      server.start()
      Console.err.println(
        s"serving ${engine.modelName} on ${engine.backendName} (context ${engine.slotContext}, up to ${engine.parallel} requests together${if assisted(engine, opts) then ", with the model's assistant drafting ahead: --assistant off does without" else ""}) at ${Messages.httpUrl(host, server.address.getPort, "/v1")}"
      )
      if Speculation.idle(engine.modelName, EngineArgs(opts, defaultParallel = EngineOptions.DefaultServerSlots, speculating = true), engine.prefixSharing) then Console.err.println(Messages.assistantIdle(engine.modelName, engine.parallel))
      // Serves until the process is asked to end; then the engine is closed in order.
      val serving = Thread.currentThread()
      Runtime.getRuntime.addShutdownHook(Thread { () =>
        serving.interrupt()
        serving.join()
      })
      try
        engine.rehearse()
        serving.join()
      catch case _: InterruptedException => Console.err.println("shutting down")
    }.get

final case class UsageError(message: String) extends RuntimeException(message)
