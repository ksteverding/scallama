package scallama

import scallama.backend.KvWanted
import scallama.model.{LensAsk, SourceId, Transformer}
import scallama.sampling.SamplingParams

/** What the command line says of itself: a first screen with what a user needs, and the full text. */
object Help:
  import EngineArgs.{DefaultAssistantConfidence, DefaultGpu, DefaultParallel}
  private val sampling = SamplingParams()
  private val bench    = Bench.Workload()
  import EngineOptions.{DefaultContext, DefaultDraftConfidence, DefaultDraftLength, DefaultImageTokens, DefaultPort, DefaultServerSlots}

  /** What `scallama`, `scallama help` and `scallama --help` print. */
  val short: String =
    raw"""scallama runs language models on this machine's GPU.
      |
      |  scallama run MODEL             a conversation with MODEL (/help in it lists its commands)
      |  scallama run MODEL "PROMPT"    MODEL's answer to PROMPT
      |  scallama serve --model MODEL   serve MODEL over an OpenAI-compatible HTTP API
      |  scallama pull NAME             fetch a model: qwen3.5:4b (Ollama's name), hf.co/OWNER/REPO (Hugging Face)
      |  scallama list                  the models that are here: size, kind, whether tested
      |  scallama stats                 the live figures of a running server
      |  scallama version               the version, with the commit of a build from a git checkout
      |
      |MODEL is the name of a model that is here, such as qwen3.5:4b, or the path of a GGUF file.
      |
      |  --context N      most positions of a conversation (default: all the model takes, as memory allows)
      |  --max-tokens N   most tokens of an answer (default: no limit)
      |  --system TEXT    system prompt
      |  --think          let the model reason before answering
      |  --temp T         how freely the model chooses its words (default ${sampling.temperature}; 0 always takes the likeliest)
      |  --backend cpu    run without a GPU
      |  --gpu N          which GPU to use where there are several (default $DefaultGpu, the fastest)
      |  --port P         where serve listens and stats asks (default $DefaultPort)
      |
      |scallama help all has command, option and launcher syntax.
      |""".stripMargin

  /** What `scallama help all` prints: every command and option. */
  val all: String =
    raw"""usage: scallama run M ["PROMPT"] [options]
      |       scallama COMMAND [arguments] [options]
      |
      |commands:
      |  run        the options of chat without a prompt, or generate with a prompt or --prompt
      |  serve      serve the model over an OpenAI-compatible HTTP API
      |  pull       fetch a model into the local store: scallama pull NAME, where NAME is one of Ollama's
      |             (qwen3.5:4b) or a GGUF repository of Hugging Face (hf.co/OWNER/REPO, hf.co/OWNER/REPO:Q4_K_M)
      |  list       print the models of the local stores: name, size, kind, whether tested
      |  generate   answer one prompt (--prompt TEXT): what run M "PROMPT" does
      |  chat       interactive conversation in the terminal: what run M does
      |  embed      print the embedding of --prompt TEXT (embedding models)
      |  decide     answer the questions of --request FILE about its state (decision models)
      |  stats      print the live figures of a running server (no --model)
      |  version    print the version, with the commit of a build from a git checkout (also --version)
      |  help       the first screen (also --help or -h); add all for this text
      |
      |Use COMMAND --help or COMMAND -h for this text. --help also works among command options
      |before --. Inside the options, -h asks for help where it is not an option value.
      |After run M, -h is prompt text, and -- quotes one prompt word before options resume.
      |In a source checkout, bin/scallama --rebuild COMMAND
      |builds again before running the command. --rebuild must be the first argument.
      |
      |M is a GGUF path or the name of a model in a local store, such as qwen3:0.6b: one that pull
      |fetched, or Ollama.
      |
      |in a conversation, a command is one line whose first word is a slash with only letters after it:
      |A path such as /etc/fstab or a multiline paste can be sent as text.
      |  /help      list these
      |  /clear     forget the conversation and begin a new one (the system prompt stays)
      |  /context   how full the context is
      |  /bye       end the conversation, as /exit, /quit, an empty line and Ctrl-D do
      |Lines that are pasted together are one message.
      |
      |  --context N    most positions of a conversation. By default KV grows as memory allows.
      |                 Several slots each get what all of them can fill at once; experts
      |                 use that memory until conversations need it.
      |                 Bench and paged tune default to $DefaultContext. Ordinary tune uses at most ${Tune.Context}.
      |  --kv-cache auto|native|q8  keys and values in 8 bits where the --context given, or
      |                       without one ${KvWanted.NativeFloor} positions a request, does not fit in native
      |                       precision (auto, the default), or always in one of the two
      |  --stable-batching   use stable shapes for supported CUDA text generation
      |  --prefix-sharing [on|off]   share complete KV pages (bare means on). By default the engine shares
      |                       for several eligible text slots unless stable batching or context continuation is requested.
      |  --parallel N   decode up to N requests together (at most ${Transformer.MaxLogitRows}). Default $DefaultParallel, or $DefaultServerSlots for serve,
      |                 bench and tune --paged-attention-at. Serve defaults to $DefaultParallel with
      |                 --draft or --assistant auto|FILE. Ordinary tune sets its own widths.
      |  --system TEXT  system prompt
      |  --max-tokens N most tokens of an answer (default: no limit; an answer ends with the
      |                 model's text or when the context is full, and the command says which)
      |  --think        let the model reason before answering
      |  --reasoning-effort minimal|low|medium|high|xhigh|max   reasoning effort of GPT-OSS, Qwen4, Muse Glimmer and Inkling 2 (default medium, high, xhigh and high)
      |  --temp T  (default ${sampling.temperature}; a finite number at or above 0)
      |  --top-k K (default ${sampling.topK}; a whole number from 0 to ${Int.MaxValue})
      |  --top-p P (default ${sampling.topP}; a finite number from 0 to 1)
      |  --min-p P (default ${SamplingParams.DefaultMinP}; a finite number from 0 to 1)
      |  --seed S
      |
      |multimedia input and output:
      |  --image F      an image file (PNG or JPEG) to go with the prompt
      |  --audio F      a sound file to go with the prompt (WAV; other formats where ffmpeg is installed)
      |  --video F      a video file to go with the prompt (needs the programs ffmpeg and ffprobe)
      |  --video-parts  with --video: look at a long video part by part, with notes on each part
      |  --speak F      have the answer spoken as well, into the sound file F
      |  --read-out F   read the prompt itself out into the sound file F
      |                 (--voice female|male, --language en|de|fr|...); uses a fixed step limit
      |  Choose one of --speak, --read-out, --video-parts and --logprobs.
      |  --read-out and --video-parts build their own prompts.
      |
      |  --embedding-model M   serve this text encoder alongside the decoder
      |  --host H     server address (default 127.0.0.1)
      |  --port P     server port (default $DefaultPort). serve: 0 to ${Main.MaxPort}, where 0 asks the system
      |               for a free port (the startup line names it); stats: 1 to ${Main.MaxPort}
      |  --watch N    refresh server figures every N seconds (at least 1)
      |
      |further commands:
      |  tokenize   print the token ids of --prompt TEXT
      |  inspect    print the metadata and tensors of the model file
      |  lens       the logit lens: what the state after each layer would have the model say next
      |             (--top K, default ${LensAsk().top}, at least 1; --layers A-B|all; --positions last|all|N, at or after 0)
      |             In the table a space shows as · and a line break as \n.
      |  bench      report on the model on this device: what was chosen for it, the timings behind
      |             that, and how fast it is; changes nothing
      |             --tokens N generates N tokens per request (default ${bench.tokens}). --requests LIST
      |             measures simultaneous requests (default ${bench.requests.mkString(",")}, up to --parallel).
      |             --runs N takes N samples per width (default ${bench.runs}, at least 1).
      |             Report fields: model weight bytes, individual runs, low, high, spread and median.
      |  tune       choose anew for the model on this device: measure at load again, then try the
      |             choices with requests generating together and keep what is faster (minutes;
      |             the card works throughout)
      |             --paged-attention-at N measures shared Q8 decode near N visible tokens at
      |             the requested --parallel width (default $DefaultServerSlots), keeping the other kernel choices.
      |             This mode selects its own KV format and measures fixed decode passes.
      |
      |further options:
      |  --backend auto|cuda|cpu   (auto uses CUDA, with a CPU fallback for text encoders)
      |  --at-context-end go-on|page|forget|stop   what a text does that outgrows what is held of it at once:
      |              go on by default with run, chat, generate, embed, decide and lens; stop with serve, bench and tune.
      |              When going on, keep what is not held in pages out
      |              of the card that come back as the model looks at them (page), or leave out its oldest part
      |              behind its beginning (forget); go-on is page where the model allows it
      |  --gpu N     the GPU that computes (default $DefaultGpu: CUDA counts the fastest first; with CUDA_DEVICE_ORDER=PCI_BUS_ID
      |              in nvidia-smi's order); one engine uses one GPU, and its first line names it
      |  --exact     use FP32 reductions on CUDA for batch-independent logits (slower)
      |  --stable-history [on|off]   keep earlier answers as generated, so a conversation reuses the cache in
      |              full (default off: on Qwen3 and Gemma 4 it changes the answers, on other formats nothing)
      |  --draft D   speculative decoding with small model D of the same vocabulary
      |              In generate, --draft conflicts with media input, --speak, --read-out and --logprobs.
      |  --assistant auto|off|FILE   draft ahead for plain text in chat, generate and serve.
      |              auto requires a bundled decoder or a prediction layer in the file. off disables it.
      |              FILE names an assistant. Qwen4 prediction is off unless you request auto on one CUDA slot.
      |              With --logprobs, omit --assistant or set it to off. See --parallel for slot defaults.
      |  --draft-length N   most proposals per round (default $DefaultDraftLength; with several slots the engine takes
      |              fewer where fewer are faster)
      |  --draft-min-confidence P   minimum proposal confidence (assistant $DefaultAssistantConfidence, standalone draft $DefaultDraftConfidence)
      |              For a model split between card and processor the defaults are up to ${model.Transformer.MaxLogitRows - 1} proposals and confidence 0.
      |  --projector F   the image encoder file (default: the one the Ollama model comes with)
      |  --ngram-table F the file or model with the n-gram table, for a Qwen4 file without one
      |  --image-tokens N   most context positions an image takes on Qwen3-VL and others (default $DefaultImageTokens; at least 1, used up to ${SourceId.MaxRows})
      |  --raw       use the prompt as is, bypassing the chat template and media
      |  --logprobs  print the most likely first tokens (--top N or all, default ${Main.TopTokens})
      |  --json      emit JSON with list, stats and lens. With generate --logprobs --top all, print the
      |              full log-probability array in token ID order. Other generation
      |              skips model support notices and leaves the bundled decoder opt-in.
      |
      |Options by command (see above for options that depend on a mode or model):
      |""".stripMargin + optionsByCommand + "\n"

  private def optionsByCommand: String =
    val commands = CommandLine.Commands.flatMap {
      case "run" => Seq(CommandLine.RunChat -> "chat", CommandLine.RunGenerate -> "generate")
      case command => Seq(command -> command)
    }
    commands.map { (label, command) =>
      val options = CommandLine.optionsOf(command).map(_.flag)
      val lines = if options.isEmpty then Seq("  (no command options)") else options.grouped(5).map(_.mkString("  ", " ", "")).toSeq
      label + "\n" + lines.mkString("\n")
    }.mkString("\n")

  /** A help flag inside a positional prompt, or a short help flag that is an option's value,
    * is text, not a request for help.
    */
  def asked(command: String, options: List[String]): Boolean =
    val arguments = options match
      case model :: rest if command == "run" && !model.startsWith("--") =>
        model :: CommandLine.positionalPrompt(rest).fold(rest)(_.rest)
      case _ => options
    val words = arguments.takeWhile(_ != "--")
    (CommandLine.Commands.contains(command) || command == "--version") &&
      words.zipWithIndex.exists((word, index) =>
        word == "--help" || (word == "-h" && !takenByOption(words, index)))

  /** Whether the word at `index` is the value of the option before it. Then `-h` there is an
    * option's value, not a request for help.
    */
  private def takenByOption(words: List[String], index: Int): Boolean =
    index > 0 && (words(index - 1) match
      case key if Args.isOption(key) && !key.contains('=') => Args.takesValue(key, words(index))
      case _                                              => false)
