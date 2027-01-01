package scallama

import scallama.backend.KvFormatNeeds
import scallama.model.{LensAsk, SourceId, Transformer}
import scallama.sampling.SamplingParams
import scallama.server.LensLive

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

  val lens: String =
    """scallama lens --model qwen3:0.6b --prompt "The capital of France is" --raw --watch Paris
      |scallama lens --model qwen3:0.6b --prompt "The capital of Germany is" --raw --watch Paris
      |
      |Change one word. Where does Paris reach the top ten each time?
      |Read down for the next piece after "is". No answer has been written.
      |Add --backend cpu without a card, --html lens.html for the page or --json for every hit.
      |
      |scallama lens --model qwen3:0.6b
      |
      |Without a prompt it opens a page on this computer. Ask there and follow the prompt and the reply
      |through the layers.
      |See scallama help all for layer selection, comparison and experimental steering.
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
      |             --drafts-for MODEL|FILE lists local candidates for --draft with the same vocabulary.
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
      |                 Bench defaults to $DefaultContext.
      |  --kv-cache auto|native|q8  keys and values in 8 bits where the --context given, or
      |                       without one ${KvFormatNeeds.NativeFloor} positions a request, does not fit in native
      |                       precision (auto, the default), or always in one of the two
      |  --stable-batching   use stable shapes for supported CUDA text generation
      |  --prefix-sharing [on|off]   share complete KV pages (bare means on). By default the engine shares
      |                       for several eligible text slots unless stable batching or context continuation is requested.
      |  --parallel N   decode up to N requests together (at most ${Transformer.MaxLogitRows}). Default $DefaultParallel, or $DefaultServerSlots for serve and bench.
      |                 Serve defaults to $DefaultParallel with --draft on|MODEL|FILE.
      |  --system TEXT  system prompt
      |  --max-tokens N most tokens of an answer (default: no limit; an answer ends with the
      |                 model's text or when the context is full, and the command says which)
      |  --think        let the model reason before answering
      |  --reasoning-effort minimal|low|medium|high|xhigh|max   reasoning effort of GPT-OSS (default medium), Qwen4, Inkling 2 and NemoChonk (high), Qwen3.8 and Muse Glimmer (xhigh)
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
      |  --lens F     serve requests that ask for `"lens"` with the Jacobian lens in GGUF file F
      |  --host H     server address (default 127.0.0.1)
      |  --port P     server port (default $DefaultPort). serve: 0 to ${Main.MaxPort}, where 0 asks the system
      |               for a free port (the startup line names it); stats: 1 to ${Main.MaxPort}
      |  --watch N    refresh server figures every N seconds (at least 1)
      |
      |further commands:
      |  tokenize   print the token ids of --prompt TEXT
      |  inspect    print the metadata and tensors of the model file
      |  lens       the logit lens (or a Jacobian lens with --lens FILE): what the state after each
      |             layer predicts next. Try scallama help lens. Without --prompt it takes the
      |             questions from a page in the browser of this computer (--port P, default ${LensLive.DefaultPort}).
      |             (--top K, default ${LensAsk().top}, at least 1; --layers A-B|every:N|all;
      |             --positions last|last:N|all|N, at or after 0; --mask-punctuation lists only tokens
      |             with a letter, a digit or an emoji; --html FILE writes one self-contained
      |             page: the model answers the prompt (--max-tokens N, default ${LensCommand.ReplyTokens}, 0 for no reply), and
      |             the page shows both, layer by layer, with a search; --from FILE draws
      |             from saved JSON; --english has the model itself write English beside other
      |             letters and --gloss FILE takes the meanings from a JSON object;
      |             --beside TEXT draws a second question next to the first; --watch WORDS tracks
      |             comma-separated words across tapped cells
      |             (uncalibrated top-10 reporting cutoff); --steer WORD@LAYERS=STRENGTH|FROM->TO@LAYERS=STRENGTH steers
      |             with --lens FILE, experimental)
      |             --compare cpu|exact|MODEL|FILE.json compares two readings of the prompt.
      |             It reads all positions and ten tokens per cell by default. Use --html for the grid.
      |             In the table a space shows as · and a line break as \n.
      |  bench      report on the model on this device: what was chosen for it, the timings behind
      |             that, and how fast it is. With a separate --draft MODEL or FILE on CUDA,
      |             also compare one request with and without the draft and save the result.
      |             --tokens N generates N tokens per request (default ${bench.tokens}). --requests LIST
      |             measures simultaneous requests (default ${bench.requests.mkString(",")}, up to --parallel).
      |             --runs N takes N samples per width (default ${bench.runs}, at least 1).
      |             Report fields: model weight bytes, individual runs, low, high, spread and median.
      |
      |further options:
      |  --backend auto|cuda|cpu   (auto uses CUDA, with a CPU fallback for text encoders)
      |  --at-context-end go-on|page|forget|stop   what a text does that outgrows what is held of it at once:
      |              go on by default with run, chat, generate, embed, decide and lens; stop with serve and bench.
      |              When going on, keep what is not held in pages out
      |              of the card that come back as the model looks at them (page), or leave out its oldest part
      |              behind its beginning (forget); go-on is page where the model allows it
      |  --gpu N     the GPU that computes (default $DefaultGpu: CUDA counts the fastest first; with CUDA_DEVICE_ORDER=PCI_BUS_ID
      |              in nvidia-smi's order); one engine uses one GPU, and its first line names it
      |  --exact     use FP32 reductions on CUDA for batch-independent logits (slower)
      |  --stable-history [on|off]   keep earlier answers as generated, so a conversation reuses the cache in
      |              full (default off: on Qwen3 and Gemma 4 it changes the answers, on other formats nothing)
      |  --draft on|off|MODEL|FILE   draft ahead for plain text in chat, generate and serve. Without it the engine
      |              uses what the model comes with where it fits. on requires a bundled drafter or a prediction
      |              layer in the file. off drafts nothing. MODEL is a small model of the same vocabulary, FILE
      |              a draft model, a Gemma 4 assistant, the DFlash2 file of a Muse Glimmer or the DSpark file of
      |              an Inkling 2 Mini. serve then has one slot unless --parallel says more; each slot also takes
      |              memory for a draft model.
      |              In generate, a draft model conflicts with media input, --speak and --read-out,
      |              and any drafter with --logprobs.
      |  --draft-length N   most proposals per round (default $DefaultDraftLength; with several slots the engine takes
      |              fewer where fewer are faster)
      |  --draft-min-confidence P   minimum proposal confidence (bundled drafter $DefaultAssistantConfidence, draft model $DefaultDraftConfidence)
      |              For a model split between card and processor the defaults are up to ${Transformer.MaxLogitRows - 1} proposals and confidence 0.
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
    words.lift(index - 1).exists(key => Args.isOption(key) && !key.contains('=') && Args.takesValue(key, words(index)))
