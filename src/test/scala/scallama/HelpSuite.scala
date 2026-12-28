package scallama

/** What the command line says of itself: a short first screen, and the whole under `help all`. */
class HelpSuite extends munit.FunSuite:
  test("the first screen is short and has what a user needs"):
    val lines = Help.short.linesIterator.toSeq
    assert(lines.length <= 24 && lines.forall(_.length <= 110), s"${lines.length} lines, the longest of ${lines.map(_.length).max}")
    assertEquals(lines.head, "scallama runs language models on this machine's GPU.")
    for word <- Seq("scallama run MODEL ", "scallama run MODEL \"PROMPT\"", "scallama serve", "scallama pull NAME", "hf.co/OWNER/REPO", "scallama list", "scallama stats", "scallama version",
        "--context", "--max-tokens", "--system", "--think", "--temp", "--backend cpu", "--port", "scallama help all", "/help")
    do assert(Help.short.contains(word), word)

  test("the first screen does not lead with the commands that run stands for"):
    for word <- Seq("generate", "chat", "tokenize", "lens", "bench", "tune", "--kv-cache") do assert(!Help.short.contains(word), word)

  test("help all has every command and every option that the first screen leaves out"):
    for word <- Seq("run", "serve", "pull", "list", "generate", "chat", "embed", "decide", "stats", "version", "tokenize", "inspect", "lens", "bench", "tune",
        "/help", "/clear", "/context", "/bye")
    do assert(Help.all.linesIterator.exists(_.trim.startsWith(word + " ")), word)
    for option <- CommandLine.options do assert(Help.all.contains(option.flag), option.flag)

  test("help all gives serve and stats their own port ranges"):
    assert(Help.all.contains("serve: 0 to 65535"), Help.all)
    assert(Help.all.contains("stats: 1 to 65535"), Help.all)
    assert(Help.all.contains("0 asks the system"), Help.all)

  test("help all names the range each sampling option takes"):
    for range <- Seq(
        "--temp T  (default 0.6; a finite number at or above 0)",
        "--top-k K (default 20; a whole number from 0 to 2147483647)",
        "--top-p P (default 0.95; a finite number from 0 to 1)",
        "--min-p P (default 0; a finite number from 0 to 1)",
      )
    do assert(Help.all.contains(range), range)

  test("help lists the parser's options for each command and both forms of run"):
    val sections = Help.all.linesIterator.dropWhile(!_.startsWith("Options by command")).drop(1).toList
    val callers = CommandLine.Commands.filterNot(_ == "run").map(command => command -> command) ++
      Seq("run without a prompt" -> "chat", "run with a prompt" -> "generate")
    for (label, command) <- callers do
      val lines = sections.dropWhile(_ != label).drop(1).takeWhile(_.startsWith("  "))
      assert(lines.nonEmpty, label)
      assertEquals(lines.flatMap(_.trim.split(" ")).filter(_.startsWith("--")), CommandLine.optionsOf(command).map(_.flag).toList)

  test("--help among a command's options asks for help, and -h does where it is not a value"):
    assert(Help.asked("serve", List("--help", "--port", "8080")))
    assert(Help.asked("run", List("M", "--help")))
    assert(Help.asked("run", List("-h")))
    assert(Help.asked("pull", List("tiny:1b", "-h")))
    assert(Help.asked("generate", List("--model", "m", "-h")))
    // After `run MODEL`, and as the value of an option, -h is text.
    assert(!Help.asked("run", List("M", "-h")))
    assert(!Help.asked("generate", List("--prompt", "-h")))
    assert(!Help.asked("run", List("M", "--", "--help")))
    assert(!Help.asked("serve", List("--model", "m")))
    assert(!Help.asked("nothing", List("--help")))
    // -h after an option that never takes a value asks for help; after one that takes a value it is that value.
    assert(Help.asked("list", List("--json", "-h")))
    assert(Help.asked("serve", List("--model", "m", "-h")))
    assert(!Help.asked("generate", List("--model", "m", "--prompt", "-h")))

  test("the lines that print numeric defaults keep their exact wording and spacing"):
    assert(Help.short.contains("\n  --gpu N          which GPU to use where there are several (default 0, the fastest)\n"))
    for line <- Seq(
      "                 Bench and paged tune default to 4096. Ordinary tune uses at most 1024.",
      "                       without one 8192 positions a request, does not fit in native",
      "  --parallel N   decode up to N requests together (at most 32). Default 1, or 4 for serve,",
      "                 bench and tune --paged-attention-at. Serve defaults to 1 with",
      "  --temp T  (default 0.6; a finite number at or above 0)",
      "  --top-k K (default 20; a whole number from 0 to 2147483647)",
      "  --top-p P (default 0.95; a finite number from 0 to 1)",
      "  --min-p P (default 0; a finite number from 0 to 1)",
      "  --port P     server port (default 8080). serve: 0 to 65535, where 0 asks the system",
      "               for a free port (the startup line names it); stats: 1 to 65535",
      "             (--top K, default 5, at least 1; --layers A-B|all; --positions last|all|N, at or after 0)",
      "             --tokens N generates N tokens per request (default 200). --requests LIST",
      "             measures simultaneous requests (default 2,4,8,16,32, up to --parallel).",
      "             --runs N takes N samples per width (default 2, at least 1).",
      "             the requested --parallel width (default 4), keeping the other kernel choices.",
      "  --gpu N     the GPU that computes (default 0: CUDA counts the fastest first; with CUDA_DEVICE_ORDER=PCI_BUS_ID",
      "  --draft-min-confidence P   minimum proposal confidence (assistant 0, standalone draft 0.7)",
    ) do assert(Help.all.contains("\n" + line + "\n"), line)
