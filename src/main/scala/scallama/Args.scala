package scallama

/** Minimal `--key value` / `--flag` command-line options. */
final class Args private (values: Map[CliOption, String]):

  /** The value given for `key`. An option given without a value throws an error instead of being ignored. */
  def get(key: CliOption): Option[String] = values.get(key).map(v => if v.nonEmpty then v else throw UsageError(s"${key.flag} needs a value"))

  /** The text given for `key`. An empty text counts as no text, as for a system prompt. */
  def text(key: CliOption): Option[String] = values.get(key).filter(_.nonEmpty)
  def flag(key: CliOption): Boolean       = values.contains(key)
  /** An omitted switch leaves the choice open. A switch with no value means on. */
  def switch(key: CliOption): Option[Boolean] = Option.when(flag(key)) {
    text(key) match
      case None | Some("on") => true
      case Some("off")       => false
      case Some(other)       => throw UsageError(s"${key.flag} is on or off, not '$other'")
  }

  def reasoningEffort: Option[tokenizer.ReasoningEffort] =
    get(CliOption.ReasoningEffort).map(value =>
      tokenizer.ReasoningEffort.parse(value).fold(msg => throw UsageError(msg), identity))

  def required(key: CliOption): String = get(key).getOrElse(throw UsageError(s"missing option ${key.flag}"))

  /** The number given for `key`. An option given without a number throws an error instead of being ignored. */
  private def number[A](key: CliOption, default: A)(parse: String => Option[A]): A =
    if values.get(key).exists(_.isEmpty) then throw UsageError(s"${key.flag} needs a number")
    else get(key).fold(default)(v => parse(v).getOrElse(throw UsageError(s"${key.flag}: '$v' is not a valid number")))
  def long(key: CliOption): Option[Long] = Option.when(flag(key))(number(key, 0L)(_.toLongOption))

  /** The whole number given for `key`, which must be between `least` and `most` inclusive. Whoever reads one says what its
    * least is: a count below zero was taken once, and failed later far from here.
    */
  def int(key: CliOption, default: Int, least: Int, most: Int = Int.MaxValue): Int =
    val n = number(key, default)(_.toIntOption)
    if n >= least && n <= most then n
    else throw UsageError(s"${key.flag} must be ${if most == Int.MaxValue then s"$least or more" else s"$least to $most"}, and $n was given")
  def double(key: CliOption, default: Double): Double = number(key, default)(_.toDoubleOption)
  def float(key: CliOption, default: Float): Float = number(key, default)(_.toFloatOption)

object Args:
  /** Some switches take on or off. A help flag after a bare switch belongs to the command. */
  def takesValue(key: String, next: String): Boolean =
    val kind = CommandLine.named(key.drop(2)).map(_.value)
    key.startsWith("--") && !isOption(next) && !kind.contains(CliValue.Flag) &&
      !(next == "-h" && kind.contains(CliValue.Switch))

  /** Whether an argument has the form of an option name: two dashes and a word. A prompt may
    * begin with dashes, so the text after them tells it apart from an option.
    */
  def isOption(argument: String): Boolean = argument.matches("(?s)--[A-Za-z][A-Za-z0-9-]*(=.*)?")

  /** Whether `--prompt` is among these options, as `--prompt TEXT` or `--prompt=TEXT`. */
  def givesPrompt(options: List[String]): Boolean =
    val prompt = CliOption.Prompt.flag
    options.exists(word => word == prompt || word.startsWith(s"$prompt="))

  def parseFor(command: String, args: List[String]): Args = parseFor(command, args, command)

  def parseFor(command: String, args: List[String], invokedAs: String): Args =
    val parsed = read(args)(CommandLine.refuseUnlessTaken(command, invokedAs, _))
    CommandLine.checkCombinations(command, parsed)
    parsed

  def parse(args: List[String]): Args = read(args)(_ => ())

  private def read(args: List[String])(check: CliOption => Unit): Args =
    @scala.annotation.tailrec
    def loop(rest: List[String], acc: Map[CliOption, String]): Args = rest match
      case key :: tail if key.startsWith("--") =>
        val name = key.drop(2).takeWhile(_ != '=')
        val option = CommandLine.named(name).getOrElse(throw UsageError(s"unknown option --$name (scallama help all lists them)"))
        check(option)
        val (value, remaining) = tail match
          // An equals sign allows a value that begins with dashes.
          case _ if key.contains('=') =>
            val value = key.drop(name.length + 3)
            if option.value == CliValue.Flag && value.nonEmpty then throw UsageError(s"${option.flag} takes no value")
            (value, tail)
          case value :: remaining if takesValue(key, value) => (value, remaining)
          case _ if option == CliOption.System => throw UsageError(s"${option.flag} needs a value")
          case _ => ("", tail)
        loop(remaining, acc.updated(option, value))
      case other :: _ => throw UsageError(s"unexpected argument '$other'")
      case Nil => Args(acc)
    loop(args, Map.empty)
