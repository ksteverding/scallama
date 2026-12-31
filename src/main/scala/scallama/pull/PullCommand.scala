package scallama.pull

import scallama.{StartReport, UsageError}
import scallama.model.ModelStore
import java.nio.file.Files
import scala.util.Try

/** `scallama pull NAME`: fetches a model into the local store, where `run` finds it by NAME. */
object PullCommand:
  val Usage: String =
    "usage: scallama pull NAME: fetches the model NAME into the local store; NAME is one of Ollama's (qwen3.5:4b) or a GGUF repository of Hugging Face (hf.co/OWNER/REPO, hf.co/OWNER/REPO:Q4_K_M)"

  /** @param agent the user agent that each request sends */
  def run(arguments: List[String], agent: String): Unit = arguments match
    case ref :: Nil if !ref.startsWith("--") =>
      val outcome =
        for
          name   <- PullName.parse(ref)
          choice <- StoreChoice.of(ModelStore.roots, ModelStore.own)
          pulled <- fetch(name, choice, agent)
        yield (pulled, choice)
      outcome.fold(failure => throw UsageError(failure.message), (pulled, choice) =>
        println(done(pulled))
        shadowed(pulled.name, choice).foreach(println))
    case _ => throw UsageError(Usage)

  /** Pulls the model and shows progress on the error stream. An interrupt ends the line that
    * is drawn and says that what is here is kept. No model name leads to what is kept.
    */
  private def fetch(name: PullName, choice: StoreChoice, agent: String): Either[PullFailure, Pulled] =
    Console.err.println(begun(name, choice))
    val progress = ProgressLine(text => { Console.err.print(text); Console.err.flush() }, StartReport.errorIsTerminal)
    val interrupted = Thread { () =>
      progress.end()
      Console.err.println(s"Interrupted. What was fetched is kept: scallama pull ${name.ref} goes on from there.")
    }
    Runtime.getRuntime.addShutdownHook(interrupted)
    try Puller(HttpTransport(agent), progress).pull(name, choice.store, choice.others)
    finally Try(Runtime.getRuntime.removeShutdownHook(interrupted)): Unit

  /** Where `run` would read another copy of the name first. The stores before the one that
    * was written to are read first.
    */
  def shadowed(name: PullName, choice: StoreChoice): Option[String] =
    choice.passedOver.find { other =>
      Files.isRegularFile(other.resolve(name.place)) ||
        (name.origin == Origin.HuggingFace && Files.isRegularFile(ModelStore.splitRoot(other).resolve(name.place)))
    }.map(other =>
      s"Note: scallama run ${name.ref} reads the copy in $other first, and this pull did not replace it. Remove that copy, or set OLLAMA_MODELS to the folder ${choice.store} so that it is read first.")

  /** The first line: the source, and where the model goes. */
  def begun(name: PullName, choice: StoreChoice): String =
    s"Pulling ${name.ref} from ${name.origin.said} into ${choice.store}" +
      choice.passedOver.headOption.fold(".")(other => s": the store at $other is not this user's to write.")

  /** What is said of a model that is whole: where it is, how it got there, what its own
    * licence is called, and how to run it.
    */
  def done(pulled: Pulled): String =
    def files(count: Int) = if count == 1 then "1 file" else s"$count files"
    val how = Seq(
      Option.when(pulled.fetched.nonEmpty)(s"${files(pulled.fetched.length)} fetched and held against ${if pulled.fetched.length == 1 then "its digest" else "their digests"}"),
      Option.when(pulled.here.nonEmpty)(s"${files(pulled.here.length)} here already and not fetched again"),
      Option.when(pulled.linked.nonEmpty)(
        s"${files(pulled.linked.length)} found in ${pulled.linked.map(_._2.getParent).distinct.mkString(", ")}, held against ${if pulled.linked.length == 1 then "its digest" else "their digests"} and linked, not fetched again"),
    ).flatten.mkString("; ")
    val name = pulled.name
    val choices =
      if pulled.choices.isEmpty then ""
      else
        val selected = if pulled.manifest.weights.size == 1 then "one file" else s"${pulled.manifest.weights.size} parts"
        s"\nSelected ${Hub.quantization(name)} as $selected. Available quantizations include ${pulled.choices.mkString(", ")}."
    val licence = pulled.licences match
      case Nil => s"this one's is not named in what was fetched, and is on its page: ${name.page}"
      case named if name.origin == Origin.HuggingFace && pulled.licenceFiles.isEmpty => s"Hugging Face names this one's as ${named.mkString(", ")} (${name.page})"
      case named if name.origin == Origin.HuggingFace => s"Hugging Face names this one's as ${named.mkString(", ")}, and its text is in ${pulled.licenceFiles.mkString(", ")}"
      case named => s"this one's begins ${named.map(line => s"\"$line\"").mkString(" and ")}, and its text is in ${pulled.licenceFiles.mkString(", ")}"
    val state = if pulled.manifest.weights.size > 1 then "complete" else "whole"
    s"""${name.ref} is $state in ${pulled.store}: ${StartReport.bytes(pulled.manifest.bytes)}, $how.$choices
       |Each model has a licence of its own: $licence.
       |Run it with: scallama run ${name.ref}""".stripMargin
