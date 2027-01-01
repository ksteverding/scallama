package scallama.simulation

import scallama.{Device, Lfm2MoeFixture, MadeUpGguf, PredictionFixture, Qwen4PredictionFixture, Qwen35MoeFixture}
import scallama.MadeUpGguf.Meta
import scallama.cuda.FlintFixture
import scallama.gguf.GgufFile
import scallama.model.*
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using

/** A small model that a whole engine can serve.
  * @param brackets its vocabulary has what a JSON list is written with
  * @param draft    a smaller model that drafts for it
  * @param cardOnly whether the processor does not run it
  * @param cases    how many scenarios it is run through by default
  * @param assisted whether it has a prediction layer, which drafts on a card for a request that runs alone
  * @param untrained  its drafts are hardly ever right
  * @param nativeOnly whether on a card it is refused, by name, with a cache of eight bits
  * @param packed   whether its matrices are of packed types, which only an exact engine multiplies without a rounding of the inputs
  */
private[scallama] final case class Family(name: String, brackets: Boolean, open: (Path => Unit) => Unit, draft: Option[(Path => Unit) => Unit] = None,
    context: Int = Family.Context, cardOnly: Boolean = false, cases: Int = 6, packed: Boolean = false, assisted: Boolean = false, untrained: Boolean = false, nativeOnly: Boolean = false):
  def draftsOn(device: Device): Boolean = draft.isDefined || assisted && device == Device.Cuda

private[scallama] object Family:
  private val Context = 256
  /** `TinyDFlash` is trained for so many positions, and a draft takes only a target that agrees. */
  private val DraftedContext = 128
  /** What the published test file of Inkling 2 was made for. */
  private val InklingContext = 64

  private def resource(name: String)(run: Path => Unit): Unit =
    val copy = Files.createTempFile("simulated", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream(name))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      run(copy)
    finally Files.delete(copy)

  /** The families of this run: all of them, or the share of one part of the workflow (`SCALLAMA_TEST_PART=2/4`). */
  def ofThisPart: Seq[Family] = share(All)

  private[simulation] def share[A](all: Seq[A]): Seq[A] = sys.env.get("SCALLAMA_TEST_PART").map(_.split("/").map(_.toInt)) match
    case Some(Array(which, of)) => all.zipWithIndex.collect { case (one, i) if i % of == which - 1 => one }
    case _                      => all

  /** The file of a fixture with what a whole engine needs beside the layers: a tokenizer whose words are letters, and room for a conversation. */
  private[scallama] def spoken(make: (GgufFile => Unit) => Unit, longest: Int = 4 * Context)(run: Path => Unit): Unit = make { file =>
    val (metadata, tensors) = MadeUpGguf.parts(file.path)
    val words = tensors.find(_.name == "token_embd.weight").get.dims.head
    val tokenizer = Map(
      "tokenizer.ggml.model"        -> Meta.Str("gpt2"),
      "tokenizer.ggml.tokens"       -> Meta.Strings(Seq.tabulate(words)(i => if i < 26 then ('a' + i).toChar.toString else s"<$i>")),
      "tokenizer.ggml.token_type"   -> Meta.Ints(Seq.fill(words)(1)),
      "tokenizer.ggml.bos_token_id" -> Meta.Num(words - 1),
      "tokenizer.ggml.eos_token_id" -> Meta.Num(words - 1))
    val said = metadata.toMap
    val room = said.keys.filter(_.endsWith(".context_length")).map(_ -> Meta.Num(longest))
    MadeUpGguf.withFile((tokenizer ++ said ++ room).toSeq, tensors)(whole => run(whole.path))
  }

  /** Attention over a few positions in some layers and over all in others, keys that layers share; `everywhere` leaves both out. */
  private def windowed(seed: Long, everywhere: Boolean = false, family: String = "gemma4"): (Path => Unit) => Unit =
    spoken(SlidingWindowFixture.modelFile(seed, everywhere = everywhere, independent = family != "gemma4", trained = Context, family = family, vocabulary = 26))

  private lazy val everyType = Family("llama in every type", brackets = false, spoken(EveryType.dense), packed = true) +: (0 until EveryType.Shares).map(i =>
    Family(s"qwen3moe in every type, ${i + 1} of ${EveryType.Shares}", brackets = false, spoken(EveryType.experts(i)), cases = 3, packed = true))

  val All: Seq[Family] = everyFamily ++ everyType

  /** One of each way a model is built. */
  lazy val everyFamily: Seq[Family] = Seq(
    Family("qwen35 with a prediction layer", brackets = false, run => PredictionFixture.file(4)(file => run(file.path)), assisted = true),
    Family("qwen35moe", brackets = false, spoken(Qwen35MoeFixture().withFile), cases = 3, packed = true),
    Family("qwen4", brackets = false, resource("/qwen4/tiny.gguf")),
    Family("qwen4 with a prediction block", brackets = false, run => Qwen4PredictionFixture.variant()(file => run(file.path)), assisted = true, untrained = true),
    Family("nemochonk", brackets = true, resource("/nemochonk/tiny.gguf"), nativeOnly = true),
    Family("nemotron-h", brackets = false, resource("/nemotron-h/tiny.gguf")),
    Family("inkling2", brackets = true, resource("/inkling2/tiny.gguf"), context = InklingContext),
    Family("gemma4 with a window", brackets = false, windowed(33)),
    Family("gemma4 with a draft model", brackets = false, windowed(33, everywhere = true), Some(windowed(55, everywhere = true))),
    Family("gemma3", brackets = false, windowed(34, family = "gemma3")),
    Family("qwen3", brackets = false, windowed(35, everywhere = true, family = "qwen3")),
    Family("llama", brackets = false, windowed(36, everywhere = true, family = "llama")),
    Family("qwen2", brackets = false, windowed(37, everywhere = true, family = "qwen2")),
    Family("qwen3vl", brackets = false, windowed(38, everywhere = true, family = "qwen3vl")),
    Family("granite", brackets = false, windowed(39, everywhere = true, family = "granite")),
    Family("phi3", brackets = false, windowed(40, everywhere = true, family = "phi3")),
    Family("gemma2", brackets = false, windowed(41, family = "gemma2")),
    Family("lfm3", brackets = false, windowed(42, family = "lfm3")),
    Family("flint", brackets = false, spoken(FlintFixture.withFile)),
    Family("mistral3", brackets = false, spoken(Mistral3Fixture.withModel)),
    Family("muse-glimmer", brackets = false, spoken(MuseGlimmerFixture.ModelFixture(context = Context).withModel)),
    Family("lfm2", brackets = false, spoken(ShortConvFixture.file)),
    Family("lfm2moe", brackets = false, spoken(Lfm2MoeFixture().withFile), cases = 3, packed = true),
    Family("mixtral", brackets = false, spoken { run =>
      val (metadata, tensors, _) = MixtralFixture.build(7)
      MadeUpGguf.withFile(metadata, tensors)(run)
    }),
    Family("inkling2 with a DSpark draft", brackets = true, resource("/inkling2/tiny.gguf"),
      Some(run => TinyDSpark().withFiles((_, draft) => run(draft.path))), InklingContext, cardOnly = true, nativeOnly = true),
    Family("a target with a DFlash2 draft", brackets = false, spoken(run => TinyDFlash().withFiles((target, _) => run(target)), DraftedContext),
      Some(run => TinyDFlash().withFiles((_, draft) => run(draft.path))), DraftedContext, cardOnly = true, nativeOnly = true),
  )

  /** The architectures that no family here has, each with what looks after it instead. */
  val Without: Map[Architecture, String] = Map(
    Architecture.GptOss          -> "no small model of it: its attention, experts and answers have suites of their own",
    Architecture.Clef            -> "writes no text: it answers with its decision head",
    Architecture.GemmaEmbedding2 -> "writes no text: an embedding model",
    Architecture.Bert            -> "writes no text: an embedding model",
    Architecture.NomicBert       -> "writes no text: an embedding model",
    Architecture.Dflash          -> "drafts for the family with a DFlash2 draft",
  )
