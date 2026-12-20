package scallama.tokenizer

import java.io.{BufferedWriter, OutputStreamWriter}
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path}
import java.util.zip.GZIPOutputStream
import scallama.audio.Lfm3Voice
import scala.collection.mutable
import scala.util.Using

/** Run on the pinned main revision with the three fixture-input files, as described beside
  * the goldens. Both sides of an intended text change use that revision's tokenizer.
  *
  * With the argument `gemma2`, run on 5dc2255 (the last revision that had Gemma 2 and encoded
  * a prompt as one string): the rows of that family's format and vocabulary alone, into
  * `gemma2-ids.tsv.gz` and `gemma2-finishes.tsv`. Without it those rows are left out, so the
  * files of the pinned main revision come out as they were recorded.
  */
object RecordMain:
  import PromptParityCases.*

  // Main reads Llama's date from the wall clock. Normalize only its generated heading so
  // a later run reproduces the recording made on 30 November, using main's own tokenizer.
  private def llamaIds(format: ChatTemplate, h: History, tok: Tokenizer, encoded: Array[Int]): Array[Int] =
    val opening = h.choice match
      case ToolChoice.Auto => ""
      case ToolChoice.Required => format.toolSyntax.get.opening(None, h.tools)
      case ToolChoice.Function(n) => format.toolSyntax.get.opening(Some(n), h.tools)
    val rendered = if h.automatic then format.renderAutomaticTools(h.messages, h.thinking, h.tools, h.stable)
      else format.render(h.messages, h.thinking, h.tools, h.stable)
    val text = rendered + opening
    def encode(prompt: String) = tok.bos.toArray ++ tok.encode(prompt)
    require(encode(text).sameElements(encoded), h.name)
    val heading = """(?<=\nToday Date: )\d{2} [A-Za-z]{3} \d{4}(?=\n\n)""".r
    encode(heading.replaceFirstIn(text, "30 Nov 2026"))

  // Each named tag occurs only in the schema extension in this fixture. Re-encode the
  // contiguous ordinary text around it, preserving all other IDs (including the BOS).
  private def literalTags(old: Array[Int], tags: Seq[String], tok: Tokenizer): Array[Int] =
    val ids = tags.flatMap(tok.specialToken).toSet
    if ids.isEmpty then old else
      require(ids.forall(id => old.count(_ == id) == 1))
      val first = old.indexWhere(ids)
      val last = old.lastIndexWhere(ids)
      val from = old.lastIndexWhere(tok.isSpecial, first - 1) + 1
      val next = old.indexWhere(tok.isSpecial, last + 1)
      val until = if next < 0 then old.length else next
      val run = old.slice(from, until)
      require(run.filter(tok.isSpecial).toSet == ids)
      old.take(from) ++ tok.encode(tok.decode(run), parseSpecial = false) ++ old.drop(until)

  def main(args: Array[String]): Unit =
    val dir = Path.of("src/test/resources/prompt-parity")
    val file = args.headOption.getOrElse("main")
    def wanted(model: String, family: String) = later(model, family) == (file == Later)
    val manifest = ujson.read(Files.readString(dir.resolve("exceptions.json"))).arr
    val groups = mutable.Map.empty[String, mutable.ArrayBuffer[String]]
    def record(key: String, ids: Array[Int]): Unit =
      groups.getOrElseUpdate(ids.mkString(" "), mutable.ArrayBuffer.empty) += key
      ()
    models.foreach { model =>
      val tok = tokenizer(path(model).get)
      for (family, format) <- formats if wanted(model, family); h <- histories do
        val key = s"$model/$family/${h.name}"
        val encoded = ids(format, h, tok)
        val old = if family == "llama3" then llamaIds(format, h, tok, encoded) else encoded
        record(key, old)
        manifest.find(e => e("formats").arr.exists(_.str == family) && e("histories").arr.exists(_.str == h.name)).foreach { entry =>
          val intended = entry.obj.get("literalTags") match
            case Some(tags) => literalTags(old, tags.arr.toSeq.map(_.str), tok)
            case None =>
              val opening = h.choice match
                case ToolChoice.Auto => ""
                case ToolChoice.Required => format.toolSyntax.get.opening(None, h.tools)
                case ToolChoice.Function(n) => format.toolSyntax.get.opening(Some(n), h.tools)
              val before = format.render(h.messages, h.thinking && opening.isEmpty, h.tools, h.stable) + opening
              def encode(value: String) = tok.bos.toArray ++ tok.encode(value)
              require(encode(before).sameElements(old), key)
              val after = entry("edits").arr.foldLeft(before) { (text, edit) =>
                val from = edit(0).str
                require(text.indexOf(from) >= 0 && text.indexOf(from) == text.lastIndexOf(from), s"$key: $from")
                text.replace(from, edit(1).str)
              }
              encode(after)
          if !old.sameElements(intended) then record(s"$key/${entry("id").str}", intended)
        }
      def embed(text: String) = tok.bos.toArray ++ tok.encode(text) ++ tok.closing
      def readOut(text: String, voice: String, language: String) = tok.bos.toArray ++ tok.encode(Lfm3Voice.readOut(text, voice, language))
      if wanted(model, "") then OtherPromptParity.rows(model, tok, embed, readOut).foreach((name, value) => record(s"$model/other/$name", value))
    }
    val gzip = new GZIPOutputStream(Files.newOutputStream(dir.resolve(s"$file-ids.tsv.gz")))
    Using.resource(new BufferedWriter(new OutputStreamWriter(gzip, UTF_8))) { out =>
      groups.toSeq.sortBy(_._1).foreach { (ids, keys) =>
        out.write(ids + "\t" + keys.sorted.mkString("\t"))
        out.newLine()
      }
    }
    Using.resource(Files.newBufferedWriter(dir.resolve(s"$file-finishes.tsv"), UTF_8)) { out =>
      for (name, format) <- formats if !name.startsWith("harmony") && (name == Later) == (file == Later); (key, events) <- FinishParity.rows(format, _.finish()) do
        out.write(s"$name\t$key\t$events")
        out.newLine()
    }
