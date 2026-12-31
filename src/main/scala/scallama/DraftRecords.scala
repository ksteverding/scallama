package scallama

import scallama.cuda.FileStore
import java.nio.charset.StandardCharsets.UTF_8
import java.util.Base64
import scala.util.Try

/** Keeps the latest comparison with each draft, including losses. The key for the
  * target identifies all the candidates without a scan of the model store.
  */
private[scallama] final class DraftRecords(kept: FileStore):
  import DraftRecords.*

  def entries(target: String): Seq[Entry] =
    if Key.matches(target) then read(target, kept.boundedText(Kind, target, Limit))
    else Nil

  def save(target: String, entry: Entry): Boolean =
    if !Key.matches(target) || !valid(entry) then false
    else
      update(target) { old =>
        entry +: old.filterNot(e => e.stamp == entry.stamp || e.name == entry.name)
      }
      entries(target).contains(entry)

  def remove(target: String, stamp: ModelStamp): Unit =
    if Key.matches(target) then update(target)(_.filterNot(_.stamp == stamp))

  private def update(target: String)(change: Seq[Entry] => Seq[Entry]): Unit =
    kept.merge(Kind, target, limit = Limit) { current =>
      change(read(target, current)).take(MaxPairs).map(write(target, _)).mkString
    }

private[scallama] object DraftRecords:
  final case class Entry(name: String, stamp: ModelStamp, plainKey: String, pairedKey: String, lookup: Boolean, rates: DraftTrial.Rates, accepted: Int)

  val Kind = "draft-pairs"
  private val Key = "[0-9a-f]{32}".r
  private val MaxPairs = 128
  private val MaxNameBytes = 4096
  private val Limit = MaxPairs * 6144 // A 4096-byte name in Base64 and the fixed fields.

  private def valid(e: Entry): Boolean =
    e.name.nonEmpty && !e.name.contains(0.toChar) && e.name.getBytes(UTF_8).length <= MaxNameBytes &&
      Key.matches(e.stamp.key) && e.stamp.parts >= 1 && e.stamp.parts <= 99999 &&
      Key.matches(e.plainKey) && Key.matches(e.pairedKey) && e.rates.valid && e.accepted >= 0

  // A name can contain tabs and line breaks. Each row has its own checksum so a damaged
  // row leaves the others usable. Including the target key catches a misplaced file.
  private def write(target: String, e: Entry): String =
    val name = Base64.getEncoder.encodeToString(e.name.getBytes(UTF_8))
    val r = e.rates
    val rates = s"${r.plain1}\t${r.paired1}\t${r.paired2}\t${r.plain2}"
    val row = s"${e.stamp.key}\t${e.stamp.parts}\t${e.plainKey}\t${e.pairedKey}\t${e.lookup}\t$rates\t${e.accepted}\t$name"
    s"${FileStore.key(target, row)}\t$row\n"

  private def read(target: String, text: Option[String]): Seq[Entry] =
    text.iterator.flatMap(_.linesIterator).take(MaxPairs).flatMap { line =>
      line.split("\t", 2) match
        case Array(sum, row) if sum == FileStore.key(target, row) => decode(row)
        case _ => None
    }.distinctBy(_.stamp).toVector

  private def decode(row: String): Option[Entry] =
    row.split("\t", 11) match
      case Array(id, parts, plain, pair, lookup, a, b, c, d, accepted, name) =>
        Try {
          val rates = DraftTrial.Rates(a.toDouble, b.toDouble, c.toDouble, d.toDouble)
          Entry(String(Base64.getDecoder.decode(name), UTF_8), ModelStamp(id, parts.toInt), plain, pair, lookup.toBoolean, rates, accepted.toInt)
        }.toOption.filter(valid)
      case _ => None
