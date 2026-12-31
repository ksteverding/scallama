package scallama.gguf

import java.lang.foreign.MemorySegment
import java.nio.ByteBuffer
import java.security.MessageDigest
import scala.collection.immutable.VectorMap

/** Token strings in ID order, each with its GGUF length. The lengths distinguish ["ab", "c"]
  * from ["a", "bc"]. Keep the original bytes even where decoding would replace invalid UTF-8.
  */
private[scallama] final class TokenTable private (val size: Int, entries: MemorySegment):
  /** Adds the first `count` tokens, and only the ID of one that `special` names. */
  def fingerprint(hash: MessageDigest, count: Int, special: Int => Boolean): Unit =
    require(count >= 0 && count <= size)
    val in = GgufFile.Cursor(entries)
    val id = ByteBuffer.allocate(Integer.BYTES)
    for i <- 0 until count do
      val start = in.position
      in.skip(in.i64())
      if special(i) then hash.update(id.clear().putInt(i).flip())
      else hash.update(entries.asSlice(start, in.position - start).asByteBuffer())

private[gguf] object TokenTable:
  val Key = "tokenizer.ggml.tokens"

  /** As for other metadata, the last occurrence of a key wins. A load also needs the
    * strings for the tokenizer. Listing needs only the view into the mapped header.
    */
  final case class Metadata(values: VectorMap[String, MetaValue], words: Option[TokenTable])

  def metadata(in: GgufFile.Cursor, count: Int, headerOnly: Boolean): Metadata =
    val values = VectorMap.newBuilder[String, MetaValue]
    val words = (0 until count).foldLeft(Option.empty[TokenTable]) { (previous, _) =>
      val key = in.string()
      val tpe = MetaType.fromCode(in.i32())
      if key == Key && tpe == MetaType.Array then
        val start = in.position + 12 // element type and list length
        val size =
          if headerOnly then
            val element = MetaType.element(in.i32())
            val n = in.skipList(element)
            Option.when(element == MetaType.Text)(MetaReader.checkedInt(n))
          else
            val value = in.value(tpe)
            values += key -> value
            MetaReader.strings.read.lift(value).map(_.length)
        size.map(n => TokenTable(n, in.seg.asSlice(start, in.position - start)))
      else
        if headerOnly && tpe == MetaType.Array && key.startsWith("tokenizer.") &&
            key != "tokenizer.ggml.token_type" && !key.endsWith("_token_ids") && !key.endsWith("_token_id") then in.skipList(): Unit
        else values += key -> in.value(tpe)
        if key == Key then None else previous
    }
    Metadata(values.result(), words)
