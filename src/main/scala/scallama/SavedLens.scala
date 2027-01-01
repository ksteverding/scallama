package scallama

import scallama.model.{Lens, LensCell, LensReading, LensToken}
import scallama.tokenizer.Tokenizer
import ujson.Value

/** The reading in `scallama lens --json`. Only the tokens it names can be checked against
  * today's vocabulary. Older files give their decoded text alone, which may lose partial bytes.
  */
private[scallama] object SavedLens:
  private def refuse(reason: String): Nothing = throw UsageError(s"--compare: $reason")

  extension (entry: Value)
    private def field(name: String): Option[Value] = entry.objOpt.flatMap(_.get(name))
    private def required(name: String): Value = field(name).getOrElse(refuse(s"the saved reading has no '$name'"))
    private def items(name: String): collection.IndexedSeq[Value] =
      required(name).arrOpt.filter(_.nonEmpty).getOrElse(refuse(s"'$name' must be a nonempty list"))
    private def index(name: String): Int =
      required(name).numOpt.filter(n => n.isValidInt && n >= 0).map(_.toInt).getOrElse(refuse(s"invalid '$name' in the saved reading"))

  def read(json: Value, tokenizer: Tokenizer): LensReading =
    if json.field("choices").isDefined || json.field("model").flatMap(_.strOpt).isEmpty ||
        json.field("lens").exists(!_.strOpt.contains("logit lens")) then
      refuse("use the JSON of 'scallama lens --json' with an unmasked logit lens")
    if json.field("reply").isDefined then refuse("the saved reading has a reply in it. Save one without --max-tokens")
    val prompt = json.items("prompt").iterator.map(tokenId(_, tokenizer)).toVector
    val last   = prompt.length - 1
    val output = json.required("output")
    if output.index("position") != last then refuse("the saved output must be at the last prompt position")
    val layers = json.items("layers")
    val counts = for layer <- layers.iterator; cell <- layer.items("positions").iterator yield cell.items("top").length.toLong
    if counts.sum + output.items("top").length > Lens.MostEntries then
      refuse(s"a saved reading holds at most ${Lens.MostEntries} top tokens including the output")
    val result = top(output, tokenizer)
    val cells  = layers.iterator.flatMap { layer =>
      val number = layer.index("layer")
      layer.items("positions").iterator.map(cell(_, number, last, result.head.id, tokenizer))
    }.toVector.sortBy(c => (c.layer, c.position))
    if cells.iterator.zip(cells.iterator.drop(1)).exists((a, b) => a.layer == b.layer && a.position == b.position) then
      refuse("the saved reading repeats a layer and position")
    LensReading(prompt, cells, result)

  private def tokenId(entry: Value, tokenizer: Tokenizer): Int =
    val id = entry.index("id")
    if id >= tokenizer.vocabSize then refuse(s"saved token $id is outside this model's vocabulary")
    val matches = entry.field("bytes") match
      case None => entry.required("text").strOpt.contains(tokenizer.decode(Seq(id)))
      case Some(value) =>
        val bytes = tokenizer.rawBytes(id)
        value.arrOpt.exists(list => list.length == bytes.length && bytes.indices.forall(i => list(i).numOpt.contains((bytes(i) & 255).toDouble)))
    if !matches then refuse(s"saved token $id differs from this model's vocabulary")
    id

  private def top(entry: Value, tokenizer: Tokenizer): Seq[LensToken] =
    val tokens = entry.items("top").iterator.map { item =>
      val id    = tokenId(item, tokenizer)
      val logit = item.required("logit").numOpt.map(_.toFloat).filter(_.isFinite).getOrElse(refuse(s"invalid logit of token $id"))
      val p     = item.required("probability").numOpt.filter(p => p >= 0 && p <= 1).getOrElse(refuse(s"invalid probability of token $id"))
      LensToken(id, logit, p)
    }.toVector
    if tokens.iterator.map(_.id).toSet.size != tokens.length then refuse("a saved top list repeats a token")
    for (a, b) <- tokens.iterator.zip(tokens.iterator.drop(1)) do
      if a.logit < b.logit || (a.logit == b.logit && a.id > b.id) || a.probability < b.probability then
        refuse("a saved top list is out of order")
    tokens

  private def cell(entry: Value, layer: Int, last: Int, choice: Int, tokenizer: Tokenizer): LensCell =
    val position = entry.index("position")
    if position > last then refuse(s"position $position is outside the saved prompt")
    val tokens = top(entry, tokenizer)
    val rank   = entry.field("output_rank").map { _ =>
      val n = entry.index("output_rank")
      if position != last || n < 1 || n > tokenizer.vocabSize ||
          tokens.indexWhere(_.id == choice) != (if n <= tokens.length then n - 1 else -1) then
        refuse(s"invalid output_rank at layer $layer, position $position")
      n
    }
    LensCell(layer, position, tokens, rank)
