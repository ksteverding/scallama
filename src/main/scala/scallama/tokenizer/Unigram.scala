package scallama.tokenizer

import scala.annotation.tailrec

/** Maximum-score segmentation over vocabulary pieces. An uncovered scalar gets one
  * unknown edge, and adjacent unknowns on the best path give a single ID.
  */
private[tokenizer] final class Unigram(scores: IArray[Float], unknown: Int, penalty: Double, prefix: Boolean,
    mergeSpaces: Boolean, normalize: String => String) extends PieceTokenizer:
  def apply(text: String, lookup: String => Option[Int], longest: Int): Iterator[Int] =
    val mapped = normalize(text)
    val words = if mergeSpaces then mapped.split(" +").iterator.filter(_.nonEmpty).mkString(" ") else mapped
    val marked = if (prefix || mergeSpaces) && words.exists(_ != ' ') then " " + words else words
    val input = marked.replace(' ', '▁')
    val best = Array.fill(input.length + 1)(Double.NegativeInfinity)
    val previous = new Array[Int](best.length)
    val piece = new Array[Int](best.length)
    best(0) = 0.0
    def next(i: Int) = i + Character.charCount(input.codePointAt(i))
    def offer(from: Int, to: Int, id: Int, score: Double): Unit =
      val candidate = best(from) + score
      if candidate > best(to) then
        best(to) = candidate
        previous(to) = from
        piece(to) = id
    Iterator.iterate(0)(next).takeWhile(_ < input.length).foreach { from =>
      val single = next(from)
      val limit = from + (input.length - from).min(longest)
      val one = lookup(input.substring(from, single))
      one match
        case Some(id) => offer(from, single, id, scores(id))
        case None     => offer(from, single, unknown, penalty)
      @tailrec def longer(end: Int): Unit =
        if end < limit then
          val to = next(end)
          if to <= limit then lookup(input.substring(from, to)).foreach(id => offer(from, to, id, scores(id)))
          longer(to)
      longer(single)
    }
    @tailrec def path(end: Int, ids: List[Int]): List[Int] =
      if end == 0 then ids
      else
        val id = piece(end)
        path(previous(end), if id == unknown && ids.headOption.contains(unknown) then ids else id :: ids)
    path(input.length, Nil).iterator
