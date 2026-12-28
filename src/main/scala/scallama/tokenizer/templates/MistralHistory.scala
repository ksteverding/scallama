package scallama.tokenizer.templates

import scallama.tokenizer.*
import scala.annotation.tailrec

/** The HTTP protocols use their own call IDs. Keep nine-character native IDs, and give the
  * other calls fresh IDs in call order. A batch without IDs already has its results in that
  * order. Direct Scala callers may supply results in any order.
  */
private[templates] object MistralHistory:
  private val idFormat = s"%0${Mistral.CallIdLength}d"

  def ordered(messages: Seq[Message], ids: Boolean): Either[String, Seq[Message]] =
    val reserved = messages.iterator.flatMap(_.toolCalls).flatMap(_.id).filter(Mistral.validId).toSet
    val fresh = Iterator.from(0).map(i => idFormat.format(i)).filterNot(reserved)

    @tailrec def visit(rest: List[Message], out: Vector[Message]): Either[String, Seq[Message]] = rest match
      case Nil => Right(out)
      case m :: _ if m.role == Role.Tool && ids => Left("a Mistral tool result needs a preceding assistant call")
      case m :: tail if m.toolCalls.isEmpty => visit(tail, out :+ m)
      case m :: tail =>
        val (results, next) = tail.span(_.role == Role.Tool)
        val calls = m.toolCalls
        val names = calls.flatMap(_.id).filter(_.nonEmpty)
        val byId = results.flatMap(r => r.toolCallId.map(_ -> r)).toMap
        val paired = names.nonEmpty || byId.nonEmpty
        if m.role != Role.Assistant then Left("only an assistant message can contain Mistral tool calls")
        else if paired && (names.size != calls.size || names.distinct.size != names.size ||
            results.nonEmpty && (byId.size != results.size || byId.keySet != names.toSet)) then
          Left("Mistral calls and results need unique matching IDs")
        else if ids && results.size > calls.size then Left("more Mistral results than calls")
        else
          val ordered = if paired then names.flatMap(byId.get) else results
          if !ids then visit(next, (out :+ m) ++ ordered)
          else
            val batch = calls.map(c => c.copy(id = Some(c.id.filter(Mistral.validId).getOrElse(fresh.next()))))
            val replies = ordered.zip(batch).map((r, c) => r.copy(toolCallId = c.id))
            visit(next, (out :+ m.copy(toolCalls = batch)) ++ replies)

    visit(messages.iterator.map(_.asSystem).toList, Vector.empty)
