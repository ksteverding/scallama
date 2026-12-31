package scallama.server

import scala.annotation.tailrec

/** Native templates match consecutive results to calls by position. The SDK matches each
  * result to its call by ID, so two tools can finish in either order.
  */
private object ToolHistory:
  type Result[A] = Either[HttpError, A]

  private def field(value: ujson.Value, key: String) = value.objOpt.flatMap(_.get(key))
  private def role(value: ujson.Value) = field(value, "role").flatMap(_.strOpt)

  def inCallOrder(messages: Seq[ujson.Value]): Result[Seq[ujson.Value]] =
    @tailrec def read(todo: List[ujson.Value], reversed: List[ujson.Value]): Result[Seq[ujson.Value]] = todo match
      case Nil => Right(reversed.reverse)
      case head :: rest =>
        val calls = field(head, "tool_calls").flatMap(_.arrOpt)
        calls match
          case Some(batch) if role(head).contains("assistant") && batch.nonEmpty =>
            val (results, next) = rest.span(role(_).contains("tool"))
            order(batch.toSeq, results) match
              case Left(error) => Left(error)
              case Right(sorted) => read(next, sorted.foldLeft(head :: reversed)((acc, result) => result :: acc))
          case _ => read(rest, head :: reversed)
    read(messages.toList, Nil)

  private def order(calls: Seq[ujson.Value], results: List[ujson.Value]): Result[List[ujson.Value]] =
    val callsWithIds = calls.map(field(_, "id"))
    val resultIds = results.map(field(_, "tool_call_id"))
    if calls.size == 1 && results.isEmpty then Right(results) // A single call can still be pending.
    // Earlier clients sent both the calls and their results without IDs, in call order.
    else if callsWithIds.forall(_.isEmpty) && resultIds.forall(_.isEmpty) then Right(results)
    else
      def ids(fields: Seq[Option[ujson.Value]]) = fields.flatMap(_.flatMap(_.strOpt).filter(_.nonEmpty))
      val wanted = ids(callsWithIds)
      val received = ids(resultIds)
      if wanted.size != calls.size || wanted.distinct.size != wanted.size then
        Left(HttpError.invalid("each tool call in an ID-bearing batch needs a unique, nonempty id"))
      else if received.size != results.size || received.size != wanted.size || received.toSet != wanted.toSet then
        Left(HttpError.invalid("each tool call in an ID-bearing batch needs exactly one result with a matching tool_call_id"))
      else
        val byId = received.iterator.zip(results).toMap
        Right(wanted.iterator.map(byId).toList)
