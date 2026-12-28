package scallama.server

import scallama.ResponseMemory.itemBytes
import scallama.decision.{DecisionRequest, QuestionKind}

/** Host bytes reserved for a decision's reply before the decision runs. The state is not
  * counted. Each question reserves a fixed allowance plus its name. Each option reserves a
  * fixed allowance plus its key. A score also reserves its legend, whether it is a string
  * or a JSON tree that is copied into the reply.
  */
private[server] object DecisionMemory:
  // Count each legend value and each object key as a node. The allowance is chosen, not measured.
  private val NodeBytes = 256L

  def bytes(request: DecisionRequest): Long =
    def legend(value: ujson.Value): Long = value match
      case ujson.Str(s) => itemBytes(s, NodeBytes)
      case ujson.Arr(items) => items.foldLeft(NodeBytes)((n, item) => n + legend(item))
      case ujson.Obj(fields) => fields.foldLeft(NodeBytes)((n, field) => n + itemBytes(field._1, NodeBytes) + legend(field._2))
      case _ => NodeBytes
    request.questions.foldLeft(0L) { (n, question) =>
      question.options.foldLeft(n + itemBytes(question.id, 2048L)) { (sum, option) =>
        sum + itemBytes(option.key) + (if question.kind == QuestionKind.Score then legend(option.description) else 0L)
      }
    }
