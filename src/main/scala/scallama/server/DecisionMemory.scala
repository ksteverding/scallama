package scallama.server

import scallama.decision.{DecisionRequest, QuestionKind}

/** Host bytes reserved for a decision's reply before it runs. The state is not weighed:
  * each question reserves a fixed allowance plus its name, and each option a fixed allowance
  * plus its key. A score also reserves its legend, as a string or as the JSON tree copied
  * into the reply.
  */
private[server] object DecisionMemory:
  def bytes(request: DecisionRequest): Long =
    def legend(value: ujson.Value): Long = value match
      case ujson.Str(s) => 256L + 64L * s.length
      case ujson.Arr(items) => items.foldLeft(256L)((n, item) => n + legend(item))
      case ujson.Obj(fields) => fields.foldLeft(256L)((n, field) => n + 256L + 64L * field._1.length + legend(field._2))
      case _ => 256L
    request.questions.foldLeft(0L) { (n, question) =>
      question.options.foldLeft(n + 2048L + 64L * question.id.length) { (sum, option) =>
        sum + 1024L + 64L * option.key.length + (if question.kind == QuestionKind.Score then legend(option.description) else 0L)
      }
    }
