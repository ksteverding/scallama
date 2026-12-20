package scallama.server

import scallama.decision.{DecisionRequest, QuestionKind}

/** Count the keys, probabilities and legends returned by a decision. A legend can
  * be a JSON tree or a JSON string containing its rendering, depending on the head.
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
