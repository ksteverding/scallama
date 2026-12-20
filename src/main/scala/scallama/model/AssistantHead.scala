package scallama.model

import scallama.Top
import scallama.backend.Backend
import scallama.gguf.{GgufFile, TensorInfo}

/** The assistant's tied vocabulary projection, applied to normalized assistant hidden rows:
  * one, or one for each of up to `rows` sequences that are drafted for in step.
  */
private[model] final class AssistantHead[B <: Backend](val backend: B, tied: TensorInfo, cap: Option[Float], rows: Int = 1):
  def this(backend: B, file: GgufFile, config: GemmaAssistantConfig, rows: Int) =
    this(backend, file.tensor("token_embd.weight"), config.logitSoftCap, rows)

  private val embedding = backend.weight(tied)
  private val scores    = backend.alloc(Math.multiplyExact(rows, tied.rows))

  private def project(hidden: backend.Buf, n: Int): Unit =
    require(n >= 1 && n <= rows, s"the assistant's head was made for $rows rows")
    backend.matmul(hidden, n)(embedding -> scores)
    cap.foreach(backend.softCap(scores, _, n * tied.rows))

  /** Logits in canonical token order. Each call owns its result. */
  def logits(hidden: backend.Buf): Array[Float] = logits(hidden, 1).head

  /** The same of the first `n` rows of `hidden`. */
  def logits(hidden: backend.Buf, n: Int): IndexedSeq[Array[Float]] =
    project(hidden, n)
    (0 until n).map { row =>
      val result = new Array[Float](tied.rows)
      backend.read(scores, row * tied.rows, result)
      result
    }

  /** Largest logits in descending order with ties broken by token ID. */
  def top(hidden: backend.Buf, k: Int): Top = top(hidden, 1, k).head

  /** The same of the first `n` rows of `hidden`. */
  def top(hidden: backend.Buf, n: Int, k: Int): IndexedSeq[Top] =
    require(k > 0, "the assistant must select at least one token")
    project(hidden, n)
    backend.top(scores, n, tied.rows, Math.min(k, tied.rows))
