package scallama.model

import scallama.Top
import scallama.backend.Backend
import scallama.gguf.{GgufFile, TensorInfo}

/** The assistant's tied vocabulary projection, applied to normalized assistant hidden rows.
  *
  * It projects one row, or one row for each of up to `rows` sequences drafted for in the same
  * step.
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

  /** Logits in canonical token order for the first `n` rows of `hidden`. Each call has its own result. */
  def logits(hidden: backend.Buf, n: Int): IndexedSeq[Array[Float]] =
    project(hidden, n)
    (0 until n).map { row =>
      backend.readArray(scores, row * tied.rows, tied.rows)
    }

  /** The largest logits of the first `n` rows of `hidden`, in descending order with ties broken by token ID. */
  def top(hidden: backend.Buf, n: Int, k: Int): IndexedSeq[Top] =
    require(k > 0, "the assistant must select at least one token")
    project(hidden, n)
    backend.top(scores, n, tied.rows, Math.min(k, tied.rows))
