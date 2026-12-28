package scallama

import scallama.backend.KvPages
import scallama.model.{Input, Transformer}

/** Shares only whole pages that have been committed. All histories belong to this model and
  * are read on its scheduler thread. A borrower evaluates its final input in its own slot.
  */
private final class PrefixReuse[M <: Transformer & Singleton](val model: M) extends Prefixes[M]:
  private val block = KvPages.BlockSize

  def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int =
    val limit = prompt.length - 1
    val next = (kept / block + 1) * block
    if limit < next then kept
    else
      // A slot gives pages only to a request with the same salt as the history it holds.
      // Another client's salt gets none of its pages, however well the prompts match.
      val donors = slots.iterator.filter(s => (s ne target) && s.position >= next && s.history.cacheSalt == target.history.cacheSalt)
      val best = donors.map(s => s -> (Math.min(limit, s.history.boundPrefix(prompt, target.history.sourceKeys)) / block * block)).maxByOption(_(1))
      best.filter(_(1) > kept).fold(kept) { (source, tokens) =>
        target.borrow(source, prompt, tokens)
        tokens
      }

  /** The oldest request that is still reading its prompt produces the shared pages. A follower
    * can go on as soon as its prompt differs from the producer's, or if the producer leaves
    * before finishing the next page. Only a leader with the same cache_salt counts for a
    * follower. A leader with another salt never lends its pages, so waiting for it would only
    * delay the follower and leak timing.
    */
  def ready(job: Job, slot: model.Session, earlier: Iterator[Job], slots: Iterable[model.Session]): Boolean =
    if job.completionTokens > 0 || job.pendingCount <= 1 then true
    else
      val prompt = job.prompt.inputs
      val before = slot.position
      val kept = borrow(slot, prompt, before, slots)
      if kept > before then
        job.resumePrompt(kept)
        job.cached += kept - before
      val next = (kept / block + 1) * block
      next >= prompt.length || !earlier.exists { leader =>
        val other = leader.prompt.inputs
        leader.request.cacheSalt == job.request.cacheSalt &&
        leader.completionTokens == 0 && other.length >= next && Input.samePrefix(prompt, other, next)
      }
