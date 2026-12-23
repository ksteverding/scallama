package scallama

import scallama.backend.KvPages
import scallama.model.{Input, Transformer}

/** Shares only committed whole pages. All histories belong to this model and are read on
  * its scheduler thread. Borrowers evaluate their final input in their own slot.
  */
private final class PrefixReuse[M <: Transformer & Singleton](val model: M) extends Prefixes[M]:
  private val block = KvPages.BlockSize

  def borrow(target: model.Session, prompt: Array[Input], kept: Int, slots: Iterable[model.Session]): Int =
    val limit = prompt.length - 1
    val next = (kept / block + 1) * block
    if limit < next then kept
    else
      // A slot only donates to the salt of the history it holds: another client's salt gets
      // nothing of its pages, however well the prompts match.
      val donors = slots.iterator.filter(s => (s ne target) && s.position >= next && s.history.cacheSalt == target.history.cacheSalt)
      val best = donors.map(s => s -> (Math.min(limit, s.history.boundPrefix(prompt, target.history.sourceKeys)) / block * block)).maxByOption(_(1))
      best.filter(_(1) > kept).fold(kept) { (source, tokens) =>
        target.borrow(source, prompt, tokens)
        tokens
      }

  /** The oldest cold reader produces the shared pages. A follower can advance as soon as
    * its prompt diverges, or if the producer departs before completing the next page.
    * A leader counts only for a follower with the same cache_salt: a leader of another salt
    * never lends its pages, so waiting for it only delays the follower and leaks timing.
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
