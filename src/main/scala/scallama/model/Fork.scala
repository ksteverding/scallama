package scallama.model

/** A sequence of a model with recurrent state that begins with what another sequence has read
  * (docs/design.md, "Core design decisions", on copied prefixes).
  *
  * Such a model continues only from a mark where its state was kept. Up to that mark, keys,
  * values and the keys of an indexer's blocks are never written again, whatever the other
  * sequence does, so they are copied. The marked states are not written again either, so both
  * sequences hold them. A layer that keeps a ring of its window is written again when the other
  * sequence wraps around that ring, so the rows that the mark reads from the ring are kept
  * with the state.
  */
private[scallama] object Fork:
  /** Whether sequences of `model` can begin this way: each has its cache in one piece, and all of
    * it on one backend.
    */
  def possible(model: Transformer): Boolean =
    model.config.goesByStates && model.placement.isEmpty && model.backend.growsKv

  /** How many inputs of `prompt` `source` can give.
    *
    * It gives up to the last mark it has within the prefix that both sequences have in common,
    * but stops short of the last input, which is read for its scores.
    */
  def sharedPrefix(source: Transformer#Session, prompt: Array[Input], keys: collection.Map[SourceId, String]): Int =
    if source.position == 0 then 0
    else source.recurrentState.markWithin(source.history.boundPrefix(prompt, keys).min(prompt.length - 1))

  /** Brings a stowed source back even where no ring needs its rows until the copy itself. */
  def keeps(source: Transformer#Session, tokens: Int): Boolean =
    source.cache: Unit
    source.recurrentState.sharesMarks(tokens)

  /** How many inputs `session` has read since the last mark it made. */
  def unmarked(session: Transformer#Session): Int = session.position - session.recurrentState.lastMark

  /** Empties `target` and makes it hold the first `tokens` inputs of `prompt`, at a mark that
    * `source` has made. It holds none where there is no memory for the whole prompt, or for the
    * rows that the mark reads from rings that `source` has wrapped around. A copy that fails
    * leaves `target` empty and lets the error propagate.
    */
  def apply(model: Transformer)(source: model.Session, target: model.Session, prompt: Array[Input], tokens: Int, reserved: Boolean = false): Int =
    require(tokens > 0 && sharedPrefix(source, prompt, target.history.sourceKeys) >= tokens && source.recurrentState.markWithin(tokens) == tokens, s"$tokens inputs that ${source.position} positions do not give")
    // A short context has neither pooled keys nor an open block in its marks.
    val compatible = model.config.indexer.forall(ix => (source.contextSize > ix.exactUntil) == (target.contextSize > ix.exactUntil))
    if reserved then
      // Both caches are ready. Truncating the cache here could shrink it and lose the reservation.
      target.recurrentState.keepMarks(0)
      target.rewindToMark()
    else target.truncate(0): Unit
    if compatible && target.room(prompt.length) && keeps(source, tokens) then
      model.backend.copyKv(source.cache, target.cache, tokens)
      for from <- source.recurrentState.index; to <- target.recurrentState.index; part <- model.config.indexMemory(target.contextSize, tokens) do
        model.backend.remember(from, to, part)
      target.recurrentState.adopt(source.recurrentState, tokens)
      target.history.append(prompt.take(tokens))
      target.places ++= source.places.take(tokens)
      // Its own state is the marked state before the next pass.
      target.rewindToMark()
    target.position
