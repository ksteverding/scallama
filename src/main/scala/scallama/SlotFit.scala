package scallama

import scallama.backend.Footprint
import scallama.model.SessionCache

/** What the engine gives its slots where it chooses: one rule for every card and every kind of
  * model, as a function of numbers alone, so that it is tested for all cards at once.
  *
  * Each slot gets the longest context, up to what the model was trained for, that all slots can
  * fill at once beside what cannot give way: the weights, one layer's experts and the scratch.
  * What can give way (the other experts, decoded copies of weights) has that memory until
  * conversations need it, so it shortens no context, and no context moves a layer or an expert
  * before it is used.
  *
  * What follows from it: a larger card never chooses less; a slot and a context that were named
  * are kept as named; and the caches of all slots, full, are within what the card has.
  */
private[scallama] object SlotFit:
  /** Bytes the caches may take of `beside`, which is free beside what cannot give way: all but
    * the scratch, and never less than half, which is what they had before this rule. `parts` are the
    * bytes of what came to the card after `beside` was read and stays there (an encoder of sound or
    * of images, a speaker, an assistant, a draft): the caches leave them as they leave the scratch.
    */
  def room(beside: Long, parts: Long = 0L): Long = if beside <= 0 then 0L else beside - Math.min(beside / 2, Footprint.ScratchReserve + Math.max(parts, 0L))

  /** The longest context of each of `slots` whose caches take `room` at most, in steps of
    * `Footprint.Step`; the least a context has, or all the model takes where that is less, if none does.
    */
  def longest(trained: Int, slots: Int, room: Long)(cache: (Int, Int) => Long): Int =
    val least = Math.min(trained, SessionCache.First)
    def fits(n: Int) = cache(n, slots) <= room
    @scala.annotation.tailrec def search(low: Int, high: Int): Int =
      if low == high then low * Footprint.Step
      else
        val middle = high - (high - low) / 2
        if fits(middle * Footprint.Step) then search(middle, high) else search(low, middle - 1)
    if fits(trained) then trained
    else if !fits(least) then least
    else search(least / Footprint.Step, trained / Footprint.Step).max(least)
