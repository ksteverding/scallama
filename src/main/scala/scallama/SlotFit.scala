package scallama

import scallama.backend.Footprint
import scallama.model.SessionCache
import scala.annotation.tailrec

/** What the engine gives its slots where it chooses: one rule for every card and every kind of
  * model, as a function of numbers alone, so that tests cover all cards at once.
  *
  * Each slot gets the longest context, up to what the model was trained for, that all slots can
  * fill at once next to what cannot free its memory: the weights, one layer's experts and the
  * scratch. The other experts and decoded copies of weights can free their memory, and they
  * keep it until conversations need it. So that memory shortens no context, and no context
  * moves a layer or an expert before it is used.
  *
  * Three things follow: a larger card never chooses less; a slot and a context that were named
  * are kept as named; and the caches of all slots, full, are within what the card has.
  */
private[scallama] object SlotFit:
  /** The bytes the caches may take out of `beside`, which is the free memory next to what cannot
    * free its memory. The result leaves out the scratch, and is never less than half of `beside`,
    * which is what they had before this rule. `parts` are the bytes of what came to the card
    * after `beside` was read and stays there (an encoder of sound or of images, a speaker, an
    * assistant, a draft, what a recurrent model remembers of each sequence). The caches leave
    * them as they leave the scratch.
    */
  def room(beside: Long, parts: Long = 0L): Long = if beside <= 0 then 0L else beside - Math.min(beside / 2, Footprint.ScratchReserve + Math.max(parts, 0L))

  /** The longest context for each of `slots` whose caches take at most `room`, in steps of
    * `Footprint.Step`. If none fits, it returns the least context size, or all the model takes
    * where that is less.
    */
  def longest(trained: Int, slots: Int, room: Long)(cache: (Int, Int) => Long): Int =
    val least = Math.min(trained, SessionCache.First)
    def fits(n: Int) = cache(n, slots) <= room
    @tailrec def search(low: Int, high: Int): Int =
      if low == high then low * Footprint.Step
      else
        val middle = high - (high - low) / 2
        if fits(middle * Footprint.Step) then search(middle, high) else search(low, middle - 1)
    if fits(trained) then trained
    else if !fits(least) then least
    else search(least / Footprint.Step, trained / Footprint.Step).max(least)
