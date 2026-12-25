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
  /** Slots of a server that was not told how many. */
  val Slots = 4

  /** What the first prompt of a coding agent takes, with room for its answer: 13,500 tokens were
    * the longest among the agent programs of `docs/server.md`.
    */
  val AgentPrompt = 16384

  /** What is kept free for the scratch that grows with the passes, as beside experts (`cuda.ExpertCache.ScratchReserve`). */
  val Scratch: Long = 3L << 29

  /** The sizes of a model on a card.
    *
    * @param fixed    bytes of what cannot give way and is not on the card yet: nothing where `free` was read after the weights loaded
    * @param stage    bytes of what has to stay of what gives way: the experts of one layer, nothing for a dense model
    * @param lendable bytes of the rest of it, which conversations take as they grow
    * @param trained  the most positions the model takes
    * @param cache    bytes of the caches of so many positions in each of so many slots, which never falls as either grows
    */
  final case class Sizes(fixed: Long, stage: Long, lendable: Long, trained: Int, cache: (Int, Int) => Long)

  /** What the user named. */
  final case class Asked(context: Option[Int] = None, slots: Option[Int] = None)

  /** @param short whether even this does not fit with every slot full: only what was named, or the least there is
    * @param lends whether what can give way does so once the slots fill
    */
  final case class Choice(slots: Int, context: Int, short: Boolean, lends: Boolean)

  /** Bytes the caches may take of `beside`, which is free beside what cannot give way: all but
    * the scratch, and never less than half, which is what they had before this rule. `parts` are the
    * bytes of what came to the card after `beside` was read and stays there (an encoder of sound or
    * of images, a speaker, an assistant, a draft): the caches leave them as they leave the scratch.
    */
  def room(beside: Long, parts: Long = 0L): Long = if beside <= 0 then 0L else beside - Math.min(beside / 2, Scratch + Math.max(parts, 0L))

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

  def choose(free: Long, sizes: Sizes, asked: Asked = Asked()): Choice =
    val slots = asked.slots.getOrElse(Slots)
    val space = room(free - sizes.fixed - sizes.stage)
    val context = asked.context.getOrElse(longest(sizes.trained, slots, space)(sizes.cache))
    val caches = sizes.cache(context, slots)
    Choice(slots, context, short = caches > space, lends = sizes.lendable > 0 && caches > space - sizes.lendable)

  /** The same where slots may be given up for an agent's first prompt: the most slots, up to
    * `Slots`, that each hold `AgentPrompt` positions, and one where none does. Not what the engine
    * does: fewer slots change what requests together get, which is the owner's to decide (`TODO.md`).
    */
  def forAgents(free: Long, sizes: Sizes, asked: Asked = Asked()): Choice =
    if asked.slots.isDefined || asked.context.isDefined then choose(free, sizes, asked)
    else
      val goal = Math.min(AgentPrompt, sizes.trained)
      val choices = (Slots to 1 by -1).map(n => choose(free, sizes, Asked(slots = Some(n))))
      choices.find(c => !c.short && c.context >= goal).getOrElse(choices.last)
