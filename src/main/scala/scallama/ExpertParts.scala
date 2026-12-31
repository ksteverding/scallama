package scallama

import scallama.backend.{ExpertLoad, HostMemory}
import scallama.model.{ModelConfig, Transformer}
import SlotMemory.Reservation

/** Loads the experts beside the slots and what drafts for them, and says where they are. */
private object ExpertParts:
  enum Policy:
    case Flexible, RequireRoom, Resident

  object Policy:
    /** @param resident  whether something drafts that needs every expert on the card
      * @param automatic whether the engine chose a partner by itself, and can do without it
      */
    def of(resident: Boolean, automatic: Boolean): Policy =
      if resident then Resident else if automatic then RequireRoom else Flexible

  /** The scheduler already owns the first slot, and the draft has reserved its own growth.
    * The backend needs only the additional KV beyond those allocations and reservations.
    * Where not every expert fits next to them, the model takes its longer passes first.
    */
  def load(model: Transformer, target: Reservation, first: Long, draft: Option[LoadParts.Draft], policy: Policy): Option[ExpertLoad] =
    val more = Math.addExact(target.kv.more - first, draft.fold(0L)(d => d.growth(target.context) - d.reserved))
    val choice = LoadParts.component("resident experts") {
      if !model.backend.holdsExperts(more) then model.lengthenPasses()
      model.backend.prefetchAtLoad(more)
    }
    choice.foreach {
      case ExpertLoad.NoRoom(reason) if policy != Policy.Flexible => throw IllegalArgumentException(reason)
      case ExpertLoad.Fill(_) => ()
      case _ if policy == Policy.Resident => throw IllegalArgumentException("the prediction layer needs every expert on the card, and they do not all fit beside it")
      case _ => ()
    }
    choice

  def placementLine(choice: ExpertLoad, each: Int, context: Int, config: ModelConfig, grow: Boolean, bytes: => Long): String =
    // Both families report available host RAM before loading the weights.
    val line = if config.nemo.isDefined || config.lightning.isDefined then choice.line(each) else expertLine(choice, each, bytes)
    choice match
      case _ if grow && config.indexer.isEmpty && each < config.trainedContext =>
        s"$line. Use --context ${config.trainedContext} for the full model context."
      case ExpertLoad.Fill(_) if grow && each < context => s"$line. Use --context $context for a longer context."
      case _ => line

  def expertLine(choice: ExpertLoad, context: Int, fileBytes: => Long, hostRam: => Option[Long] = HostMemory.total): String =
    val ram = choice match
      case ExpertLoad.Fill(_) => None
      case _ => hostRam.filter(_ < fileBytes)
    choice.line(context) + ram.fold("")(bytes => f". Host RAM (${bytes / 1e9}%.1f GB) cannot hold the mapped model files (${fileBytes / 1e9}%.1f GB)")
