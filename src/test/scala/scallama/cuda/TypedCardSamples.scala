package scallama.cuda

import scallama.backend.MemoryUse
import scala.util.Try

/** The places for [[scallama.typed.TypedRules]] that can only be in this package (`TypedSamples`). */
private object TypedCardSamples:
  def swallowed(body: => Int): Int =
    try body
    catch case _: CudaError => 0 // FaultUnread
  def read(body: => Int): Int =
    try body
    catch case e: CudaError if !e.terminal => 0

  def dropped(card: Driver): Option[MemoryUse] = Try(card.memory).toOption // FaultDropped
  def told(card: Driver): Option[MemoryUse] = CudaError.optional(card.memory)
