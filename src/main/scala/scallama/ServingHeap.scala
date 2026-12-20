package scallama

import scallama.backend.HeapMemory

/** The HTTP layer sees only the headroom it can claim. */
private[scallama] final class ServingHeap(reader: HeapMemory):
  export reader.{available, headroom}

private[scallama] object ServingHeap:
  val live = ServingHeap(HeapMemory.live)
