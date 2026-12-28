package scallama

/** What an engine can say of itself from any thread. `Ready` is the only state in which it
  * takes work. `Failed` is final and means that its thread cannot come back.
  */
enum EngineState:
  case Starting, Ready, Failed, Closed

  /** Whether the engine can take new work. */
  def ready: Boolean = this == Ready
