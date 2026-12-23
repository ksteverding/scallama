package scallama

object HeapRestartProbe:
  def main(args: Array[String]): Unit = HeapRestart.atBoundary {
    args.headOption.getOrElse("demand") match
      case "demand" =>
        HeapRestart.demand(need = 12L << 30, limit = 6L << 30, hostFree = Some(20L << 30),
          message = "the heap is too small", refusal = "the heap is too small: refused")
      case "short-host" =>
        HeapRestart.demand(need = 12L << 30, limit = 6L << 30, hostFree = Some(10L << 30),
          message = "the heap is too small", refusal = "the heap is too small: refused")
      case other => throw IllegalArgumentException(s"unknown probe mode '$other'")
    println("continued")
  }
