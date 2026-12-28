package scallama.sampling

import java.nio.charset.StandardCharsets

/** After a complete envelope, only white space (bounded as between JSON tokens), a stop
  * token or another native call is legal. The boundary can still be extended, so if the token
  * budget runs out there, the generation ends by length. The next call re-enters at the committed
  * header, so prose and reasoning cannot become a suffix.
  */
private[sampling] object RepeatedCalls:
  def apply(first: ByteState, opening: String, afterOpening: ByteState, tokenOnly: Boolean = false): ByteState =
    sealed trait Position extends ByteState:
      final def closed = false

    case class Call(state: ByteState) extends Position:
      def canStop = state.canStop
      def byte(b: Int): Option[Position] =
        state.byte(b).map(s => if s.closed then Opening(0, JsonState.Spacing.fresh) else Call(s))

    case class Opening(at: Int, run: JsonState.Spacing) extends Position:
      override def atCallEnd = at == 0
      def canStop = atCallEnd
      override def special(bytes: Array[Byte]): Option[OutputState] =
        if tokenOnly then Option.when(String(bytes, StandardCharsets.UTF_8) == opening)(Call(afterOpening))
        else step(bytes)
      def byte(b: Int): Option[Position] =
        if at == 0 && (b == ' ' || b == '\t' || b == '\n' || b == '\r') then run.next(b, 0).map(more => copy(run = more))
        else Option.when(!tokenOnly && opening(at) == b)(if at + 1 == opening.length then Call(afterOpening) else Opening(at + 1, run))

    Call(first)
