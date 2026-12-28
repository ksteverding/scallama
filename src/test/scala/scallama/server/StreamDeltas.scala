package scallama.server

import scallama.{CompletionRequest, Prompt}
import scallama.tokenizer.ResponseReader

/** The pieces of one chat-completions stream, as deltas. */
private[server] object StreamDeltas:
  def output(request: CompletionRequest, makeReader: Prompt.Chat => ResponseReader, send: (ujson.Obj, String) => Unit): AnswerStream.StreamOutput =
    val sink = ChatEvents.DeltaSink()
    AnswerStream.StreamOutput(request, makeReader, (piece, _) => sink.write(piece, send))
