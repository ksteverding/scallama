package scallama

import scallama.tokenizer.Tokenizer

/** The log probability of a token the model chose, and the `k` it rated most likely. */
final case class TokenLogProb(token: Int, text: String, bytes: Array[Byte], logProb: Double, top: Seq[Alternative])

object TokenLogProb:
  def of(tokenizer: Tokenizer, token: Int, logProb: Double, top: Seq[(Int, Double)]): TokenLogProb =
    TokenLogProb(token, textOf(tokenizer, token), tokenizer.bytes(token), logProb, top.map(alt(tokenizer)))

  private def alt(tokenizer: Tokenizer)(entry: (Int, Double)): Alternative =
    Alternative(entry._1, textOf(tokenizer, entry._1), tokenizer.bytes(entry._1), entry._2)

  private def textOf(tokenizer: Tokenizer, token: Int): String = tokenizer.decode(Seq(token))

final case class Alternative(token: Int, text: String, bytes: Array[Byte], logProb: Double)
