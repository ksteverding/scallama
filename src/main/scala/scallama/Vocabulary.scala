package scallama

import scallama.model.ModelConfig
import scallama.tokenizer.Tokenizer

/** The tokenizer and the model's embedding table are one list of tokens. An ID that the model
  * can produce has to be one the tokenizer can read. Every ID that the tokenizer writes has
  * to have a row in the table. An encoder writes no ID of its own, causal or not, so its
  * table may keep rows past its vocabulary, as converted BERT and Nomic files do. A special
  * ID that its tokenizer writes may be one of those rows, and only the table's rows bound it. A decoder can
  * write any row of its logical vocabulary, so its tokenizer holds them all.
  */
private[scallama] object Vocabulary:
  def checked(config: ModelConfig, tokenizer: Tokenizer, embeddingRows: Int): Tokenizer =
    // Inkling 2 pads its table in the file. The model only loads the unpadded rows.
    val rows = embeddingRows.min(config.vocabSize)
    require(tokenizer.vocabSize <= rows,
      s"the tokenizer has ${tokenizer.vocabSize} entries, more than the model's embedding table of $rows rows")
    // An encoder's route reads no vocabulary logits. This holds for a causal BERT or Nomic
    // encoder and for a noncausal embedding model alike. Every ID its tokenizer writes only
    // indexes the embedding table.
    val encoder = config.architecture.textEncoder || !config.causal
    if !encoder then
      require(tokenizer.vocabSize >= config.vocabSize,
        s"the tokenizer has ${tokenizer.vocabSize} entries, fewer than ${config.architecture.id}'s vocabulary of ${config.vocabSize}")
    val vocabulary = if encoder then rows else config.vocabSize
    def inRange(id: Int, key: String): Unit =
      require(id >= 0 && id < vocabulary, s"$key is $id, outside the vocabulary of $vocabulary")
    if tokenizer.eosUsed then inRange(tokenizer.eos, tokenizer.eosKey)
    (tokenizer.endTokens - tokenizer.eos).foreach(inRange(_, "tokenizer.ggml.eos_token_ids"))
    tokenizer.bos.zip(tokenizer.bosKey).foreach((id, key) => inRange(id, key))
    tokenizer.closing.zip(tokenizer.closingKey).foreach((id, key) => inRange(id, key))
    tokenizer.unknown.foreach(inRange(_, "tokenizer.ggml.unknown_token_id"))
    tokenizer.requireByteFallback()
    tokenizer
