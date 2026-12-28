package scallama.backend

import scallama.gguf.GgmlType

/** Storage for attention keys and values. `Native` is the backend's own precision (float16 on
  * the device, float32 on the processor or for exact inference), `Q8` blocks of 32 bytes and a
  * half-float scale. `Auto` is the engine's choice: the 8-bit cache where the context it would
  * give the model does not fit the device in the native precision and nothing asked for needs
  * that (`KvWanted`), the native one otherwise.
  */
enum KvCacheType(val id: String):
  case Auto   extends KvCacheType("auto")
  case Native extends KvCacheType("native")
  case Q8     extends KvCacheType("q8")

object KvCacheType:
  def parse(id: String): Either[String, KvCacheType] =
    values.find(_.id == id).toRight(s"unknown KV cache type '$id' (choose auto, native or q8)")

  /** The 8-bit cache stores its rows in the blocks of the file format Q8_0. */
  private[backend] val BlockValues: Int = GgmlType.Q8_0.blockElems
  private[backend] val BlockBytes: Int  = GgmlType.Q8_0.blockBytes

  // A streamed layer can store on the processor and query on the card. Only rotate
  // heads with whole quantization blocks that fit the device's fused head kernels.
  private[scallama] val MaxPreparedWidth = 512
  private[scallama] def rotatesQ8(dim: Int): Boolean = dim > 0 && dim <= MaxPreparedWidth && dim % BlockValues == 0

  /** Each row starts a new block, including when its final block is only partly used. */
  private[scallama] def q8RowBytes(width: Int): Long = Math.ceilDiv(width.toLong, BlockValues.toLong) * BlockBytes
