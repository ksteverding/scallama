package scallama.cuda

import scallama.backend.DeltaShape

/** NemoChonk's recurrent mixer, from the projected rows to the input of attn_output. One
  * call advances one sequence of one layer. Its raw convolution history and its rectangular
  * matrix per head are the only values kept between calls.
  */
private[cuda] final class NemoDelta(kernels: Kernels, memory: DeviceMemory):
  import Kernels.{blocks, Warp}
  import NemoDelta.*

  private val module = kernels.load("nemo_delta.cu")
  private val convolve = module.kernel("nemo_delta_conv")
  private val prepare = module.kernel("nemo_delta_prepare")
  private lazy val prepareBounded = module.kernel("nemo_delta_prepare_bounded")
  private val rule = module.kernel("nemo_delta_rule")
  private val finish = module.kernel("nemo_delta_finish")

  // The convolved vectors and the four coefficients per head can be reused after each strip of rows.
  private val scratch = memory.scratch(replace = true)

  /** All buffers hold floats. The three raw rows of history are ordered oldest first. Each row
    * of p holds queries, three sets of keys and three sets of values. In keys, values and
    * beta, steps come before heads. State is indexed by head, then value, then key.
    */
  def run(shape: Shape, rows: Int, history: DevPtr, state: DevPtr, p: DevPtr, conv: DevPtr,
          alpha: DevPtr, beta: DevPtr, a: DevPtr, bias: DevPtr, gate: DevPtr, gain: DevPtr, out: DevPtr): Unit =
    require(rows >= 0, "negative recurrent row count")
    if rows > 0 then
      import shape.*
      val bytes = (width + 4L * heads) * 4L
      val strip = Math.clamp(ScratchBytes / bytes, 1, rows.min(MaxRows))
      val mixed = scratch(strip * bytes)
      val coeff = mixed.floats(strip.toLong * width)
      for first <- 0 until rows by strip do
        val n = strip.min(rows - first)
        val head = first.toLong * heads
        val output = out.floats(head * values)
        convolve.launch(blocks(width, 256), 1, 256)(p.floats(first.toLong * width), conv, history, mixed, width, n)
        if decayMin < 0f then
          prepareBounded.launch(heads, n, 4 * Warp)(mixed, alpha.floats(head), beta.floats(3 * head), a, bias, coeff, heads, keys, values, decayMin)
        else
          prepare.launch(heads, n, 4 * Warp)(mixed, alpha.floats(head), beta.floats(3 * head), a, bias, coeff, heads, keys, values)
        rule.launch(blocks(heads * values, 4), 1, 4 * Warp)(mixed, coeff, state, output, heads, keys, values, n)
        finish.launch(heads, n, 64)(output, gate.floats(head * values), gain, heads, values)

private[cuda] object NemoDelta:
  private val ScratchBytes = 32L << 20
  private val MaxRows = 256

  def dimensions(shape: DeltaShape, eps: Float): Shape =
    require(shape.updates == 3 && shape.kernel == 4 && shape.keyHeads == shape.valueHeads &&
      !shape.sigmoidGate && shape.decayMin.isFinite && shape.decayMin <= 0f && eps == 1e-5f,
      "unsupported NemoChonk delta rule")
    Shape(shape.keyHeads, shape.headDim, shape.valueHeadDim, shape.decayMin)

  final case class Shape(heads: Int, keys: Int, values: Int, decayMin: Float = 0f):
    require(heads > 0 && keys > 0 && keys <= 128 && values > 0 && values <= 64 && decayMin.isFinite && decayMin <= 0f,
      "invalid NemoChonk recurrent head dimensions")
    val width: Int = Math.multiplyExact(heads, 4 * keys + 3 * values)
