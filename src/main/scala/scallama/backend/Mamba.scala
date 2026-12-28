package scallama.backend

/** Mamba-2 shares one pair of state vectors, B and C, among adjacent heads. Each channel
  * within a head has its own row of the state matrix. The direct scan holds up to 128
  * elements of that row, and the convolution keeps three raw inputs per channel.
  */
final case class MambaShape(inner: Int, heads: Int, state: Int, groups: Int, kernel: Int):
  require(inner > 0 && heads > 0 && groups > 0 && inner % heads == 0 && heads % groups == 0,
    s"Mamba cannot divide ssm.inner_size=$inner evenly into ssm.time_step_rank=$heads heads in ssm.group_count=$groups groups")
  require(state > 0 && state <= 128, s"unsupported Mamba ssm.state_size=$state")
  require(kernel == 4, s"unsupported Mamba ssm.conv_kernel=$kernel")
  private val width = inner + 2L * groups * state
  require(width * kernel <= Int.MaxValue && inner.toLong * state <= Int.MaxValue, "Mamba dimensions too large")

  val headDim: Int = inner / heads
  val groupDim: Int = inner / groups
  /** The convolution sees only x, B and C. In the projected row, the gate z comes before them,
    * and the time logits come after them.
    */
  val mixedDim: Int = width.toInt
  val projected: Int = inner + mixedDim + heads
  val memory: MemorySize = MemorySize(inner * state, (kernel - 1) * mixedDim)

/** The weights between the projections. The taps and bias are per convolved channel. The time
  * bias, signed decay coefficient and skip are per head. The gain is per output channel.
  */
final case class MambaWeights[W](taps: W, bias: W, dtBias: W, a: W, d: W, gain: W)
