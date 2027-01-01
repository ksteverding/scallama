package scallama.sampling

import java.lang.Long.reverseBytes

/** The seed of a request that draws the numbers of `Random(n)`. Some scenarios are written for them: which
  * token comes, and which draft is refused. It undoes the mixing of `Sampler.random`, step by step backwards.
  */
object DrawnAs:
  // The factor of `byteswap64`. Each step of Newton's method doubles the bits of its inverse that are right, from three on.
  private val factor  = 0x9e3775cd9e3775cdL
  private val inverse = Iterator.iterate(factor)(x => x * (2 - factor * x)).drop(5).next()

  def apply(n: Long): Some[Long] = Some(reverseBytes(n * inverse) * inverse)
