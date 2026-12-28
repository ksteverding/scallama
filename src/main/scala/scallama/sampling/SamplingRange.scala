package scallama.sampling

/** A sampling value that the sampler cannot take, and what the sampler requires instead.
  * The check is in one place for the command line and the HTTP API, so a client and a user
  * are told the same. `field` is the request field's name; the command line names its own
  * option.
  */
enum SamplingRange(val field: String, val requirement: String):
  case Temperature extends SamplingRange("temperature", "a finite number at or above 0 that a 32-bit float holds (about 1.4e-45 to 3.4e38)")
  case TopK        extends SamplingRange("top_k", s"a whole number from 0 to ${Int.MaxValue}")
  case TopP        extends SamplingRange("top_p", "a finite number from 0 to 1 that a 32-bit float holds")
  case MinP        extends SamplingRange("min_p", "a finite number from 0 to 1 that a 32-bit float holds")

  /** One sentence: the parameter as the caller spells it, what it requires, and the value given. */
  def refused(name: String, shown: String): String = s"$name must be $requirement, and $shown was given"

object SamplingRange:
  /** The first of these values the sampler cannot take, if there is one. A temperature of zero
    * means the likeliest token. A top-p of zero keeps the first candidate. A min-p of zero turns
    * min-p off, and a top-k of zero applies no top-k limit. The values are the ones the caller
    * gave, before they are narrowed to the float and integer the sampler keeps.
    */
  def of(temperature: Double, topK: Double, topP: Double, minP: Double): Option[SamplingRange] =
    if !temperature.isFinite || temperature < 0 || !representable(temperature) then Some(SamplingRange.Temperature)
    else if !topP.isFinite || topP < 0 || topP > 1 || !representable(topP) then Some(SamplingRange.TopP)
    else if !minP.isFinite || minP < 0 || minP > 1 || !representable(minP) then Some(SamplingRange.MinP)
    else if !topK.isFinite || topK < 0 || topK > Int.MaxValue || topK != Math.rint(topK) then Some(SamplingRange.TopK)
    else None

  /** Whether a positive value stays positive when the sampler keeps it as a float. One that
    * rounds to zero would take the likeliest token instead of the distribution asked for.
    */
  private def representable(value: Double): Boolean =
    val narrow = value.toFloat
    narrow.isFinite && (value == 0.0 || narrow != 0f)
