package scallama.typed

import scallama.Sizes

/** A sample for the rule about code that reads model files, which it knows by the name of its source. */
private final case class SampleConfig(heads: Int, width: Int):
  def values: Int  = heads * width // FileProduct
  def checked: Int = Sizes.elements(heads, width)
  def bytes: Long  = heads.toLong * width
  def pairs: Int   = heads * 2
