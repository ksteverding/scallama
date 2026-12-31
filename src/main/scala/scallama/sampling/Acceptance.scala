package scallama.sampling

/** A rejection supplies the correction. An accepted proposal needs no further draw. */
private[scallama] object Acceptance:
  def matching(token: Int, drawn: Int): Option[Int] = Option.unless(token == drawn)(drawn)

  /** Record the comparison before drawing a correction, as the split model's gate expects. */
  inline def sampled(sampler: Sampler, token: Int, p: Distribution, q: Distribution)(inline note: Boolean => Unit): Option[Int] =
    val accepted = sampler.uniform() * q.prob(token) < p.prob(token)
    note(accepted)
    Option.unless(accepted)(sampler.drawExcess(p, q))
