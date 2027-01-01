package scallama.cuda

import scallama.properties.Draw
import scala.util.Try

/** What the expert pools plan has to fit together on the card, whatever the sizes: the pools in whole pages, the
  * workspace beside them, the address tables that pools filled by use take later, and the code that a library loads.
  * A plan that forgets one of them is found on a card that is nearly full, and by its user.
  */
class PlannedPoolsSuite extends munit.FunSuite:
  private val Cases = 20000

  test("the pools, their workspace, their tables and the library's code fit together") {
    val planned = (1 to Cases).count { number =>
      val draw  = Draw(number)
      val page  = draw.pick(Seq(4L << 10, 64L << 10, 2L << 20))
      val sizes = Seq.tabulate(draw.between(1, 3)) { pool =>
        val count = draw.between(4, 512)
        ExpertPools.Size(256L * draw.between(1, 16384), count, draw.between(1, count.min(16)), Seq.fill(draw.between(1, 24))(pool))
      }
      val code    = draw.pick(Seq(0L, Cublas.LibraryCodeAllowance))
      val payload = sizes.map(s => s.bytes * s.count).sum
      val floor   = ExpertPools.minimum(sizes)
      // Around what the pools take, where a page more or less decides.
      val free    = draw.pick(Seq(floor, payload)) + code + page * draw.between(0, 200)
      val cap     = Option.when(draw.chance(70))(floor + (draw.below(1000) / 1000.0 * (free - floor)).toLong)
      val outstanding = draw.between(0, 256).toLong << 20
      val stage   = sizes.map(s => s.bytes * s.count).max
      Try(ExpertPools.slots(sizes, stage, free, outstanding, cap, code, page)).toOption.exists { slots =>
        val left    = free - sizes.zip(slots).map((size, n) => ExpertCache.rounded(size.bytes * n, page)).sum
        val pending = sizes.zip(slots).collect { case (size, n) if n == size.count => size.layers.map(_ => size.count) }.flatten
        val tables  = pending.map(n => ExpertCache.rounded(n * 8L, page)).sum
        def named   = s"case $number: $sizes, page $page, free $free, outstanding $outstanding, cap $cap, code $code: slots $slots leave $left"
        // Without a cap the plan keeps the scratch reserve, and the first request finds out whether the rest is enough.
        val asked   = ExpertPools.work(left, outstanding, stage)
        val offers  = Try(ExpertPools.workspaceOrShortage(asked, code, page, pending.iterator)).toOption
        val room    = asked - (if code > 0 then code + tables else 0L)
        assert(offers.isDefined || room < 2 * page, s"$room bytes are left and none are offered. $named")
        offers.foreach(sizes => assert(sizes.head + code + (if code > 0 then tables else 0L) <= left, s"a workspace of ${sizes.head} and tables of $tables. $named"))
        offers.isDefined
      }
    }
    assert(planned > Cases / 4, s"only $planned of $Cases cases came to a plan")
  }
