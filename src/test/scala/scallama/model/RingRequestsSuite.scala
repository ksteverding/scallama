package scallama.model

import scallama.{Fixtures, Inkling2Fixtures, PrefixForks}
import scallama.backend.{CpuBackend, WindowRows}
import scallama.gguf.GgufFile
import scala.collection.mutable
import scala.util.{Random, Using}

/** Requests in any order on a looped model whose layers keep rings of their window: passes that several share, places
  * marked, ways back, beginnings copied from another slot. Whatever came before, a slot's logits are those of its inputs read at once.
  */
class RingRequestsSuite extends munit.FunSuite:
  override val munitTimeout = scala.concurrent.duration.Duration(5, "min")
  private val Slots   = 3
  private val Context = 64

  /** Refuses the rows a place reads of a ring while `full`, and fails at the matrix product that `failing` counts down to. */
  private final class Faulty extends CpuBackend():
    var full    = false
    var asked   = Option.empty[() => Unit]
    var failing = Option.empty[Int]
    override private[scallama] def windowRows(cache: KvCache, end: Int): Option[WindowRows[KvCache]] =
      asked.foreach(_())
      if full then None else super.windowRows(cache, end)
    override def matmul(x: Buf, n: Int)(products: (Weight, Buf)*): Unit =
      if failing.contains(0) then
        failing = None
        throw Injected()
      failing = failing.map(_ - 1)
      super.matmul(x, n)(products*)
  private final class Injected extends RuntimeException("injected")

  private def looped(test: (Faulty, GgufFile) => Unit): Unit =
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny))(file => Using.resource(Faulty())(test(_, file)))

  private def session(model: Transformer, first: Int): model.Session = model.newSession(Context, paged = false, first = first, cuts = false, pages = false)

  for faults <- Seq(false, true) do
    test(s"random requests on three slots give what their inputs give alone, with faults: $faults") {
      looped { (cpu, file) =>
        val checks = LoopPassChecks[cpu.type](cpu, file)
        val counts = mutable.Map.empty[String, Int].withDefaultValue(0)
        for seed <- 1 to (if faults then 30 else 15) do
          val random = Random(seed)
          val batch  = 2 + random.nextInt(5)
          val model  = Transformer(cpu, file, maxBatch = batch)
          val slots  = IndexedSeq.fill(Slots)(session(model, 4 + random.nextInt(12)))
          val held   = Array.fill(Slots)(Vector.empty[Int])
          def token(): Int = random.nextInt(checks.c.vocabUnpadded)
          def read(): Unit =
            val lanes = random.shuffle(slots.indices.toList).take(1 + random.nextInt(Slots)).filter(slots(_).position < Context - 4)
            val parts = lanes.map(i => i -> Array.fill((1 + random.nextInt(4 * batch / lanes.size)).min(Context - 1 - slots(i).position))(token()))
            if faults && random.nextInt(5) == 0 then cpu.failing = Some(random.nextInt(40))
            if parts.nonEmpty then
              try
                for ((i, tokens), logits) <- parts.zip(model.evalTogether(parts.map((i, tokens) => slots(i) -> Input.tokens(tokens)))) do
                  held(i) ++= tokens
                  counts("compared") += 1
                  val error = Fixtures.relativeError(logits, checks.expected(held(i).toArray).logits.last)
                  assert(error < 1e-4, s"seed $seed, slot $i at ${held(i).length}: relative error $error")
              catch
                case _: Injected =>
                  counts("failed") += 1
                  parts.foreach((i, _) => held(i) = held(i).take(slots(i).position))
            cpu.failing = None
          def copy(to: Int): Unit =
            val from   = random.nextInt(Slots)
            val prompt = Input.tokens((held(from) ++ Vector.fill(3)(token())).take(Context - 1).toArray)
            val tokens = if from == to then 0 else Fork.gives(slots(from), prompt, slots(to).history.sourceKeys)
            if tokens > 0 then
              held(to) = held(from).take(Fork(model)(slots(from), slots(to), prompt, tokens))
              counts(if held(to).nonEmpty then "copied" else "refused") += 1
          try
            for _ <- 0 until 25 do
              cpu.full = faults && random.nextInt(6) == 0
              val slot = random.nextInt(Slots)
              random.nextInt(10) match
                case 0 | 1 | 2 | 3 | 4 => read()
                case 5 | 6             => if slots(slot).position > 0 then slots(slot).mark()
                case 7                 =>
                  slots(slot).truncate(random.nextInt(slots(slot).position + 1)): Unit
                  held(slot) = held(slot).take(slots(slot).position)
                  counts("back") += 1
                case _                 => copy(slot)
          finally slots.foreach(_.close())
        println(s"faults: $faults, ${counts.toSeq.sorted.map((what, n) => s"$what $n").mkString(", ")}")
        for what <- Seq("compared", "back", "copied") ++ Option.when(faults)("failed") do assert(counts(what) > 10, s"$what: ${counts(what)}")
        if faults then assert(counts("refused") > 0, "no copy was refused")
      }
    }

  test("a slot keeps the beginning it has where another, gone round its rings, cannot give its longer one") {
    looped { (cpu, file) =>
      val model = Transformer(cpu, file, maxBatch = 4)
      val both  = IndexedSeq.fill(2)(session(model, Context))
      try
        val Seq(source, target) = both: @unchecked
        val prompt = Input.tokens(Array.tabulate(50)(i => i % 7 + 1))
        target.eval(prompt.take(20)): Unit
        source.eval(prompt.take(45)): Unit
        source.mark()
        cpu.full = true
        val forks = PrefixForks[model.type](model)(mutable.Buffer.empty, _ => ())
        assertEquals(forks.borrow(target, prompt, 20, both), 20)
        assertEquals(target.position, 20)
        cpu.full = false
        // Memory runs out while the source is asked: it is not among those that a shortage gives back.
        val idle = mutable.Buffer[model.Session](source)
        cpu.asked = Some { () =>
          assert(!idle.contains(source), "the source could be given back for its own copy")
          throw scallama.cuda.CudaError("the rows of the source", outOfMemory = true)
        }
        assertEquals(PrefixForks[model.type](model)(idle, _ => ()).borrow(target, prompt, 20, both), 20)
        assertEquals((target.position, idle.toSeq), (20, Seq(source)))
        cpu.asked = None
        assertEquals(forks.borrow(target, prompt, 20, both), 45)
        assertEquals(target.position, 45)
      finally both.foreach(_.close())
    }
  }
