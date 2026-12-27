package scallama.model

import scallama.backend.{CpuBackend, KeptAfter, MemorySize}
import scallama.gguf.GgufFile
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}
import scala.util.Using

/** The places a sequence of a model with recurrent state can go back to, which several sequences hold together. */
class LayerMemorySuite extends munit.FunSuite with TinyRecurrentFiles:
  private class Counting extends CpuBackend():
    val there = AtomicInteger()
    override def memory(layers: Int, size: MemorySize): Memory = { there.incrementAndGet(); super.memory(layers, size) }
    override def releaseMemory(memory: Memory): Unit =
      there.decrementAndGet()
      clear(memory) // what is read after it was given back shows

  test("a failed copy into a larger index gives it back and leaves the old keys for a retry") {
    val failure = IllegalStateException("index copy failed")
    val faulty = new Counting:
      private val once = AtomicBoolean(true)
      override def remember(from: Memory, to: Memory): Unit =
        super.remember(from, to)
        if once.getAndSet(false) then throw failure
    Using.resource(faulty) { backend =>
      Using.resource(GgufFile.open(tiny)) { file =>
        val states = LayerMemory[backend.type](backend, ModelConfig.fromGguf(file), context = 64, first = 8)()
        val before = backend.there.get
        val old = states.index.get
        old.inputs(0)(0) = 7f
        assert(intercept[IllegalStateException](states.room(16)) eq failure)
        assert(states.index.get eq old)
        assertEquals(old.inputs(0)(0), 7f)
        assertEquals(backend.there.get, before)
        assert(states.room(16))
        assert(states.index.get ne old)
        assertEquals(states.index.get.inputs(0)(0), 7f)
        assertEquals(backend.there.get, before)
        states.release()
        assertEquals(backend.there.get, 0)
      }
    }
  }

  /** What a sequence remembers is one number here, everywhere. */
  private final class Remembering[B <: Counting & Singleton](val backend: B, config: ModelConfig):
    val history = SessionHistory(SessionCache.layout(config, 8, 8)(32))
    val states  = LayerMemory[backend.type](backend, config)()
    def set(value: Float): Unit = states.live.get.planes.foreach(java.util.Arrays.fill(_, value))
    def mark(at: Int, value: Float): Unit =
      set(value)
      states.mark(at, history)
    def back(to: Int): Set[Float] =
      states.keepMarks(to)
      states.windBack(): Unit
      states.restore()
      states.live.get.planes.flatMap(_.toSeq).toSet

  test("two sequences hold one marked state, and what one does with it leaves the other's as it was") {
    RecurrentModelFile.file(delta = true) { file =>
      Using.resource(Counting()) { backend =>
        val config = ModelConfig.fromGguf(file)
        val source = Remembering[backend.type](backend, config)
        source.mark(4, 1f)
        source.mark(9, 2f)
        def fork(end: Int): Remembering[backend.type] =
          val made = Remembering[backend.type](backend, config)
          made.states.adopt(source.states, end)
          made
        val before = backend.there.get
        val (one, two, three) = (fork(9), fork(12), fork(8))
        // The state each sequence works on is its own; the marked ones are there once.
        assertEquals(backend.there.get, before + 3)
        assertEquals(Seq(one, two, three).map(_.states.lastMark), Seq(9, 9, 4))
        assertEquals(source.states.markWithin(8) -> source.states.markWithin(3), 4 -> 0)
        assertEquals(Seq(one, two, three).map(f => f.back(f.states.lastMark)), Seq(Set(2f), Set(2f), Set(1f)))
        // One goes on until its shared places make room, one winds back past a shared place, and the source is given back.
        for i <- 0 until 5 do one.mark(12 + i, 10f + i)
        assertEquals(two.back(5), Set(1f))
        two.mark(6, 5f)
        source.states.release()
        assertEquals(one.back(9), Set(2f))
        assertEquals(one.back(4), Set(1f))
        assertEquals(two.back(6), Set(5f))
        assertEquals(three.back(4), Set(1f))
        Seq(one, two, three).foreach(_.states.release())
        assertEquals(backend.there.get, 0)
      }
    }
  }

  test("the places of a check that is not decided are the sequence's own, and what was decided is as good as any other place") {
    RecurrentModelFile.file(delta = true) { file =>
      Using.resource(Counting()) { backend =>
        val config = ModelConfig.fromGguf(file)
        val source = Remembering[backend.type](backend, config)
        source.mark(4, 1f)
        // A pass from there read five tokens, and kept what it remembered after the first and the third.
        val lent = Vector(1 -> 2f, 3 -> 3f).map { (rows, value) =>
          val state = backend.memory(config.recurrent.count(identity), config.memory.get)
          state.planes.foreach(java.util.Arrays.fill(_, value))
          KeptAfter(rows, state)
        }
        source.set(4f)
        source.states.checkedFrom(4, lent)
        def fork(end: Int) =
          val made = Remembering[backend.type](backend, config)
          made.states.adopt(source.states, end)
          made
        assertEquals((source.states.places, source.states.markWithin(9)), (Seq(4), 4))
        assertEquals(Seq(5, 7, 9).flatMap(source.states.at(_, 9)), Nil)
        assertEquals(fork(9).states.lastMark, 4)
        // Three of the tokens stay.
        assertEquals(source.back(8), Set(3f))
        source.states.settle()
        assertEquals(source.states.at(7, 7).map(_.planes.flatMap(_.toSeq).toSet), Some(Set(3f)))
        source.states.mark(7, source.history)
        lent.foreach(kept => backend.releaseMemory(kept.state))
        val after = fork(9)
        assertEquals((after.states.lastMark, after.back(7)), (7, Set(3f)))
      }
    }
  }
