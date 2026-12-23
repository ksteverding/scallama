package scallama.model

import scala.util.Using
import scallama.backend.{Backend, CpuBackend, GrownKv, KvCacheType, KvLayout, LendingWorth, MemorySize}
import scallama.cuda.{CudaBackend, CudaError}
import scallama.gguf.GgufFile

/** A sequence that begins with what another has read (`Fork`) goes on as that one would from the same place, to the bit. */
class ForkSuite extends munit.FunSuite with TinyRecurrentFiles:
  private val backends = Seq[(String, Boolean, () => Backend)](
    ("the processor", false, () => CpuBackend()),
    ("the processor in 8 bits", false, () => CpuBackend(KvCacheType.Q8)),
    ("a card in 16 bits", true, () => CudaBackend()),
    ("a card in 32 bits", true, () => CudaBackend(exact = true)),
    ("a card in 8 bits", true, () => CudaBackend(kvCacheType = KvCacheType.Q8)),
  )

  // Qwen4's indexer reads the 32 tokens it chooses, in blocks of 4: 22 is in a block of what is read whole, 43 in one beyond it.
  for (kind, file) <- files; (device, card, backendOf) <- backends; pictured <- Seq(false, true).take(if kind == "short convolution" then 1 else 2) do
    test(s"a sequence of $kind that begins where another was marked reads on as that one does from there, on $device${if pictured then ", behind a picture" else ""}") {
      assume(!card || scallama.Fixtures.hasCuda, "no CUDA device")
      file { gguf =>
        Using.resource(backendOf()) { backend =>
          val model   = Transformer(backend, gguf, maxBatch = 64)
          val picture = SourceId(1, Reading.InOrder)
          val rows    = Rows(Array.tabulate(9 * model.config.inputWidth)(k => (0.05 * Math.sin(0.37 * k)).toFloat), columns = 3)
          val sources: Sources = _ => rows
          def session() = model.newSession(256, paged = false, first = 16, cuts = false, pages = false)
          for at <- Seq(22, 43) do
            val common = said(1, 6) ++ (if pictured then Array.tabulate(9)(Input.row(picture, _)) else said(2, 9)) ++ said(3, at - 15)
            val (one, two) = (common ++ said(4, 30), common ++ said(5, 25))
            /** Reads the first prompt, marked where the prompts part, and some of an answer. */
            def begun() =
              val made = session()
              made.history.bindSources(Map(picture -> "picture"))
              read(made, one.take(at), sources)(17, at)
              made.mark()
              read(made, one.drop(at), sources)(9, one.length - at)
              made.mark()
              read(made, said(6, 3), sources)(1, 2, 3)
              made
            val (source, wound, alone) = (begun(), begun(), begun())
            val fork = session()
            // What the slot held before is gone.
            read(fork, said(7, 50))(20, 50)
            fork.mark()
            read(fork, said(8, 4))(4)
            fork.history.bindSources(Map(picture -> "picture"))
            assertEquals(Fork.gives(source, two, fork.history.sourceKeys), at)
            assertEquals(Fork(model)(source, fork, two, at), at)
            assertEquals(fork.position -> fork.commonPrefix(two), at -> at)
            assertEquals(wound.truncate(at), at)
            def goesOn(of: Transformer#Session) = read(of, two.drop(at), sources)(5, two.length - at) ++ read(of, said(9, 3), sources)(1, 2, 3)
            val expected = goesOn(wound)
            assertEquals(goesOn(fork), expected)
            // The source never noticed.
            assertEquals(read(source, said(10, 6), sources)(1, 6), read(alone, said(10, 6), sources)(1, 6))
            // It can be given back: the place is the fork's as well.
            source.close()
            val next = session()
            next.history.bindSources(Map(picture -> "picture"))
            assertEquals(Fork(model)(fork, next, two, at), at)
            assertEquals(goesOn(next), expected)
            assertEquals(fork.truncate(at), at)
            assertEquals(goesOn(fork), expected)
            Seq(wound, alone, fork, next).foreach(_.close())
        }
      }
    }

  test("a prompt with another picture in the same place gets nothing behind it") {
    Using.resource(GgufFile.open(tiny)) { gguf =>
      Using.resource(CpuBackend()) { backend =>
        val model   = Transformer(backend, gguf, maxBatch = 64)
        val source  = model.newSession(256)
        val picture = SourceId(1, Reading.InOrder)
        val prompt  = said(1, 6) ++ Array.tabulate(9)(Input.row(picture, _)) ++ said(3, 10)
        source.history.bindSources(Map(picture -> "a cat"))
        for end <- Seq(6, prompt.length - 1) do
          source.eval(prompt.slice(source.position, end), _ => Rows(new Array[Float](9 * model.config.inputWidth), columns = 3))
          source.mark()
        assertEquals(Fork.gives(source, prompt, Map(picture -> "a cat")), prompt.length - 1)
        assertEquals(Fork.gives(source, prompt, Map(picture -> "a dog")), 6)
      }
    }
  }

  for (what, lost) <- Seq("without memory for its prompt" -> false, "whose copy fails" -> true) do test(s"a sequence $what begins empty and reads for itself, and the other is as it was") {
    RecurrentModelFile.file(delta = true, context = 256) { gguf =>
      val refuses = java.util.concurrent.atomic.AtomicBoolean(false)
      val backend = new CpuBackend():
        override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int): GrownKv[KvCache] =
          if refuses.get && !lost then GrownKv(cache, None) else super.grownKv(cache, wanted, rows)
        override private[scallama] def copyKv(from: KvCache, to: KvCache, rows: Int): Unit =
          super.copyKv(from, to, rows / 2)
          if refuses.get && lost then throw CudaError("the copy")
          super.copyKv(from, to, rows)
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, gguf, maxBatch = 64)
        def session() = model.newSession(256, paged = false, first = 48, cuts = false, pages = false)
        val (source, fork) = (session(), session())
        val prompt = said(1, 60)
        source.eval(prompt.take(40)): Unit
        source.mark()
        fork.eval(said(2, 9)): Unit
        refuses.set(true)
        if lost then intercept[CudaError](Fork(model)(source, fork, prompt, 40)): Unit else assertEquals(Fork(model)(source, fork, prompt, 40), 0)
        assertEquals(fork.position, 0)
        refuses.set(false)
        val expected = session().eval(prompt).toList
        assertEquals(fork.eval(prompt).toList, expected)
        assertEquals(source.eval(prompt.drop(40)).toList, { val alone = session(); alone.eval(prompt.take(40)): Unit; alone.eval(prompt.drop(40)).toList })
      }
    }
  }

  test("a slot without the memory to begin anew says so, and not that it could not be used when it was asked again") {
    Using.resource(GgufFile.open(tiny)) { gguf =>
      val short = java.util.concurrent.atomic.AtomicBoolean(false)
      val backend = new CpuBackend():
        // Experts want what a sequence does not use, so an emptied cache goes back to its first size.
        override private[scallama] def lendingWorth(bytes: Long) = Some(LendingWorth(1e9, 1.0))
        override def memory(layers: Int, size: MemorySize): Memory =
          if short.get then throw CudaError("the index", outOfMemory = true) else super.memory(layers, size)
      Using.resource(backend) { backend =>
        val model = Transformer(backend, gguf, maxBatch = 64)
        val (source, target) = (model.newSession(256), model.newSession(256, paged = false, first = 16, cuts = false, pages = false))
        val prompt = said(1, 60)
        read(source, prompt)(43)
        source.mark()
        read(target, said(7, 50))(50)
        short.set(true)
        val forks = scallama.PrefixForks[model.type](model)(scala.collection.mutable.ArrayBuffer.empty, _ => ())
        intercept[ContextOverflow](forks.borrow(target, prompt, 0, Seq(source, target)))
        // With memory again the slot is as good as a new one.
        short.set(false)
        assertEquals(target.truncate(0), 0)
        assertEquals(forks.borrow(target, prompt, 0, Seq(source, target)), 43)
        Seq(source, target).foreach(_.close())
      }
    }
  }
