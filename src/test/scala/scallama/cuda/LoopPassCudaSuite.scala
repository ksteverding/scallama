package scallama.cuda

import scallama.{CardSuite, Device, Fixtures, Inkling2Fixtures, SoftCard}
import scallama.gguf.GgufFile
import scallama.model.{LoopPassChecks, LoopPassSuite}
import scallama.model.inkling2.Inkling2Config
import scala.concurrent.duration.*
import scala.util.Using

/** The engine's pass through the tiny looped model on the card: the checks of
  * `model.LoopPassSuite`, every visit of every layer and the logits against the reference pass
  * and against what llama.cpp printed. Skipped where there is no card.
  *
  * Float32 throughout in exact mode, which is held to all of them. Without it products and
  * caches are in half precision, and the tiny model makes about one choice of experts in a
  * hundred by less than a thousandth: measured, the visits of 40 rows differed by up to 1.7e-3
  * until a row chose by 1.1e-4, and by 0.46 from that visit on. So the fast mode is held to the
  * reference on the copy of the model whose bias decides every choice
  * (`Inkling2Fixtures.decided`), row by row, and what it chooses by is checked apart
  * (`LoopCudaSuite`).
  */
class LoopPassCudaSuite extends CardSuite:
  // The first run on a card compiles its kernels.
  override val cardLimit = 10.minutes

  /** @param decided whether the copy of the model is read whose bias decides, and the reference held to it
    * @param experts what the card has room for of the experts, by name and in bytes, where that is not all of them
    */
  private def checked(name: String, exact: Boolean, decided: Boolean, tolerance: Double, experts: Option[(String, GgufFile => Long)] = None)(check: LoopPassChecks[?] => Double): Unit =
    val title = s"$name${experts.fold("")((pool, _) => s", $pool on the card")}, exact: $exact"
    test(title) {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(GgufFile.open(if decided then Inkling2Fixtures.decided else Inkling2Fixtures.tiny)) { file =>
        val bounds = Inkling2Config.fromGguf(file).map(_.activation).toOption
        Using.resource(CudaBackend(exact = exact, situ = bounds, expertCacheBytes = experts.map((_, room) => room(file)))) { gpu =>
          val error = check(LoopPassChecks[gpu.type](gpu, file, if decided then 0.5f else 0f))
          println(f"$title: $error%.3g${experts.fold("")(_ => s", ${gpu.expertCache}")}")
          assert(error < tolerance, f"a difference of $error%.3g")
          // The pool was too small for them all, so some came from elsewhere.
          experts.foreach(_ => assert(gpu.expertCache.forall(_.hitRatio < 1.0), s"every expert was on the card: ${gpu.expertCache}"))
        }
      }
    }

  for (name, printed, check) <- LoopPassSuite.checks do
    checked(name, exact = true, decided = false, 1e-3)(check)
    // What llama.cpp printed is of the model as it is, in prompts of a few rows that choose by 5.6e-4 or more.
    checked(name, exact = false, decided = !printed, if printed then 2e-4 else 1e-2)(check)

  // Proposals are checked on a card alone. Batches of eight rows leave a layer with a window a ring of 15 positions:
  // the check is made behind them, and the sequence goes back to a place of the check, which the rings hold, and
  // to the mark before, which has kept its rows. A check of several rows is as many plain steps, to the last bit.
  for exact <- Seq(true, false) do
    checked("a check of proposals behind the rings leaves a sequence at a place it kept, and as plain steps do", exact, decided = !exact, Double.MinPositiveValue) { c =>
      val checks = for known <- Seq(0, 1, 3); proposed <- Seq(1, 4, 7 - known).distinct; kept <- Seq(0, proposed / 2, proposed).distinct yield (known, proposed, kept)
      c.drafted(c.tokens(60, 40), at = 41, back = 19, maxBatch = 8)(SoftCard.spread(3, checks))
    }

  /** The bytes of all the experts of the file. */
  private def experts(file: GgufFile): Long = file.tensors.values.filter(_.name.contains("_exps")).map(_.data.byteSize()).sum

  /** The bytes of the experts one token uses in a layer: the least room the engine takes for experts (`ExpertPools.minimum`). */
  private def ofOneToken(file: GgufFile): Long =
    val shape = Inkling2Config.fromGguf(file).fold(fail(_), identity)
    experts(file) / (shape.nLayer * shape.nExpert) * shape.nExpertUsed.max

  // Experts that are not on the card, as a long conversation leaves them that took their memory: they are
  // chosen by the same bias and gated alike wherever they are computed.
  private val pools = Seq[(String, GgufFile => Long)]("the experts of one token" -> ofOneToken, "half of the experts" -> (experts(_) / 2))
  private val lent  = for (name, printed, check) <- LoopPassSuite.checks if !printed; pool <- pools; exact <- Seq(true, false) yield (name, check, pool, exact)
  for (name, check, pool, exact) <- SoftCard.spread(3, lent) do
    checked(name, exact, decided = !exact, if exact then 1e-3 else 1e-2, Some(pool))(check)

  test("the engine loads a looped model on the card and goes on from a text like the reference") {
    assume(Fixtures.hasCuda, "needs CUDA")
    assertEquals(Inkling2Fixtures.continued(Device.Cuda, "hello world", 8), Inkling2Fixtures.continuedByReference(Device.Cpu, "hello world", 8))
  }

  /** Packs the matrices and experts of a tiny looped GGUF to Q8_0 so CUDA uses its integer
    * projection and on-device expert routing paths (as real Inkling 2 models do).
    */
  private def packedQ8(file: GgufFile)(run: GgufFile => Unit): Unit =
    import java.lang.foreign.ValueLayout
    import java.nio.{ByteBuffer, ByteOrder}
    import scallama.MadeUpGguf
    import scallama.gguf.{GgmlType, TensorInfo}
    def eights(t: TensorInfo): Seq[Byte] =
      val out = ByteBuffer.allocate(GgmlType.Q8_0.byteSize(t.elems).toInt).order(ByteOrder.LITTLE_ENDIAN)
      for block <- t.data.toArray(ValueLayout.JAVA_FLOAT_UNALIGNED).grouped(32) do
        val scale = (block.map(_.abs).max / 127f).max(1e-30f)
        out.putShort(java.lang.Float.floatToFloat16(scale))
        block.foreach(v => out.put(Math.round(v / scale).toByte))
      out.array.toIndexedSeq
    def packable(t: TensorInfo): Boolean =
      (t.name.endsWith("_exps.weight") && t.shape.last % 32 == 0) ||
        (t.shape.length == 2 && t.shape(1) % 32 == 0 && (t.name.matches("blk\\.\\d+\\.attn_(q|k|v|rel|sink_proj|gate|output|k_conv_proj|v_conv_proj)\\.weight") || t.name == "output.weight"))
    val tensors = file.tensors.values.map { t =>
      if packable(t) then MadeUpGguf.Tensor(t.name, t.shape, GgmlType.Q8_0, raw = eights(t))
      else MadeUpGguf.Tensor(t.name, t.shape, t.tpe, raw = t.data.toArray(ValueLayout.JAVA_BYTE).toIndexedSeq)
    }
    MadeUpGguf.withFile(file.metadata.toSeq.map((key, value) => key -> MadeUpGguf.meta(value)), tensors.toSeq)(run)

  test("a backend whose kernels do not have the bounds of the model's gate refuses its experts, packed ones too") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(GgufFile.open(Inkling2Fixtures.decided)) { raw =>
      packedQ8(raw) { file =>
        Using.resource(CudaBackend(exact = false)) { gpu =>
          val model = scallama.model.Transformer(gpu, file, maxBatch = 8)
          gpu.prefetch(0L)
          val refused = intercept[IllegalArgumentException](model.newSession(16).eval(scallama.model.Input.tokens(Array(10))))
          assert(refused.getMessage.contains("kernels were compiled for"), refused.getMessage)
        }
      }
    }
  }

  test("a model that mixes more saved blocks than the kernels read is refused by name when it is loaded") {
    assume(Fixtures.hasCuda, "needs CUDA")
    import scallama.MadeUpGguf.Meta
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
      LoopPassSuite.changed(tiny) { case (key @ "inkling2_loop.attn_res.block_size", _) => key -> Meta.Num(1) } { file =>
        val bounds = Inkling2Config.fromGguf(file).map(_.activation).toOption
        Using.resource(CudaBackend(exact = true, situ = bounds)) { gpu =>
          val refused = intercept[IllegalArgumentException](scallama.model.Transformer(gpu, file, maxBatch = 8))
          assert(refused.getMessage.contains("saved blocks"), refused.getMessage)
        }
      }
    }
  }

  // Batches of four rows leave a layer with a window a ring of 11 positions: 44 steps go round it four times. The
  // step at a seam is walked and the three behind it are written down anew, so seven of a round's eleven are given
  // ahead: 4 before the first seam and 7 in each of the three rounds that the steps complete.
  for (requests, batch, steps, ahead) <- Seq((1, 16, 7, 2), (4, 16, 7, 2), (1, 4, 44, 25), (4, 4, 44, 25)) do
    test(s"looped decode steps use ahead-of-host CUDA graphs with zero misses and match direct GPU logits, requests: $requests, steps: $steps in batches of $batch") {
      assume(Fixtures.hasCuda, "needs CUDA")
      Using.resource(GgufFile.open(Inkling2Fixtures.decided)) { raw =>
        packedQ8(raw) { file =>
          val bounds = Inkling2Config.fromGguf(file).map(_.activation).toOption
          Using.resource(CudaBackend(exact = false, foresight = false, situ = bounds)) { direct =>
            Using.resource(CudaBackend(exact = false, foresight = true, situ = bounds)) { gpu =>
              val directModel    = scallama.model.Transformer(direct, file, maxBatch = batch)
              val gpuModel       = scallama.model.Transformer(gpu, file, maxBatch = batch)
              direct.prefetch(0L)
              gpu.prefetch(0L)
              val directSessions = Seq.fill(requests)(directModel.newSession(64))
              val gpuSessions    = Seq.fill(requests)(gpuModel.newSession(64))
              val prompt         = scallama.model.Input.tokens(Array(10, 20, 30))
              directModel.evalTogether(directSessions.map(_ -> prompt)): Unit
              gpuModel.evalTogether(gpuSessions.map(_ -> prompt)): Unit
              val tokens = Seq.tabulate(steps)(step => 40 + 10 * (step % 20))
              for (tok, step) <- tokens.zipWithIndex do
                val inputs   = (0 until requests).map(r => scallama.model.Input.tokens(Array((tok + r) % 250)))
                val expected = directModel.evalTogether(directSessions.zip(inputs))
                val actual   = gpuModel.evalTogether(gpuSessions.zip(inputs))
                for r <- 0 until requests do
                  val err = Fixtures.relativeError(actual(r), expected(r))
                  assert(err < 1e-5, s"requests=$requests step=$step lane=$r relative error $err")
              val foreseen = gpu.foreseenPasses.getOrElse(fail("missing foreseen counts"))
              println(s"looped ahead-of-host foresight (requests=$requests, steps=$steps, batch=$batch): $foreseen")
              assert(foreseen.launched >= ahead && foreseen.repeated == 0, s"expected $ahead ahead-of-host graph hits or more without repeats, got $foreseen")
            }
          }
        }
      }
    }

  test("a missed ahead-of-host pass restores recurrent state before retrying") {
    assume(Fixtures.hasCuda, "needs CUDA")
    Using.resource(CudaBackend(exact = true)) { gpu =>
      val state   = gpu.memory(2, scallama.backend.MemorySize(0, 64))
      val cache   = gpu.kvCache(scallama.backend.KvLayout.dense(16, Seq(32)))
      val initial = Fixtures.randomVector(128, 901)
      val delta   = Fixtures.randomVector(128, 902)
      val dBuf    = gpu.alloc(128)
      val sBuf    = CudaBackend.DevBuf(state.inputs, Some(128L))
      gpu.write(dBuf, delta, 128)
      gpu.write(sBuf, initial, 128)
      // Steps 0..2 record 1 add/step (3 adds); step 3 launches ahead (1 add), misses on the 2nd add,
      // restores state to after-step-2 (3 adds), and retries both adds -> 5 adds total, not 6.
      for step <- 0 to 3 do
        gpu.launchEarly("rec", Seq(cache -> step), () => (), Seq(state)) {
          gpu.add(sBuf, dBuf, 128)
          if step == 3 then gpu.add(sBuf, dBuf, 128)
        }
      val actual = new Array[Float](128)
      gpu.read(sBuf, 0, actual)
      val expected = Array.tabulate(128)(i => initial(i) + 5f * delta(i))
      assert(Fixtures.relativeError(actual, expected) < 1e-5)
      assertEquals(gpu.foreseenPasses, Some(scallama.backend.EarlyLaunches(1L, 1L)))
    }
  }
