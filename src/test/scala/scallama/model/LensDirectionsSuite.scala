package scallama.model

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.backend.CpuBackend

/** Verifies shared Jacobian/logit-lens directions (`LensDirections`): single-pass batched
  * transpose products, exact algebraic parity with full Jacobian-lens logits and control
  * z-scores, and sharing with `LensSteering`.
  */
class LensDirectionsSuite extends munit.FunSuite:
  private def withTempDir[A](use: Path => A): A =
    val dir = Files.createTempDirectory("scallama-ldir")
    try use(dir)
    finally Using.resource(Files.walk(dir))(_.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_)))

  private def writeLens(path: Path, target: Long, width: Long)(matrices: Tensor*): Path =
    val metadata = Seq(
      "general.architecture"   -> Meta.Str("jlens"),
      "jlens.target_layer"     -> Meta.Unsigned(target),
      "jlens.embedding_length" -> Meta.Unsigned(width),
    )
    Files.write(path, MadeUpGguf.bytes(metadata, matrices))

  test("transposeMultiplyAll matches single-vector transposeMultiply bit-for-bit on F16 and F32") {
    withTempDir { dir =>
      val dim = 12
      val mat = Array.tabulate(dim * dim)(i => ((i * 23 % 31) - 15) * 0.125f)
      val path = writeLens(dir.resolve("j.gguf"), target = 2, width = dim)(
        MadeUpGguf.half("jlens.blk.0.weight", Seq(dim, dim), mat),
        Tensor("jlens.blk.1.weight", Seq(dim, dim), f32 = mat.toIndexedSeq),
      )
      val us = IndexedSeq(
        Array.tabulate(dim)(i => (i + 1) * 0.2f),
        Array.tabulate(dim)(i => if i % 2 == 0 then 0f else (i - 5) * -0.35f),
        Array.tabulate(dim)(i => Math.sin(i.toDouble * 0.7).toFloat),
      )
      Using.resource(JacobianLens.open(path).toOption.get) { lens =>
        for layer <- Seq(0, 1) do
          val tensor = lens.matrix(layer).get
          val batch  = LensDirections.transposeMultiplyAll(tensor, us, dim)
          assertEquals(batch.length, us.length)
          for k <- us.indices do
            val single = LensDirections.transposeMultiply(tensor, us(k), dim)
            assertEquals(batch(k).toSeq.map(java.lang.Float.floatToRawIntBits), single.toSeq.map(java.lang.Float.floatToRawIntBits), s"layer $layer vec $k")
      }
    }
  }

  test("raw directions recover exact Jacobian-lens logits (up to rms(J_l h)) and exact control z-scores") {
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = 26, trained = 64) { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      val dim    = config.dim
      val last   = config.layers - 1
      val prompt = Input.tokens(Array(1, 3, 0, 5, 2))
      val mat0   = Array.tabulate(dim * dim)(i => ((i * 17 % 29) - 14) * 0.0625f)
      val mat1   = Array.tabulate(dim * dim)(i => ((i * 13 % 23) - 11) * 0.0625f)
      withTempDir { dir =>
        val lensPath = writeLens(dir.resolve("j.gguf"), target = last, width = dim)(
          MadeUpGguf.half("jlens.blk.0.weight", Seq(dim, dim), mat0),
          MadeUpGguf.half("jlens.blk.1.weight", Seq(dim, dim), mat1),
        )
        Using.resources(CpuBackend(), JacobianLens.open(lensPath).toOption.get) { (cpu, lens) =>
          val model   = Transformer(cpu, gguf)
          val watched = Seq(4, 9, 15)
          val ctrls   = (16 until 26).toIndexedSeq
          val layers  = Seq(0, 1, last)
          val dirs    = LensDirections.raw(gguf, Some(lens), watched ++ ctrls, layers, dim)

          val taps    = layers.map(LensTap(_, prompt.length - 1)).toIndexedSeq
          val saved   = scala.collection.mutable.Map.empty[Int, Array[Float]]
          val observe: LensResiduals.Observe = (tap, stream, values) =>
            if stream == 0 then saved(tap.layer) = values.clone()
          val (_, logitsPerLayer) = model.lensPass(model.newSession(64), prompt, taps, matrices = Some(lens), residuals = Some(observe)) { (_, tap, logits) =>
            tap.layer -> logits.clone()
          }
          val byLayer = logitsPerLayer.toMap

          for layer <- layers do
            val h      = saved(layer)
            val logits = byLayer(layer)
            // Compute exact rms(J_l h) (or rms(h) at target layer) to check the scaling identity.
            val z = lens.matrix(layer).fold(h)(m => JacobianLens.multiplyHost(m, IndexedSeq(h), IndexedSeq(0), dim))
            val rms = Math.sqrt(z.map(v => v.toDouble * v.toDouble).sum / dim + config.normEps)
            for tok <- watched do
              val pred = LensDirections.projection(dirs.raw(layer, tok).get, h) / rms * config.logitScale
              assertEqualsDouble(pred, logits(tok).toDouble, 1e-4, s"layer $layer tok $tok")
            // Control-normalized z-score cancels rms(J_l h) and logitScale exactly.
            val ctrlLogits = ctrls.map(logits(_).toDouble)
            val meanL      = ctrlLogits.sum / ctrlLogits.length
            val stdL       = Math.sqrt(ctrlLogits.map(x => (x - meanL) * (x - meanL)).sum / ctrlLogits.length)
            val ctrlDirs   = ctrls.map(dirs.raw(layer, _).get)
            for tok <- watched do
              val exactZ = (logits(tok).toDouble - meanL) / stdL
              val probeZ = LensDirections.controlZScore(dirs.raw(layer, tok).get, ctrlDirs, h)
              assertEqualsDouble(probeZ, exactZ, 1e-4, s"z-score layer $layer tok $tok")
        }
      }
    }
  }

  test("LensSteering.prepare uses the exact same unit directions as LensDirections") {
    SlidingWindowFixture.modelFile(31, everywhere = true, assistant = true, vocabulary = 26, trained = 64) { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      val dim    = config.dim
      val last   = config.layers - 1
      val mat    = Array.tabulate(dim * dim)(i => ((i * 19 % 23) - 11) * 0.125f)
      withTempDir { dir =>
        val lensPath = writeLens(dir.resolve("j.gguf"), target = last, width = dim)(
          MadeUpGguf.half("jlens.blk.0.weight", Seq(dim, dim), mat),
        )
        Using.resource(JacobianLens.open(lensPath).toOption.get) { lens =>
          val steering = LensSteering(Some(3), target = 7, IndexedSeq(0, last), strength = 0.05f)
          val prepared = LensSteering.prepare(gguf, lens, steering, dim)
          val shared   = LensDirections.raw(gguf, Some(lens), Seq(3, 7), Seq(0, last), dim)
          for layer <- Seq(0, last) do
            val expected = LensDirections.unitDiff(shared.unit(layer, 7).get, shared.unit(layer, 3).get)
            assertEquals(prepared.directions(layer).toSeq.map(java.lang.Float.floatToRawIntBits),
              expected.toSeq.map(java.lang.Float.floatToRawIntBits), s"layer $layer")
        }
      }
    }
  }
