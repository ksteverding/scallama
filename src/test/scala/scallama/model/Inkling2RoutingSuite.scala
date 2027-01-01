package scallama.model

import scala.util.Using
import scallama.{CardSuite, Inkling2Fixtures, MadeUpGguf}
import scallama.backend.{CpuBackend, Routing}
import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.model.inkling2.Inkling2Ops

class Inkling2RoutingSuite extends CardSuite:
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  test("Inkling 2 breaks a tie in sigmoid shares by expert index even without a selection bias"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
      val config = ModelConfig.fromGguf(tiny)
      val shape  = config.looping.getOrElse(fail("expected a looped model"))
      // Keep the tiny model's shapes. Layer 0 has no bias and layer 1 has a bias of zero.
      val tensors = tiny.tensors.values.toSeq.filterNot(_.name == "blk.0.exp_probs_b.bias").map(t => MadeUpGguf.Tensor(t.name, t.shape.toSeq))
      MadeUpGguf.withFile(Nil, tensors) { file =>
        Using.resource(CpuBackend()) { cpu =>
          val layers = LoopWeights[cpu.type](cpu, file, shape).layers
          // Expert 2 wins outright. The next two scores differ by one float step.
          val scores = Array(1f, Math.nextUp(1f), 2f).padTo(shape.nExpert, 0f)
          assertEquals(Inkling2Ops.sigmoid(scores(0)), Inkling2Ops.sigmoid(scores(1)))
          def picks(i: Int) =
            val layer = layers(i)
            Routing.select(scores, 1, shape.nExpert, layer.used, config.expertRouting, layer.experts.choice)
          val zero   = picks(1)
          val absent = picks(0)
          assertEquals(zero.experts.toSeq, Seq(2, 0))
          assertEquals(absent.experts.toSeq, zero.experts.toSeq)
          assertEquals(absent.weights.toSeq, zero.weights.toSeq)
        }
      }
    }

  for card <- Seq(false, true) do
    test(s"a bias-free Inkling layer keeps the lower expert index at a sigmoid tie, CUDA=$card"):
      if card then assume(scallama.Fixtures.hasCuda, "needs CUDA")
      Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
        val config = ModelConfig.fromGguf(tiny)
        val shape = config.looping.get
        val dim = shape.nEmbd
        // Only expert zero can produce any output. Its first gate, up and down coefficients are one.
        val scores = Seq(1f, Math.nextUp(1f), 2f).padTo(shape.nExpert, 0f)
        // Exact CUDA routing can select Q4_0 experts on the device. Each nonzero row
        // starts with a block of scale one, a single one and 31 zeros.
        def expert(t: TensorInfo, rows: Seq[Int]) =
          val bytes = Array.fill(GgmlType.Q4_0.byteSize(t.elems).toInt)(0.toByte)
          rows.foreach { row =>
            val at = GgmlType.Q4_0.byteSize(row.toLong * t.cols).toInt
            bytes(at + 1) = 0x3c
            bytes(at + 2) = 0x89.toByte
            java.util.Arrays.fill(bytes, at + 3, at + 18, 0x88.toByte)
          }
          MadeUpGguf.Tensor(t.name, t.shape.toSeq, GgmlType.Q4_0, raw = bytes.toIndexedSeq)
        val tensors = tiny.tensors.values.toSeq.filterNot(_.name.endsWith("exp_probs_b.bias")).map { t =>
          t.name match
            case "blk.0.ffn_gate_inp.weight" =>
              MadeUpGguf.Tensor(t.name, t.shape.toSeq, f32 = scores.flatMap(s => Seq(s).padTo(dim, 0f)))
            case "blk.0.ffn_gate_up_exps.weight" => expert(t, Seq(0, shape.nFfExp(0)))
            case "blk.0.ffn_down_exps.weight" => expert(t, Seq(0))
            case name if name.endsWith("_exps.weight") => expert(t, Nil)
            case _ => MadeUpGguf.Tensor(t.name, t.shape.toSeq)
        }
        MadeUpGguf.withFile(Nil, tensors) { file =>
          val backend: scallama.backend.Backend =
            if card then scallama.cuda.CudaBackend(exact = true, situ = Some(shape.activation)) else CpuBackend()
          Using.resource(backend) { b =>
            val layer = LoopWeights[b.type](b, file, shape).layers(0)
            b.prefetch(0L)
            val in = b.alloc(dim)
            val out = b.alloc(dim)
            b.write(in, Array(1f).padTo(dim, 0f), dim)
            b.expertFfn(in, 1, layer.router, layer.experts, layer.used, shape.activation, config.expertRouting, out)
            val result = new Array[Float](dim)
            b.read(out, 0, result)
            if card then assert(b.expertCache.exists(_.chosen > 0), "expected routing on the device")
            assert(result.head > 0f, "expert zero was omitted")
          }
        }
      }

  test("the device estimate includes the zero bias supplied for a layer without one"):
    Using.resource(GgufFile.open(Inkling2Fixtures.tiny)) { tiny =>
      val config = ModelConfig.fromGguf(tiny)
      val tensors = tiny.tensors.values.toSeq.map(t => MadeUpGguf.Tensor(t.name, t.shape.toSeq))
      def bytes(weights: Seq[MadeUpGguf.Tensor]) = MadeUpGguf.withFile(Nil, weights) { file =>
        DeviceNeeds(file, None, config, 1, 8, _ => 0L).weights
      }
      assertEquals(bytes(tensors.filterNot(_.name == "blk.0.exp_probs_b.bias")), bytes(tensors))
    }
