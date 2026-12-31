package scallama.model

import java.nio.file.{Files, Path}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using
import scallama.backend.{CpuBackend, DeltaMemory, ExpertRouting, MemorySize, SquaredExperts}
import scallama.gguf.{Dequant, GgmlType, GgufFile, TensorInfo}
import scallama.tokenizer.{ChatTemplate, Tokenizer}

class LightningStoreSuite extends munit.FunSuite:
  private val prefix = "nemotron_h_moe."
  private val header = Path.of("target/fetched/store/prefix.gguf")

  test("the store directory has 52 target blocks and a combined attention and expert block") {
    import GgmlType.*
    LightningFiles.store { file =>
      val tensors = file.storedTensors.values
      assertEquals(tensors.size, 417)
      assertEquals(tensors.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(F32 -> 243, Q5_0 -> 116, Q4_K -> 31, Q8_0 -> 26, BF16 -> 1))
      assertEquals(tensors.iterator.map(_.data.byteSize()).sum, 25422842624L)
      val prediction = tensors.filter(_.name.startsWith("blk.52."))
      assertEquals(prediction.size, 16)
      assertEquals(prediction.iterator.map(_.data.byteSize()).sum, 1158818816L)
      assertEquals(file[Int](prefix + "block_count"), 53)
      assertEquals(file[Int](prefix + "nextn_predict_layers"), 1)
      assertEquals(file[IArray[Int]](prefix + "attention.head_count_kv").last, 2)
      assertEquals(file[IArray[Int]](prefix + "feed_forward_length").last, 1856)
      assertEquals(file.tensor("blk.52.ffn_gate_inp.weight").tpe, BF16)
    }
  }

  test("the store's prediction layer reads all sixteen blk.52 tensors in the file's formats") {
    LightningFiles.store { file =>
      val weighted = ArrayBuffer.empty[String]
      val expertCalls = ArrayBuffer.empty[(String, String, String)]
      val biasValues = ArrayBuffer.empty[Array[Float]]
      val lentWhole = java.util.concurrent.atomic.AtomicBoolean(true)
      val backend = new CpuBackend():
        override private[scallama] def expertsBorrow = true
        override private[scallama] def expertsLentWhole = lentWhole.get()
        override def alloc(elems: Int): Buf = Array.emptyFloatArray
        override def memory(layers: Int, size: MemorySize): Memory = DeltaMemory(IArray.empty, IArray.empty)
        override def weight(t: TensorInfo): Weight =
          weighted += t.name
          CpuBackend.Matrix.mapped(t)
        override private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, choice: TensorInfo, used: Int,
            routing: ExpertRouting): SquaredExperts[Buf, Weight] =
          expertCalls += ((up.name, down.name, choice.name))
          biasValues += Dequant.all(choice)
          (_, _, _, _, _) => ()
      Using.resource(backend) { cpu =>
        val model = Transformer(cpu, file, maxBatch = 8, positions = 64)
        val layer = PredictionLayer[model.type](model, 64)
        assertEquals((layer.most, layer.present), (PredictionLayer.Most, true))
        // While conversations have the place of experts it rests. The engine still names it as its drafter.
        lentWhole.set(false)
        assertEquals((layer.most, layer.present), (0, true))
        layer.giveBack(): Unit
        assert(!layer.present)
      }
      val names = file.storedTensors.keysIterator.filter(_.startsWith("blk.52.")).toSet
      assertEquals(names.size, 16)
      val direct = weighted.iterator.filter(_.startsWith("blk.52.")).toSet
      val viaExperts = expertCalls.iterator
        .flatMap((up, down, bias) => Iterator(up, down, bias))
        .filter(_.startsWith("blk.52.")).toSet
      assertEquals(direct ++ viaExperts, names)
      val bias = "blk.52.exp_probs_b.bias"
      if !direct.contains(bias) then
        val at = expertCalls.indexWhere((_, _, name) => name == bias)
        assert(at >= 0, s"$bias was not read")
        assert(biasValues(at).sameElements(Dequant.all(file.tensor(bias))))
    }
  }

  if Files.isRegularFile(header) then
    test("the local store header agrees with the fixture and selects Lightning chat") {
      def directory(file: GgufFile) = file.storedTensors.valuesIterator.map(_.toString).toVector
      LightningFiles.storeHeader(header) { actual =>
        assertEquals(actual.metadata.size, 49)
        LightningFiles.store { fixture =>
          assertEquals(directory(fixture), directory(actual))
          for (key, value) <- fixture.metadata do
            if key.endsWith(".head_count_kv") || key.endsWith(".feed_forward_length") then
              assertEquals(fixture[IArray[Int]](key).toList, actual[IArray[Int]](key).toList, key)
            else assertEquals(value, actual.metadata(key), key)
        }
        val tokenizer = Tokenizer.fromGguf(actual)
        assertEquals(tokenizer.vocabSize, 131072)
        val marks = List("</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
        assertEquals(marks.map(tokenizer.specialToken), List(2, 10, 11, 12, 13).map(Some(_)))
        val template = ChatTemplate.select(actual[String]("general.architecture"), tokenizer.specialToken(_).isDefined)
        assert(template.exists(_.thinksUnasked))
      }
    }

    test("the processor opens the real header and plans only the target weights") {
      import scallama.{Device, Engine, EngineOptions}
      LightningFiles.storeHeader(header) { file =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 64)
        scala.util.Using.resource(Engine.load(file.path.toString, options)) { engine =>
          assertEquals(engine.config.trainedContext, 1048576)
          assertEquals(engine.config.layers, 52)
          assertEquals(engine.config.recurrent.count(identity), 23)
          assertEquals(engine.config.kvWidths.count(_ > 0), 6)
          assertEquals(engine.weightBytes, 24264023808L)
          assertEquals(scallama.PromptEncoder.stopTokens(engine.template, engine.tokenizer), Set(2, 11))
          assert(engine.supportsTools)
          assert(!engine.speculating)
          // Holes read as zero. This exercises all the storage formats without model weights.
          val top = engine.nextTokenLogProbs(scallama.Prompt.Raw("x"), 1).fold(e => fail(e.toString), identity)
          assertEqualsDouble(top.head._2, -Math.log(131072.0), 1e-6)
        }
      }
    }
