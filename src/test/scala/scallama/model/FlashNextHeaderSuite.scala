package scallama.model

import java.io.RandomAccessFile
import scala.util.Using
import scallama.backend.{CpuBackend, DeltaShape}
import scallama.gguf.{Dequant, GgmlType, GgufFile}
import scallama.gguf.GgmlType.{F8_E4M3, IQ2_S, IQ2_XXS, IQ4_NL, NVFP4, Q2_0, Q4_0, Q5_0, Q8_0}

class FlashNextHeaderSuite extends munit.FunSuite:
  private final case class Layout(id: String, parts: Int, stored: Int, table: GgmlType, q5Down: Int)

  for layout <- Seq(
    Layout("ista", 2, 1224, IQ4_NL, q5Down = 0),
    Layout("next2", 3, 1224, IQ4_NL, q5Down = 0),
    Layout("next", 4, 1224, IQ4_NL, q5Down = 33),
    Layout("nextq4", 1, 1224, Q5_0, q5Down = 24),
    Layout("nextnl", 2, 1056, Q4_0, q5Down = 0),
    Layout("nvfp4", 3, 1512, Q8_0, q5Down = 0),
    Layout("nextnv", 2, 1513, F8_E4M3, q5Down = 0),
    Layout("nextbf", 4, 1545, F8_E4M3, q5Down = 0),
    Layout("nextq8", 4, 1545, F8_E4M3, q5Down = 0),
  ) do test(s"Qwen3.8 Flash Next maps all 48 layers and the ${layout.table} n-gram table (${layout.id})") {
    BigHeaders.open(layout.id) { file =>
      assertEquals(file.files.size, layout.parts)
      assertEquals(file.storedTensors.size, layout.stored)
      if layout.id == "nextnl" then
        val stored = file.storedTensors.keys
        assertEquals(stored.count(_.endsWith(".attn_qkv_gate.weight")), 36)
        assertEquals(stored.count(_.endsWith(".ssm_beta_alpha.weight")), 36)
        assertEquals(stored.count(_.endsWith("_down_inject.weight")), 96)
        assertEquals(file.tensors.size, 1224)
      assertEquals(file[String]("tokenizer.ggml.pre"), "qwen35")
      checkExperts(file, layout)
      val c = ModelConfig.fromGguf(file)
      assertEquals(c.architecture, Architecture.Qwen4)
      assertEquals((c.layers, c.dim, c.heads, c.vocabSize, c.trainedContext), (48, 2560, 24, 248320, 262144))
      assertEquals(c.streams, Some(StreamShape(4, 320)))
      assertEquals(c.indexer, Some(IndexerShape(4, 128, 2048, 4)))
      assertEquals(c.delta, Some(DeltaShape(16, 48, 128, 4, sigmoidGate = true)))
      assertEquals(c.recurrent.toSeq, Seq.tabulate(48)(i => i % 4 != 3))
      assertEquals(c.experts, Some(ExpertShape(512, 10, 640)))
      assertEquals(file[Int]("qwen4exp.expert_shared_feed_forward_length"), 640)
      val n = c.ngrams.get
      assertEquals((n.layer, n.heads, n.width, n.rows), (1, 16, 160, 320001446))
      // A bigram and a trigram hashed separately with the published multipliers and moduli.
      assertEquals(n.rowsOf(IndexedSeq(198, 151644, 248045)).toSeq, Seq(15156760, 34451054, 46381761, 73642354,
        96526335, 111308175, 133937649, 144962740, 168825616, 194470035, 204331992, 231954225, 241582260, 271858628, 295428232, 314355747))
      BigHeaders.weights(file, c) { w =>
        if NextToken.present(file) then checkDraft(w, file, c)
        val streams = w.streamed.get
        val table = streams.table.get
        assertEquals((table.tpe, table.rows, table.cols), (layout.table, 320001536, 160))
        val last = Array.fill(160)(Float.NaN)
        Dequant.row(table, n.rows - 1, last)
        assert(last.forall(_ == 0f), "the sparse row above the 32-bit byte range")
        assertEquals(streams.layers.indices.filter(i => streams.layers(i).ngrams.isDefined), IndexedSeq(1))
        assertEquals(streams.widestShared, 640)
        for i <- 0 until c.layers do
          val shared = streams.layers(i).shared.get
          assertEquals((shared.hidden, shared.share.rows, shared.share.cols), (640, 1, 2560), clues(i))
          w.blocks(i).mixer match
            case a: w.Attention if !c.recurrent(i) =>
              assert(a.gated && a.indexer.isDefined, clues(i))
              assertEquals((a.q.rows, a.k.rows), (12288, 512), clues(i))
            case l: w.Linear if c.recurrent(i) =>
              assertEquals((l.mixed.rows, l.gate.rows, l.beta.rows, l.alpha.rows), (10240, 6144, 48, 48), clues(i))
            case _ => fail(s"wrong mixer in layer $i")
      }
    }
  }

  private def checkDraft[B <: CpuBackend & Singleton](w: Weights[B], file: GgufFile, c: ModelConfig): Unit =
    val target = Layers[B](w, c, 1)
    val draft = PredictionBlock[B](target, file, c, NextToken.attention(file, c), 1, 1)
    assertEquals(draft.layer.weights.blocks.length, 1)
    assertEquals(draft.layer.weights.streamed.get.table, None)

  private def checkExperts(file: GgufFile, layout: Layout): Unit =
    val (draft, experts) = file.tensors.values.filter(_.name.endsWith("_exps.weight")).partition(_.name.startsWith("blk.48."))
    val prediction = layout.id == "nextbf" || layout.id == "nextq8"
    assertEquals(NextToken.present(file), prediction)
    assertEquals(draft.size, if prediction then 3 else 0)
    assert(draft.forall(_.tpe == GgmlType.BF16))
    assertEquals(experts.size, 144)
    // The card reads all three matrices as stored, except for Q5_0 down matrices. It writes those anew.
    val (anew, stored) = experts.partition(DeviceNeeds.rewrittenDown(file))
    assert(stored.forall(t => DeviceNeeds.nativeFormats(t.tpe)))
    assertEquals(anew.size, layout.q5Down)
    assert(anew.forall(_.tpe == Q5_0))
    if layout.id == "ista" then assert(experts.forall(_.tpe == Q2_0))
    if layout.id == "next2" then
      assertEquals(experts.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(IQ2_S -> 60, IQ2_XXS -> 36, Q2_0 -> 39, IQ4_NL -> 9))
    if layout.id == "nvfp4" || layout.table == F8_E4M3 then
      assert(experts.forall(t => t.tpe == NVFP4 && t.factors.exists(_.length == 512)))

  test("an IQ4_NL row beyond 28 GB cannot wrap to an earlier row") {
    BigHeaders.fixture("ista") { parts =>
      // The second file holds only the table. Mark the first block of the last row the hash can select.
      val row = 320001445
      Using.resource(new RandomAccessFile(parts.last.toFile, "rw")) { out =>
        out.seek(out.length() - (320001536L - row) * 90)
        out.write(Array[Byte](0, 60)) // half 1, followed by 32 zero codes
      }
      Using.resource(GgufFile.open(parts.head)) { file =>
        val table = file.tensor("per_layer_token_embd.weight")
        val values = Array.fill(160)(Float.NaN)
        Dequant.reader(table)(row, values, 0)
        assertEquals(values.toSeq, Seq.fill(32)(-127f) ++ Seq.fill(128)(0f))
        Dequant.row(table, row - 1, values)
        assert(values.forall(_ == 0f))
      }
    }
  }

  test("the ggml-org NVFP4 file applies the F32 factor to a row beyond 51 GB") {
    BigHeaders.fixture("nextnv") { parts =>
      val row = 320001445
      // The scalar is last, with 28 bytes of alignment after it. The table ends at the scalar.
      Using.resource(new RandomAccessFile(parts.last.toFile, "rw")) { out =>
        val scale = out.length() - 32L
        out.seek(scale)
        out.writeInt(Integer.reverseBytes(java.lang.Float.floatToRawIntBits(0.5f)))
        out.seek(scale - (320001536L - row) * 160)
        out.write(Array[Byte](56, -72, 126, -2))
      }
      Using.resource(GgufFile.open(parts.head)) { file =>
        val table = file.tensor("per_layer_token_embd.weight")
        assertEquals(table.tpe.id, 43)
        assertEquals(table.data.byteSize(), 51200245760L)
        val values = Array.fill(160)(Float.NaN)
        Dequant.row(table, row, values)
        assertEquals(values.take(4).toSeq, Seq(0.5f, -0.5f, 224f, -224f))
        assert(values.drop(4).forall(_ == 0f))
        Dequant.row(table, row - 1, values)
        assert(values.forall(_ == 0f))
      }
    }
  }

  for (id, index) <- Seq("nextbf" -> 2, "nextq8" -> 1) do
    test(s"$id finds the scale outside the part named for the F8_E4M3 table") {
      BigHeaders.fixture(id) { parts =>
        val before = id == "nextq8"
        val scale = if before then parts.head else parts.last
        Using.resource(new RandomAccessFile(scale.toFile, "rw")) { out =>
          // Last tensor of part one in Q8_0, first tensor of part four in BF16.
          out.seek(out.length() - (if before then 32L else 5033164832L))
          out.writeInt(Integer.reverseBytes(java.lang.Float.floatToRawIntBits(0.75f)))
        }
        Using.resource(GgufFile.openForTensor(parts(index))) { file =>
          assertEquals(file.files, parts)
          assertEquals(file.tensor("per_layer_token_embd.weight").factor(0), 0.75f)
          val c = ModelConfig.fromGguf(file)
          assertEquals(c.layers, 48)
          assertEquals(NextToken.attention(file, c).kvHeads, 2)
        }
      }
    }
