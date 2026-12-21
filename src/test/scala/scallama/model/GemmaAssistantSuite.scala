package scallama.model

import java.nio.{ByteBuffer, ByteOrder}
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import scala.util.Using
import scallama.Top
import scallama.backend.{CpuBackend, KvLayout, Span}
import scallama.gguf.GgufFile

class GemmaAssistantSuite extends munit.FunSuite:
  private val local = AttentionShape(2, 2, 3, 16f, ropeFactors = false)
  private val full  = AttentionShape(4, 1, ModelConfig.Unlimited, 64f, ropeFactors = true)
  private val target = ModelConfig(
    architecture = Architecture.Gemma4, dim = 6, ffnDim = 6, heads = 2,
    attention = IArray(local, full, local, full, local.copy(borrowed = Some(2)), full.copy(borrowed = Some(3))),
    vocabSize = 5, trainedContext = 16, normEps = 0.001f, attentionScale = 1f,
    embeddingScale = Math.sqrt(6).toFloat, logitScale = 1f, logitSoftCap = Some(0.25f),
  )
  private val config = GemmaAssistantConfig(dim = 4, targetDim = 6, ffnDim = 6, heads = 2,
    attention = IArray(local.copy(borrowed = Some(2)), full.copy(borrowed = Some(3))), vocabSize = 5, normEps = 0.001f)

  private def values(n: Int, salt: Int): Array[Float] = Array.tabulate(n)(i => Math.sin((i + 1) * (salt + 0.3)).toFloat)

  private case class Tensor(name: String, shape: Seq[Int], data: Array[Float])
  private def matrix(name: String, rows: Int, cols: Int, salt: Int) = Tensor(name, Seq(rows, cols), values(rows * cols, salt))
  private def gain(name: String, width: Int, salt: Int) = Tensor(name, Seq(width), values(width, salt).map(v => 1f + 0.3f * v))

  /** A small F32 assistant file with independently varying projections, gains and layer scales. */
  private def withAssistant(run: GgufFile => Unit): Unit =
    val shared = Seq(matrix("nextn.pre_projection", 4, 12, 1), matrix("nextn.post_projection", 6, 4, 2),
      gain("output_norm", 4, 3), Tensor("rope_freqs", Seq(2), Array(1f, 1e30f)), matrix("token_embd", 5, 4, 26))
    val tensors = shared ++ config.attention.indices.flatMap { i =>
      val d = config.attention(i).headDim
      val s = 11 * i
      Seq(matrix("attn_q", 2 * d, 4, s + 4), gain("attn_norm", 4, s + 5), gain("attn_q_norm", d, s + 6),
        matrix("attn_output", 4, 2 * d, s + 7), gain("post_attention_norm", 4, s + 8), gain("ffn_norm", 4, s + 9),
        matrix("ffn_gate", 6, 4, s + 10), matrix("ffn_up", 6, 4, s + 11), matrix("ffn_down", 4, 6, s + 12),
        gain("post_ffw_norm", 4, s + 13), Tensor("layer_output_scale", Seq(1), Array(if i == 0 then 1.2f else 0.85f)))
        .map(t => t.copy(name = s"blk.$i.${t.name}"))
    }
    val bytes = ByteBuffer.allocate(8192).order(ByteOrder.LITTLE_ENDIAN)
    bytes.putInt(0x46554747).putInt(3).putLong(tensors.size).putLong(0)
    val offsets = tensors.scanLeft(0)((at, t) => at + Math.ceilDiv(t.data.length * 4, 32) * 32)
    tensors.lazyZip(offsets).foreach { (t, offset) =>
      val name = s"${t.name}.weight".getBytes(StandardCharsets.UTF_8)
      bytes.putLong(name.length).put(name).putInt(t.shape.size)
      t.shape.reverse.foreach(d => bytes.putLong(d))
      bytes.putInt(0).putLong(offset)
    }
    val first = Math.ceilDiv(bytes.position(), 32) * 32
    tensors.lazyZip(offsets).foreach { (t, offset) =>
      bytes.position(first + offset)
      t.data.foreach(bytes.putFloat)
    }
    val path = Files.createTempFile("scallama-gemma-assistant", ".gguf")
    try
      Files.write(path, bytes.array().take(bytes.position()))
      Using.resource(GgufFile.open(path))(run)
    finally Files.delete(path)

  test("each proposal uses the same target KV and rotary position and advances its projected hidden state") {
    withAssistant { file =>
      val cpu = CpuBackend()
      val assistant = GemmaAssistant[cpu.type](cpu, file, target, config)
      val layout = KvLayout.windowed(16, target.kvWidths.toIndexedSeq, target.attention.map(_.window).toIndexedSeq)(_ => 4)
      val cache = cpu.kvCache(layout)
      // Seven committed tokens plus two stale rows after rollback. The local ring wraps.
      // Only local rows 5,6 of layer 2 and full rows 0..6 of layer 3 are visible.
      for l <- 0 until 4 do
        val keys = values(9 * 4, 31 + l)
        val vals = values(9 * 4, 41 + l)
        for at <- 0 until 9 do cpu.kvStore(cache, l, Span(at, 1, at), keys, vals)
      val firstEmbed = values(6, 44)
      val nextEmbed  = values(6, 45)
      val states     = values(18, 46)
      assistant.seed(states, row = 1)
      java.util.Arrays.fill(states, 0f)
      // Independent float64 reference using explicit split-half rotations, softmax over
      // the visible rows, tanh-GELU and RMS norms. The target's softcap is target-only.
      val first = Array(-1.03418834, -1.49044349, 1.16338092, 1.38960090, -1.28383240)
      val next  = Array(1.87242586, -0.09970044, -1.86378376, 0.26125439, 1.84113806)
      def check(got: Array[Float], expected: Array[Double]): Unit =
        assertEquals(got.length, expected.length)
        got.lazyZip(expected).foreach((v, e) => assertEqualsDouble(v.toDouble, e, 2e-5))
      check(assistant.steps(firstEmbed, Seq(assistant.Standing(cache, 7))).head, first)
      check(assistant.steps(nextEmbed, Seq(assistant.Standing(cache, 7))).head, next)
      assistant.seed(values(18, 46), row = 1)
      val top = assistant.stepsTop(firstEmbed, Seq(assistant.Standing(cache, 7)), k = 2).head
      assertEquals(top.indices.toList, List(3, 2))
      check(top.values, Array(first(3), first(2)))
      check(assistant.steps(nextEmbed, Seq(assistant.Standing(cache, 7))).head, next)
    }
  }

  test("several sequences drafted for in step get what each gets alone") {
    withAssistant { file =>
      val cpu = CpuBackend()
      val layout = KvLayout.windowed(16, target.kvWidths.toIndexedSeq, target.attention.map(_.window).toIndexedSeq)(_ => 4)
      // Three sequences, each with a cache and a number of committed tokens of its own.
      val committed = Seq(7, 4, 9)
      val caches = committed.indices.map { s =>
        val cache = cpu.kvCache(layout)
        for l <- 0 until 4; at <- 0 until 9 do cpu.kvStore(cache, l, Span(at, 1, at), values(9 * 4, 31 + l + 7 * s), values(9 * 4, 41 + l + 7 * s))
        cache
      }
      val states = values(5 * 6, 46)
      val seeds  = Seq(1, 4, 0)
      val embeds = Seq(values(3 * 6, 44), values(3 * 6, 45))
      val alone = committed.indices.map { s =>
        val assistant = GemmaAssistant[cpu.type](cpu, file, target, config)
        assistant.seed(states, row = seeds(s))
        embeds.map(embed => assistant.steps(embed.slice(s * 6, (s + 1) * 6), Seq(assistant.Standing(caches(s), committed(s)))).head.toVector)
      }
      val together = GemmaAssistant[cpu.type](cpu, file, target, config, lanes = 4)
      def standing(lanes: Seq[Int]) = lanes.map(s => together.Standing(caches(s), committed(s)))
      together.seed(states, seeds)
      for (embed, step) <- embeds.zipWithIndex do
        assertEquals(together.steps(embed, standing(0 until 3)).map(_.toVector), alone.map(_(step)))
      // Fewer lanes than the assistant has, in another order, and the largest few of each.
      together.seed(states, Seq(seeds(2), seeds(0)))
      val swapped = embeds.map(embed => embed.slice(12, 18) ++ embed.slice(0, 6))
      val top = together.stepsTop(swapped(0), standing(Seq(2, 0)), k = 2)
      assertEquals(top.map(_.values.toVector), Seq(2, 0).map(s => Top.of(alone(s)(0).toArray, 2).values.toVector))
      assertEquals(top.map(_.indices.toVector), Seq(2, 0).map(s => Top.of(alone(s)(0).toArray, 2).indices.toVector))
      assertEquals(together.steps(swapped(1), standing(Seq(2, 0))).map(_.toVector), Seq(2, 0).map(s => alone(s)(1)))
      val _ = intercept[IllegalArgumentException](together.steps(embeds(0) ++ embeds(1), standing(Seq(0, 1, 2, 0, 1))))
    }
  }

  test("refuses a target cache with cut-away rows") {
    withAssistant { file =>
      val cpu = CpuBackend()
      val assistant = GemmaAssistant[cpu.type](cpu, file, target, config)
      val layout = KvLayout.windowed(16, target.kvWidths.toIndexedSeq, target.attention.map(_.window).toIndexedSeq)(_ => 4)
      val cache = cpu.kvCache(layout)
      val embed = values(6, 44)
      val states = values(18, 46)
      assistant.seed(states, row = 1)
      val _ = intercept[IllegalArgumentException] {
        assistant.steps(embed, Seq(assistant.Standing(cache, 7, cutAway = 1)))
      }
      val _ = intercept[IllegalArgumentException] {
        assistant.stepsTop(embed, Seq(assistant.Standing(cache, 7, cutAway = 1)), k = 2)
      }
      ()
    }
  }
