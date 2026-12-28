package scallama.gguf

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}
import java.lang.foreign.{Arena, ValueLayout}

class FusedRowsSuite extends munit.FunSuite:
  private def phi(tensors: Tensor*)(run: GgufFile => Unit): Unit =
    MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("phi3")), tensors)(run)

  test("a Phi layer's fused tensors are read under the names of their parts, in the file's order") {
    phi(Tensor("blk.0.attn_norm.weight", Seq(32)), Tensor("blk.0.attn_qkv.weight", Seq(48, 32), GgmlType.Q4_0), Tensor("blk.0.ffn_up.weight", Seq(128, 32)), Tensor("blk.0.ffn_down.weight", Seq(32, 64))) { file =>
      assertEquals(file.tensors.keys.toList, List("blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"))
      def shape(name: String) = file.tensor(s"blk.0.$name.weight").shape.toList
      assertEquals(List("attn_q", "attn_k", "attn_v", "ffn_gate", "ffn_up").map(shape), List(List(32, 32), List(8, 32), List(8, 32), List(64, 32), List(64, 32)))
      assertEquals(file.tensor("blk.0.attn_k.weight").data.byteSize(), GgmlType.Q4_0.byteSize(8L * 32))
    }
  }

  test("expanded Phi tensor names read their own rows from the fused weights") {
    phi(
      Tensor("blk.0.attn_qkv.weight", Seq(4, 2), f32 = (1 to 8).map(_.toFloat)),
      Tensor("blk.0.ffn_up.weight", Seq(4, 2), f32 = (9 to 16).map(_.toFloat)),
    ) { file =>
      def weights(name: String) = Dequant.all(file.tensor(s"blk.0.$name.weight")).toList
      assertEquals(weights("attn_q"), List(1f, 2f, 3f, 4f))
      assertEquals(weights("attn_k"), List(5f, 6f))
      assertEquals(weights("attn_v"), List(7f, 8f))
      assertEquals(weights("ffn_gate"), List(9f, 10f, 11f, 12f))
      assertEquals(weights("ffn_up"), List(13f, 14f, 15f, 16f))
    }
  }

  test("the parts are the fused tensor's rows: queries, keys, values; gate, then what it is multiplied with") {
    val (rows, cols) = (10, 4)
    val data = Arena.ofAuto().allocate(rows * cols * 4L, 4)
    scallama.loop(rows * cols)(i => data.setAtIndex(ValueLayout.JAVA_FLOAT, i.toLong, i.toFloat))
    val fused = TensorInfo("fused", IArray(rows, cols), GgmlType.F32, data)
    val part  = FusedRows.rows(fused, "part", 6, 3)
    assertEquals(part.shape.toList, List(3, cols))
    assertEquals(Dequant.all(part).toList, List.tabulate(3 * cols)(i => (6 * cols + i).toFloat))
  }

  test("another family's tensors of the same names stay whole") {
    MadeUpGguf.withFile(Seq("general.architecture" -> Meta.Str("qwen35")), Seq(Tensor("blk.0.attn_qkv.weight", Seq(48, 32)), Tensor("blk.0.ffn_up.weight", Seq(128, 32)))) { file =>
      assertEquals(file.tensors.keys.toList, List("blk.0.attn_qkv.weight", "blk.0.ffn_up.weight"))
    }
  }

  test("a Phi file that has its gate apart keeps its feed-forward tensors as they are") {
    phi(Tensor("blk.0.ffn_gate.weight", Seq(64, 32)), Tensor("blk.0.ffn_up.weight", Seq(64, 32))) { file =>
      assertEquals(file.tensor("blk.0.ffn_up.weight").shape.toList, List(64, 32))
    }
  }

  test("a file that has a part beside the fused tensor is refused, and an inventory lists what is stored") {
    val error = intercept[GgufError](phi(Tensor("blk.0.attn_q.weight", Seq(32, 32)), Tensor("blk.0.attn_qkv.weight", Seq(48, 32)))(_ => ()))
    assert(error.getMessage.contains("blk.0.attn_q.weight"), error.getMessage)
    phi(Tensor("blk.0.attn_qkv.weight", Seq(48, 32)), Tensor("blk.0.ffn_up.weight", Seq(128, 32))) { file =>
      assertEquals(file.storedTensors.keys.toList, List("blk.0.attn_qkv.weight", "blk.0.ffn_up.weight"))
      assertEquals(file.storedTensors("blk.0.ffn_up.weight").shape.toList, List(128, 32))
    }
  }

  test("a fused tensor whose rows cannot be queries, keys and values is refused as damaged") {
    for rows <- Seq(32, 31, 47) do
      val error = intercept[GgufError](phi(Tensor("blk.0.attn_qkv.weight", Seq(rows, 32)))(_ => ()))
      assert(error.getMessage.contains("blk.0.attn_qkv.weight") && error.getMessage.contains("damaged"), error.getMessage)
    val odd = intercept[GgufError](phi(Tensor("blk.0.ffn_up.weight", Seq(127, 32)))(_ => ()))
    assert(odd.getMessage.contains("two halves"), odd.getMessage)
  }

  private def qwen4(tensors: Tensor*)(run: GgufFile => Unit): Unit =
    val settings = Seq("general.architecture" -> Meta.Str("qwen4exp"), "qwen4exp.ssm.state_size" -> Meta.Num(8),
      "qwen4exp.ssm.time_step_rank" -> Meta.Num(4), "qwen4exp.hyper_connection.count" -> Meta.Num(4))
    MadeUpGguf.withFile(settings, tensors)(run)

  test("a wrapped count of gate rows cannot split a Qwen tensor"):
    val settings = Seq("general.architecture" -> Meta.Str("qwen4exp"), "qwen4exp.ssm.state_size" -> Meta.Num(8),
      "qwen4exp.ssm.time_step_rank" -> Meta.Num((1 << 29) + 4))
    val tensor = Tensor("blk.0.attn_qkv_gate.weight", Seq(96, 32))
    val error = intercept[GgufError](MadeUpGguf.withFile(settings, Seq(tensor))(_ => ()))
    assert(error.getMessage.contains("attn_qkv_gate"), error.getMessage)

  test("a Qwen4 layer's merged tensors are read as their parts: the gate, the second rate and the stream weights are the last rows") {
    qwen4(Tensor("blk.0.attn_qkv_gate.weight", Seq(96, 32)), Tensor("blk.0.ssm_beta_alpha.weight", Seq(8, 32)),
        Tensor("blk.0.hc_attn_down_inject.weight", Seq(12, 128)), Tensor("blk.0.hc_ffn_down_inject.weight", Seq(12, 128))) { file =>
      def shape(name: String) = file.tensor(s"blk.0.$name.weight").shape.toList
      assertEquals(file.tensors.keys.toList.map(_.stripPrefix("blk.0.").stripSuffix(".weight")),
        List("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "hc_attn_down", "hc_attn_inject", "hc_ffn_down", "hc_ffn_inject"))
      assertEquals(List("attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha", "hc_attn_down", "hc_attn_inject").map(shape),
        List(List(64, 32), List(32, 32), List(4, 32), List(4, 32), List(8, 128), List(4, 128)))
      // Each second part begins where the first part's rows end in the file.
      def behind(first: String, second: String) = file.tensor(s"blk.0.$second.weight").data.address() - file.tensor(s"blk.0.$first.weight").data.address()
      assertEquals((behind("attn_qkv", "attn_gate"), behind("ssm_beta", "ssm_alpha"), behind("hc_attn_down", "hc_attn_inject")), (64L * 32 * 4, 4L * 32 * 4, 8L * 128 * 4))
    }
  }

  test("a Qwen4 merged tensor too small for its last part is refused as damaged") {
    val refusal = intercept[GgufError](qwen4(Tensor("blk.0.hc_attn_down_inject.weight", Seq(4, 128)))(_ => ()))
    assert(refusal.getMessage.contains("cannot be taken apart"), refusal.getMessage)
  }

