package scallama.cuda

import scallama.gguf.{GgmlType, GgufFile, TensorInfo}
import scallama.gguf.GgmlType.*
import scallama.model.{BigHeaders, DenseRequest, DeviceNeeds, ModelConfig}

/** CPU checks of the format restrictions applied before uploading weights. */
private[cuda] object HeaderFormats:
  def rejected(tensors: Iterable[TensorInfo])(check: TensorInfo => Unit): Map[GgmlType, Int] =
    tensors.filter { t =>
      try
        check(t)
        false
      catch
        case e: IllegalArgumentException =>
          assert(e.getMessage.contains(t.name), e.getMessage)
          true
    }.groupMapReduce(_.tpe)(_ => 1)(_ + _)

  def obstacles(file: GgufFile): String =
    val tensors = file.tensors.values
    // The card writes expert down matrices anew that its products do not read, gated or ungated.
    def anew(t: TensorInfo) =
      DeviceNeeds.rewrittenDown(file)(t) && (DownRewrite.Stored.contains(t.tpe) || DownRewrite.Hosted.contains(t.tpe))
    // Experts are registered as they are stored, while other weights can be converted.
    val refused = rejected(tensors.filter(t => t.name.endsWith("_exps.weight") && !anew(t)))(WeightUpload.requireKernel)
    val formats = refused.keysIterator.map(_.toString).toSeq.sorted
    if formats.isEmpty then "" else formats.mkString(", ") + " on CUDA"

class LargeWeightFormatSuite extends munit.FunSuite:
  import HeaderFormats.rejected

  test("the card reads the experts of every file of Mistral 5 Flash as stored, and in pairs") {
    val expected = Map(
      "flash" -> Map(MXFP4 -> 72), "flashq4" -> Map(MXFP4 -> 72), "flash2" -> Map(MXFP4 -> 36, Q2_K -> 36),
      "flash434" -> Map(MXFP4 -> 72), "flashiq" -> Map(IQ2_XXS -> 72))
    for (id, types) <- expected do BigHeaders.open(id) { file =>
      // Some of the files have the prediction block too, which is number 52 and is not loaded.
      val experts = file.tensors.values.filter(t => t.name.endsWith("_exps.weight") && !t.name.startsWith("blk.52."))
      assertEquals(experts.groupMapReduce(_.tpe)(_ => 1)(_ + _), types, id)
      assert(types.keys.forall(KernelRows.PairFormats.contains), id)
      assertEquals(HeaderFormats.obstacles(file), "", id)
    }
  }

  test("the card reads Flash Next's experts as stored, but for Q5_0 down matrices, which it writes anew") {
    for (id, count) <- Seq("ista" -> 0, "next2" -> 0, "next" -> 33, "nextq4" -> 24, "nextnl" -> 0, "nvfp4" -> 0, "nextnv" -> 0, "nextbf" -> 0, "nextq8" -> 0) do
      BigHeaders.open(id) { file =>
        val experts = file.tensors.values.filter(_.name.endsWith("_exps.weight"))
        assertEquals(experts.size, if id == "nextbf" || id == "nextq8" then 147 else 144)
        val (anew, stored) = experts.partition(DeviceNeeds.rewrittenDown(file))
        assertEquals(rejected(stored)(WeightUpload.requireKernel), Map.empty, id)
        assertEquals(anew.groupMapReduce(_.tpe)(_ => 1)(_ + _), Option.when(count > 0)(Q5_0 -> count).toMap, id)
        assert(anew.forall(t => DownRewrite.Stored.contains(t.tpe)), id)
        assertEquals(HeaderFormats.obstacles(file), "", id)
      }
  }

  test("Flash Next takes 16-bit inputs where every matrix has a reader in the format that the card holds") {
    val choices = Seq("ista", "next2", "next", "nextq4", "nextnl", "nvfp4", "nextnv", "nextbf", "nextq8").map { id =>
      BigHeaders.open(id) { file =>
        val request = DenseRequest(file, ModelConfig.fromGguf(file), 1024, 32768, 1)
        val entries = DenseEntries(request, packed = false, None, gather = false, None)
        id -> (entries.wideExperts, entries.extendedWide)
      }
    }.toMap
    // No kernel reads Q2_0 experts with 16-bit inputs. `next` has two such down matrices beside its Q5_0 ones.
    val narrow = Seq("ista", "next2", "next").map(_ -> (false, false))
    // The Q4_K_M file has Q5_0 down matrices and a dense one, all Q8_0 on the card, and Q5_K experts.
    assertEquals(choices, narrow.toMap + ("nextq4" -> (true, true)) ++ Seq("nextnl", "nvfp4", "nextnv", "nextbf", "nextq8").map(_ -> (true, false)))
  }

  test("a start loads the pair products of the layers whose expert matrices all have one") {
    def pairs(id: String, exact: Boolean) = BigHeaders.open(id) { file =>
      val request = DenseRequest(file, ModelConfig.fromGguf(file), 1024, 32768, 1)
      DenseEntries(request, packed = false, None, gather = false, None).layers(exact, wide = false)
        .filter(_.file == "expert_pairs.cu").map(_.defines("FORMAT").toInt).toSet
    }
    val ids = Seq("ista", "next2", "next", "nextq4", "nextnl", "nvfp4", "nextnv", "nextbf", "nextq8", "super3", "super35", "coder", "q235")
    // Super 3 has Q4_K experts, but its Q5_1 down matrices are Q8_0 on the card, which has no such product.
    val mixed = Set(Q4_K, Q6_K).map(_.id)
    assertEquals(ids.map(id => id -> pairs(id, exact = true)).filter(_(1).nonEmpty).toMap,
      Map("super35" -> Set(Q4_0.id), "coder" -> mixed, "q235" -> mixed))
    assertEquals(ids.flatMap(pairs(_, exact = false)), Nil)
  }

  test("only Super's Q5_1 down matrices fail the native format check among the other families, and the card rewrites them") {
    val families = Set("qwen4exp", "nemochonk")
    val others = Seq("q122", "q397", "ornith122", "ornith", "q235", "coder", "vl", "q32", "q72", "super3",
      "super35", "ultra3", "gptoss", "llama70", "llama405b", "devstral", "mixtral", "mixiq", "large2b")
    for id <- others do BigHeaders.open(id) { file =>
      assert(!families(file[String]("general.architecture")))
      val failures = rejected(file.tensors.values)(WeightUpload.requireKernel)
      assertEquals(failures, Option.when(id == "super3")(Q5_1 -> 40).toMap, id)
      if id == "super3" then
        val down = file.tensors.values.filter(_.tpe == Q5_1)
        assert(down.forall(_.name.endsWith("ffn_down_exps.weight")))
        assert(DownRewrite.Stored.contains(Q5_1))
      assertEquals(HeaderFormats.obstacles(file), "", id)
    }
  }
