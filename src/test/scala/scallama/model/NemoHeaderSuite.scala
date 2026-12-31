package scallama.model

import java.io.RandomAccessFile
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.util.Using
import scallama.{ListCommand, ModelKind, Support}
import scallama.MadeUpGguf.{Meta, Tensor, meta, withFile}
import scallama.backend.{CpuBackend, KvCacheType, StartProgress, RouterBiasSpace}
import scallama.gguf.GgufFile
import scallama.gguf.GgmlType.{BF16, F32, MXFP4, Q8_0}

class NemoHeaderSuite extends munit.FunSuite:
  private val published = Path.of("target/header/sparse.gguf")
  private val fileBytes = 53382640032L

  private def changed(name: String, value: Meta)(run: GgufFile => Unit): Unit =
    val copy = Files.createTempFile("nemochonk", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy)) { original =>
        val metadata = original.metadata.map((k, v) => k -> meta(v))
        val tensors = original.tensors.values.map(t => Tensor(t.name, t.shape.toIndexedSeq)).toSeq
        withFile(metadata.updated(name, value).toSeq, tensors)(run)
      }
    finally Files.deleteIfExists(copy): Unit

  for (field, value) <- Seq(
    "expert_weights_scale" -> Meta.Real(Math.nextUp(3.16f)),
    "expert_weights_scale" -> Meta.Real(0f),
    "expert_weights_scale" -> Meta.Real64(Math.nextUp(3.16)),
    "attention.layer_norm_rms_epsilon" -> Meta.Real64(Math.nextUp(1e-5)),
    "attention.layer_norm_epsilon" -> Meta.Real64(Math.nextUp(1e-6)),
    "expert_weights_norm" -> Meta.Bool(false),
    "attention.layer_norm_rms_epsilon" -> Meta.Real(Math.nextUp(1e-5f)),
    "attention.layer_norm_epsilon" -> Meta.Real(Math.nextUp(1e-6f)),
    "ssm.decay_min" -> Meta.Real(-1f),
    "ssm.decay_min" -> Meta.Real(-10f),
    "ssm.decay_min" -> Meta.Real(1f),
    "ssm.decay_min" -> Meta.Str("-20"),
    "router_bias_space" -> Meta.Str("other"),
    "router_bias_space" -> Meta.Str(""),
    "attention.scale" -> Meta.Real(1f),
    // Synthetic extensions to the fixed activation, routing and normalization rules.
    "activation_limit" -> Meta.Real(0f),
    "feed_forward_limit" -> Meta.Real(8f),
    "activation.situ_beta" -> Meta.Real(1f),
    "expert_weights_floor" -> Meta.Real(0f),
    "expert_denominator_min" -> Meta.Real(1f),
    "ssm.norm_epsilon" -> Meta.Real(1f),
  ) do
    test(s"the loader refuses $field = $value") {
      val name = s"nemochonk.$field"
      changed(name, value) { file =>
        val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
        assert(error.getMessage.contains(name), error.getMessage)
      }
    }

  test("a non-finite bias cannot name the winning experts") {
    val copy = Files.createTempFile("nemochonk", ".gguf")
    try
      Using.resource(getClass.getResourceAsStream("/nemochonk/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(GgufFile.open(copy)) { original =>
        val tensors = original.tensors.values.map { t =>
          val values = if t.name.endsWith("exp_probs_b.bias") then Seq.fill(t.shape.head)(Float.NaN) else Nil
          Tensor(t.name, t.shape.toIndexedSeq, f32 = values)
        }
        withFile(original.metadata.map((k, v) => k -> meta(v)).toSeq, tensors.toSeq) { file =>
          val counting = new CpuBackend():
            override def weight(t: scallama.gguf.TensorInfo): Weight = fail(s"started to load $t")
          Using.resource(counting) { cpu =>
            val error = intercept[IllegalArgumentException](Transformer(cpu, file, maxBatch = 1))
            assert(error.getMessage.contains("exp_probs_b.bias"), error.getMessage)
            assert(error.getMessage.contains("F32"), error.getMessage)
          }
        }
      }
    finally Files.deleteIfExists(copy): Unit
  }

  test("the preview scale can be written in double precision") {
    changed("nemochonk.expert_weights_scale", Meta.Real64(3.16)) { file =>
      assertEquals(ModelConfig.fromGguf(file).expertRouting.scale, 3.16f)
    }
  }

  test("the loader refuses unsupported decay floors and bias spaces naming key and value") {
    for (field, value, expected) <- Seq(
      ("ssm.decay_min", Meta.Real(-1f), "-1.0"),
      ("ssm.decay_min", Meta.Real(-10f), "-10.0"),
      ("ssm.decay_min", Meta.Real(1f), "1.0"),
      ("ssm.decay_min", Meta.Str("-20"), "-20"),
      ("router_bias_space", Meta.Str("other"), "other"),
    ) do
      val name = s"nemochonk.$field"
      changed(name, value) { file =>
        val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(file))
        assert(error.getMessage.contains(name) && error.getMessage.contains(expected), error.getMessage)
      }
  }

  test("an explicit zero leaves the decay unclipped and Flash settings load cleanly") {
    changed("nemochonk.ssm.decay_min", Meta.Real(0f)) { file =>
      assertEquals(ModelConfig.fromGguf(file).delta.get.decayMin, 0f)
    }
    for value <- Seq(Meta.Real(-20f), Meta.Real64(-20.0)) do
      changed("nemochonk.ssm.decay_min", value) { file =>
        assertEquals(ModelConfig.fromGguf(file).delta.get.decayMin, -20f)
      }
    changed("nemochonk.router_bias_space", Meta.Str("logit")) { file =>
      assertEquals(ModelConfig.fromGguf(file).expertRouting.biasSpace, RouterBiasSpace.Logit)
    }
  }

  test("an unrelated metadata field leaves the Nano constants alone") {
    changed("general.activation_limit", Meta.Real(0f)) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.normEps, 1e-5f)
      assertEquals(config.layerNormEps, 1e-6f)
      assertEquals(config.expertRouting.scale, 3.16f)
      assert(config.expertRouting.normalize)
    }
  }

  test("the Nano MXFP4 directory loads with mapped processor products") {
    // tiny.py --header omits the vocabulary and all weights. A sparse file leaves
    // room for the mapped tensors without reading or storing a copy of the model.
    val copy = Files.createTempFile("nemochonk", ".gguf")
    try
      val header = Option(getClass.getResourceAsStream("/nemochonk/nano.header")).getOrElse(fail("missing Nano header"))
      Using.resource(header)(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
      Using.resource(new RandomAccessFile(copy.toFile, "rw"))(_.setLength(fileBytes))
      checkHeader(copy)
    finally Files.deleteIfExists(copy): Unit

    if Files.isRegularFile(published) then checkHeader(published)
  }

  private def checkHeader(path: Path): Unit =
    val listed = ListCommand.described(StoredModel("nano", Files.size(path), path, None))
    if path == published then println(s"NemoChonk listing ${listed.described}")
    // The directory in the tests leaves the name out. The published file has it and is on the list.
    if path == published then assertEquals(listed.support.map(_.word), Some("tested"))
    else assertEquals(listed.support, Some(Support.Untested(Architecture.NemoChonk)))
    if scallama.tokenizer.Tokenizer.splits("gpt2", "tekken-num3") then assertEquals(listed.kind, ModelKind.Text)
    else
      assertEquals(listed.kind, ModelKind.Unsupported("nemochonk, tokenizer tekken-num3"))
      assertEquals(listed.state, "not supported")
    Using.resource(GgufFile.open(path)) { file =>
      assertEquals(file.byteSize, fileBytes)
      val tensors = file.tensors.values
      assertEquals(tensors.size, 1048)
      assertEquals(tensors.groupMapReduce(_.tpe)(_ => 1)(_ + _), Map(F32 -> 518, BF16 -> 80, Q8_0 -> 394, MXFP4 -> 56))
      assertEquals(tensors.iterator.map(_.elems).sum, 95192439439L)
      assertEquals(tensors.iterator.map(_.data.byteSize()).sum, 53363369260L)
      val c = ModelConfig.fromGguf(file)
      assertEquals(c.architecture, Architecture.NemoChonk)
      assertEquals(c.layers, 40)
      assertEquals(c.recurrent.count(identity), 32)
      assertEquals(c.vocabSize, 262144)
      assertEquals(c.trainedContext, 1048576)
      assertEquals(c.heads, 16)
      assertEquals(c.kvDim, 256)
      assertEquals(c.indexer, Some(IndexerShape(4, 128, 2048, block = 1)))
      assertEquals(c.experts, Some(ExpertShape(512, 10, 4096)))
      assertEquals(c.nemo.get.dense.count(_ > 0), 4)
      assertEquals(c.nemo.get.routed.count(_ > 0), 28)
      assertEquals(c.statePlanes(2048).sum, 31653888L)
      assertEquals(c.statePlanes(1048576).sum, 31653888L + 4096L * 1048576)
      Using.resource(CpuBackend.forModel(c.architecture, tensors, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        // Check a small projection before the loader reaches the two vocabulary matrices.
        val projection = file.tensor("blk.3.indexer.attn_k.weight")
        assertEquals(cpu.weight(projection).stored, Some(projection))
        val model = Transformer(cpu, file, maxBatch = 4)
        assertEquals(model.cacheBytes(1048576), 16384L * 1048576)
        assertEquals(c.indexMemory(1048576).get.window, 128 * 1048576)
      }
    }
