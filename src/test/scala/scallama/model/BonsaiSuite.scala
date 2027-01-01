package scallama.model

import java.nio.file.{Files, Path}
import scala.util.Using
import scallama.{CardSuite, Fixtures, MadeUpGguf, PredictionDifference}
import scallama.backend.{Backend, CpuBackend, DeltaShape, KvCacheType, StartProgress}
import scallama.cuda.CudaBackend
import scallama.gguf.GgufFile

/** Random Q2_0 weights from tools/reference/tiny_bonsai.py. Both runs of the reference
  * read one token at a time, the second with the same weights expanded to F32 so that
  * the products keep all the bits of their inputs.
  */
class BonsaiSuite extends CardSuite:
  private val folder = Path.of("src/test/resources/bonsai")
  private val file = folder.resolve("tiny.gguf")
  private final class Prompt(data: ujson.Value):
    val tokens = Input.tokens(data("tokens").arr.map(_.num.toInt).toArray)
    def scores(kind: String, end: Int): Array[Float] =
      val rows = data(kind).arr
      val scores = if end == tokens.length then rows.last else rows(end - 1)
      scores.arr.map(_.num.toFloat).toArray

  private val devices = Seq[(String, () => Backend)](
    "processor" -> (() => CpuBackend()),
    "exact CUDA" -> (() => CudaBackend(exact = true)),
    "fast CUDA" -> (() => CudaBackend()),
  )

  for (name, open) <- devices do test(s"grouped values on $name in whole, split, single-token, batched and forked prompts") {
    assume(name == "processor" || Fixtures.hasCuda, "no CUDA device")
    Using.resources(GgufFile.open(file), open()) { (gguf, backend) =>
      checkPrompts(name, gguf, backend)
    }
  }

  private def checkPrompts(name: String, gguf: GgufFile, backend: Backend): Unit =
    val model = Transformer(backend, gguf, maxBatch = 80)
    val prompts = ujson.read(Files.readString(folder.resolve("logits.json"))).arr.map(Prompt(_))
    val (a, b) = (prompts(0), prompts(1))
    val differences = Vector.newBuilder[PredictionDifference]

    def check(logits: Array[Float], prompt: Prompt, end: Int): Unit =
      val difference = PredictionDifference(prompt.scores("q2", end), logits)
      assert(difference.accepted, clues(end, difference))
      differences += difference
      if name != "fast CUDA" then
        val expected = prompt.scores("f32", end)
        assertEquals(logits.length, expected.length)
        for i <- expected.indices do assertEqualsDouble(logits(i).toDouble, expected(i).toDouble, 2e-4, clues(end, i))

    def session() = model.newSession(80)
    for prompt <- prompts do
      val ids = prompt.tokens
      Using.resource(session())(s => check(s.eval(ids), prompt, ids.length))
      Using.resource(session()) { s =>
        for i <- ids.indices do check(s.eval(Array(ids(i))), prompt, i + 1)
      }
    Using.resources(session(), session()) { (left, right) =>
      val both = model.evalTogether(Seq(left -> a.tokens, right -> b.tokens))
      check(both(0), a, a.tokens.length)
      check(both(1), b, b.tokens.length)
    }
    Using.resources(session(), session()) { (source, fork) =>
      val at = 2
      check(source.eval(a.tokens.take(at)), a, at)
      source.mark()
      check(source.eval(a.tokens.slice(at, 4)), a, 4)
      assertEquals(Fork(model)(source, fork, b.tokens, at), at)
      val tails = model.evalTogether(Seq(fork -> b.tokens.drop(at), source -> a.tokens.drop(4)))
      check(tails(0), b, b.tokens.length)
      check(tails(1), a, a.tokens.length)
      assertEquals(source.truncate(at), at)
      check(source.eval(b.tokens.drop(at)), b, b.tokens.length)
    }
    // A complete 64-row chunk and a tail, in one pass and across a pass boundary.
    val long = Prompt(ujson.read(Files.readString(folder.resolve("long.json"))))
    for split <- Seq(0, 64) do Using.resource(session()) { s =>
      if split > 0 then s.eval(long.tokens.take(split)): Unit
      check(s.eval(long.tokens.drop(split)), long, long.tokens.length)
    }
    println(PredictionDifference.report(name, differences.result()))

  test("the processor reads the grouped model from mapped weights"):
    Using.resource(GgufFile.open(file)) { gguf =>
      val config = ModelConfig.fromGguf(gguf)
      Using.resource(CpuBackend.forModel(config.architecture, gguf, KvCacheType.Native, StartProgress.Silent)) { cpu =>
        assert(cpu.weight(gguf.tensor("output.weight")).stored.nonEmpty)
        checkPrompts("mapped processor", gguf, cpu)
      }
    }

  private def refused(key: String, value: MadeUpGguf.Meta): Unit =
    Using.resource(GgufFile.open(file)) { original =>
      val metadata = original.metadata.toSeq.map((k, v) => k -> (if k == key then value else MadeUpGguf.meta(v)))
      val tensors = original.tensors.values.toSeq.map(t => MadeUpGguf.Tensor(t.name, t.shape.toSeq, t.tpe))
      MadeUpGguf.withFile(metadata, tensors) { altered =>
        val error = intercept[IllegalArgumentException](ModelConfig.fromGguf(altered))
        assert(error.getMessage.contains("gdn_v_grouped"), error.getMessage)
      }
    }

  test("grouped outputs need whole groups of value heads"):
    refused("qwen35.ssm.group_count", MadeUpGguf.Meta.Num(5))

  test("grouped values need a turned linear attention output"):
    refused("prism.hadamard.weight_names", MadeUpGguf.Meta.Strings(Seq("blk.1.attn_output.weight")))

  test("a non-boolean grouped value flag cannot silently select ordinary order"):
    refused("prism.hadamard.gdn_v_grouped", MadeUpGguf.Meta.Num(1))

  test("grouped values with an unknown Hadamard version stay refused"):
    refused("prism.hadamard.version", MadeUpGguf.Meta.Num(3))

  for (name, open) <- devices do test(s"the 48 heads stay in their own tokens across a grid boundary on $name") {
    assume(name == "processor" || Fixtures.hasCuda, "no CUDA device")
    Using.resource(open()) { backend =>
      val shape = DeltaShape(16, 48, 2, 4)
      val n = 1366 // One more token than fits in 65,535 rows of heads.
      val input = Array.tabulate(n * shape.valueDim)(_.toFloat)
      val (src, dst) = (backend.alloc(input.length), backend.alloc(input.length))
      backend.write(src, input, input.length)
      val gather = backend.gatherRows(GroupedValues.order(shape, n), shape.headDim)
      val result = new Array[Float](input.length)
      backend.read(gather(src, n * shape.valueHeads, dst), 0, result)
      val expected = for
        row <- Array.range(0, n)
        key <- Array.range(0, 16)
        repeat <- Array.range(0, 3)
        component <- Array(0, 1)
      yield input(row * 96 + (key + repeat * 16) * 2 + component)
      assert(result.sameElements(expected))
    }
  }

  test("a malformed list of inverse transforms does not silently leave embeddings turned"):
    refused("prism.hadamard.inverse_weight_names", MadeUpGguf.Meta.Str("token_embd.weight"))

  test("a false or absent flag keeps the ordinary order without preparing a gather"):
    val expected = ujson.read(Files.readString(folder.resolve("ordinary.json"))).arr.map(_.num.toFloat).toArray
    Using.resource(GgufFile.open(file)) { original =>
      val key = "prism.hadamard.gdn_v_grouped"
      val tensors = original.tensors.values.toSeq.map { t =>
        MadeUpGguf.Tensor(t.name, t.shape.toSeq, t.tpe, raw = t.data.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE).toSeq)
      }
      val other = original.metadata.removed(key).toSeq.map((k, v) => k -> MadeUpGguf.meta(v))
      for flag <- Seq(Nil, Seq(key -> MadeUpGguf.Meta.Bool(false))) do
        MadeUpGguf.withFile(other ++ flag, tensors) { plain =>
          Using.resource(CpuBackend()) { cpu =>
            val model = Transformer(cpu, plain, maxBatch = 6)
            assert(model.layerPass.stack.weights.groupedValues.isEmpty)
            Using.resource(model.newSession(6)) { s =>
              val got = s.eval(Input.tokens(Array(1, 4, 1, 5, 9, 2)))
              val difference = PredictionDifference(expected, got)
              assert(difference.accepted, clues(flag, difference))
            }
          }
        }
    }
