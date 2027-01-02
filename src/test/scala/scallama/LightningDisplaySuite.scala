package scallama

import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CompletableFuture, TimeUnit}
import scala.util.Using
import scallama.gguf.GgufFile
import scallama.MadeUpGguf.{Tensor, withFile}
import scallama.model.{LightningFiles, LightningPredictionFiles, StoredModel}

class LightningDisplaySuite extends munit.FunSuite:
  private val tag = "nemotron-3.5-lightning:30b"
  private val notice = "MTP layer not used"

  private def listed(file: GgufFile): ListedModel =
    ListCommand.described(StoredModel(tag, file.byteSize, file.path, None))

  test("list keeps the store file with the prediction layer untested under the 30b tag") {
    LightningFiles.store { file =>
      val entry = listed(file)
      assertEquals(entry.kind, ModelKind.Text)
      assertEquals(entry.state, "supported, not tested")
      val row = ListCommand.json(Seq(entry)).arr.head
      assertEquals(row("kind").str, "text")
      assertEquals(row("state").str, entry.state)
      assert(row("verified").arr.isEmpty)
    }
  }

  test("the Q4_0 file keeps its checks") {
    LightningFiles.header { file =>
      val entry = listed(file)
      assertEquals(entry.described, "text")
      assertEquals(entry.state, "tested")
      val row = ListCommand.json(Seq(entry)).arr.head
      assertEquals(row("verified").arr.map(_.str).toList, List("text", "tools", "reasoning"))
    }
  }

  private def display(arguments: String*): String =
    val child = Fixtures.testJvm("scallama.Main", arguments*).redirectErrorStream(false).start()
    try
      val output = CompletableFuture.supplyAsync(() => child.getInputStream.readAllBytes())
      assertWaited(child.waitFor(30, TimeUnit.SECONDS), arguments.mkString(" "))
      assertEquals(child.exitValue(), 0, String(child.getErrorStream.readAllBytes(), UTF_8))
      String(output.get(30, TimeUnit.SECONDS), UTF_8)
    finally if child.isAlive then child.destroyForcibly().waitFor(): Unit

  test("inspect lists the tensors of the prediction layer") {
    LightningFiles.store { file =>
      val path = file.path.toString
      val output = display("inspect", "--model", path)
      assertEquals(output.linesIterator.next(), path)
      assert(output.contains("417 tensors") && output.contains("blk.52.nextn.eh_proj.weight"))
    }
  }

  test("a Lightning file with a missing or extra prediction tensor is listed as unsupported MTP") {
    def check(tensors: Seq[Tensor]): Unit =
      withFile(LightningPredictionFiles.metadata.toSeq, tensors) { file =>
        val entry = listed(file)
        assertEquals(entry.kind, ModelKind.Unsupported("nemotron_h_moe, MTP"))
        assertEquals(entry.state, "not supported")
        assert(ListCommand.text(Seq(entry)).contains("MTP"))
      }
    val missing = LightningPredictionFiles.tensors.filterNot(_.name == "blk.7.nextn.enorm.weight")
    check(missing)
    check(LightningPredictionFiles.tensors :+ Tensor("blk.7.nextn.extra.weight", Seq(1)))
  }

  test("startup mentions the unused layer once, even with an explicit assistant setting") {
    def check(file: GgufFile, expected: Int): Unit =
      Using.resource(Engine.load(file.path.toString, EngineOptions(device = Device.Cpu, contextSize = 64))) { engine =>
        assertEquals(engine.assistantMode, "none")
        for chosen <- Seq(false, true) do
          assertEquals(Support.notes(engine, chosen = chosen).count(_.contains(notice)), expected)
      }
    LightningFiles.tiny(check(_, 0))
    LightningPredictionFiles.tiny(check(_, 1))
  }
