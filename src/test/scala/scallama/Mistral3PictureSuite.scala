package scallama

import scala.util.Using
import scallama.Fixtures.ok
import scallama.MadeUpGguf.{Meta, Tensor}
import scallama.model.{DeviceNeeds, Input, Mistral3Fixture, ModelConfig, Reading, StoredModel}
import scallama.server.MistralNamedSuite
import scallama.tokenizer.{ChatTemplate, Media, Message, MistralToolSuite, Role, Tokenizer}
import scallama.vision.{PixtralEncoder, PixtralFixture, PixtralVision}

class Mistral3PictureSuite extends munit.FunSuite:
  private val tokenizer = MistralNamedSuite.tokenizer
  private val template = ChatTemplate.select("mistral3", tokenizer.specialToken(_).isDefined, Some(MistralToolSuite.source)).get
  private val mark = Message.MediaMark

  test("a picture between two texts in a Mistral 3 chat becomes its rows and end token where it stands") {
    MadeUpGguf.withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
      val vision = PixtralVision(file)
      val encoder = PromptEncoder("mistral3", tokenizer, Some(template), Some(vision), None, false, 0)
      assert(encoder.supportsImages)
      assertEquals(encoder.mediaTokens, Set(10, 12, 13))
      val image = NemoPictureSuite.picture(3, 2)
      val prompt = encoder.encode(Prompt.Chat(Seq(Message(Role.User, "before" + mark + "after", media = Seq(Media.Image(image)))))).ok
      assertEquals(prompt.sources.size, 1)
      val (id, source) = prompt.sources.head
      assertEquals(id.reading, Reading.InOrder)
      source match
        case Prepared.Picture(prepared, columns) =>
          assertEquals((prepared.columns, prepared.rows, prepared.tokens, columns), (3, 2, 7, 0))
        case _ => fail("expected a picture")
      val prefix = Input.tokens(tokenizer.encode("[INST]before")).toVector
      val suffix = Input.tokens(tokenizer.encode("after[/INST]")).toVector
      val expected = Input.tokens(tokenizer.bos.toArray).toVector ++ prefix ++
        Vector.tabulate(7)(Input.row(id, _)) ++ Seq(Input.token(13)) ++ suffix
      assertEquals(prompt.inputs.toVector, expected)
    }
  }

  test("a Mistral 3 template without image tokens refuses a picture by a sentence") {
    val without = MadeUpGguf.withFile(NemoPictureSuite.metadata(Int.MaxValue, Some("[IMG]")), Nil)(Tokenizer.fromGguf)
    val template = ChatTemplate.select("mistral3", without.specialToken(_).isDefined, Some(MistralToolSuite.source)).get
    MadeUpGguf.withFile(PixtralFixture.metadata, PixtralFixture.tensors) { file =>
      val encoder = PromptEncoder("mistral3", without, Some(template), Some(PixtralVision(file)), None, false, 0)
      assert(!encoder.supportsImages)
      val picture = Message(Role.User, mark, media = Seq(Media.Image(NemoPictureSuite.picture(1, 1))))
      val refused = encoder.encode(Prompt.Chat(Seq(picture)))
      assert(refused.left.exists(_.message.contains("cannot be given images")), refused)
    }
  }

  test("the list names Mistral 3 with a Pixtral projector even where the key's width is wrong") {
    val text = Seq("general.architecture" -> Meta.Str("mistral3"), "mistral3.embedding_length" -> Meta.Num(3072))
    val media = Seq("general.architecture" -> Meta.Str("clip"), "general.type" -> Meta.Str("mmproj"),
      "clip.projector_type" -> Meta.Str("pixtral"), "clip.vision.projection_dim" -> Meta.Num(9216))
    MadeUpGguf.withFile(text, Nil) { decoder =>
      MadeUpGguf.withFile(media, Seq(Tensor("v.token_embd.img_break", Seq(3072)))) { projector =>
        val entry = ListCommand.described(StoredModel("mistral", decoder.byteSize, decoder.path, Some(projector.path)))
        assertEquals(entry.kind, ModelKind.Text)
        assert(entry.images)
      }
    }
  }

  test("the list says that a Mistral 3 file of the Ollama store takes pictures, by the encoder inside it") {
    val text = Seq("general.architecture" -> Meta.Str("mistral3"), "mistral3.embedding_length" -> Meta.Num(3072), "mistral3.vision.block_count" -> Meta.Num(24))
    for (merger, kind) <- Seq("mm.patch_merger.merging_layer.weight" -> ModelKind.Text, "mm.other.weight" -> ModelKind.Unsupported("mistral3, vision")) do
      MadeUpGguf.withFile(text, Seq(Tensor("v.blk.0.attn_q.weight", Seq(4)), Tensor(merger, Seq(4)))) { decoder =>
        val entry = ListCommand.described(StoredModel("ministral-3:3b", decoder.byteSize, decoder.path, None))
        assertEquals((entry.kind, entry.images), (kind, kind == ModelKind.Text))
      }
  }

  test("the memory estimate counts the Mistral 3 encoder") {
    Mistral3Fixture.withModel { text =>
      val config = ModelConfig.fromGguf(text)
      MadeUpGguf.withFile(PixtralFixture.metadata, PixtralFixture.tensors) { projector =>
        val tower = PixtralVision(projector)
        val plain = DeviceNeeds(text, None, config, 4, 32, _ * 4L)
        val both = DeviceNeeds(text, Some(projector), config, 4, 32, _ * 4L, PixtralEncoder.workspaceBytes(tower))
        val weights = projector.tensors.valuesIterator.filterNot(_.name == PixtralVision.Break).map(DeviceNeeds.onDevice).sum
        assertEquals(both.weights - plain.weights, weights)
        assertEquals(both.scratch - plain.scratch, PixtralEncoder.workspaceBytes(tower))
      }
    }
  }

  test("a Mistral 3 engine loads a separate projector and places a picture between two texts") {
    val modelMeta = Mistral3Fixture.metadata ++ NemoPictureSuite.metadata(64)
    val modelTensors = Mistral3Fixture.tensors.map { t =>
      if t.name == "token_embd.weight" then t.copy(dims = Seq(64, Mistral3Fixture.dim), f32 = Vector.fill(64 * Mistral3Fixture.dim)(0.01f)) else t
    }
    val projectorMeta = PixtralFixture.metadata.map {
      case ("clip.vision.projection_dim", _) => "clip.vision.projection_dim" -> Meta.Num(Mistral3Fixture.dim)
      case other => other
    }
    val projectorTensors = PixtralFixture.tensors.map { t =>
      val dims = t.name match
        case "mm.1.weight"              => Seq(Mistral3Fixture.dim, 16)
        case "mm.2.weight"              => Seq(Mistral3Fixture.dim, Mistral3Fixture.dim)
        case "v.token_embd.img_break"   => Seq(Mistral3Fixture.dim)
        case _                          => t.dims
      t.copy(dims = dims, f32 = Vector.tabulate(dims.product)(i => t.f32(i % t.f32.size)))
    }
    MadeUpGguf.withFile(modelMeta, modelTensors) { model =>
      MadeUpGguf.withFile(projectorMeta, projectorTensors) { projector =>
        val options = EngineOptions(device = Device.Cpu, contextSize = 16, parallel = 1, projector = Some(projector.path.toString))
        Using.resource(Engine.load(model.path.toString, options)) { engine =>
          assert(engine.supportsImages)
          assertEquals(engine.unknownParts.lines, Nil)
          val prompt = Prompt.Chat(Seq(Message(Role.User, "before" + mark + "after", media = Seq(Media.Image(NemoPictureSuite.picture(1, 1))))))
          assert(engine.promptLength(prompt).ok > 4)
        }
      }
    }
  }
