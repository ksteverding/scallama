package scallama

import java.lang.reflect.{InvocationTargetException, Proxy}
import scallama.backend.{Backend, CpuBackend, MemoryUse}
import scallama.gguf.GgufFile
import scallama.model.{ModelConfig, SlidingWindowFixture, Transformer}
import scallama.MadeUpGguf.Meta
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Passes of `LoadParts.LargerPass` rows for a model of experts where the device holds it at its
  * whole context with room to spare (`Backend.spares`), and of the default elsewhere.
  */
class LargerPassSuite extends munit.FunSuite:
  private final case class Seen(asked: Seq[Long], rows: Seq[Int], laid: Int)

  // Loads the model on a processor that says `spares`, and returns what it was asked, the
  // rows of the buffers the model took for a pass (its width times the rows) and how many weights lay there when it was first asked.
  private def load(experts: Boolean, spares: Boolean, context: Int = 4096, parallel: Int = 1, stable: Boolean = false, projector: Option[GgufFile] = None, draft: Option[GgufFile] = None): Seen =
    val asked = ArrayBuffer.empty[Long]
    val sizes = ArrayBuffer.empty[Int]
    var laid  = 0
    val cpu   = CpuBackend()
    val backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val arguments = Option(args).toSeq.flatten
      (method.getName, arguments) match
        case ("spares", Seq(bytes: java.lang.Long)) => asked += bytes.longValue; java.lang.Boolean.valueOf(spares)
        case ("deviceMemory", _) => Some(MemoryUse(1L << 40, 1L << 40))
        case (name, values) =>
          if name == "alloc" then sizes += values.head.asInstanceOf[Integer].intValue
          if name == "weight" && asked.isEmpty then laid += 1
          try method.invoke(cpu, values*)
          catch case wrapped: InvocationTargetException => throw wrapped.getCause
    ).asInstanceOf[Backend]
    SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = experts, trained = 8192, assistant = true) { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = parallel, stableBatching = stable, draftModel = draft.map(_ => "draft"))
      Using.resource(Engine("model", GgufFile.open(file.path), _ => draft, projector, options, Some(() => backend)))(_ => ())
      val rows = sizes.toSeq.filter(_ % SlidingWindowFixture.dim == 0).map(_ / SlidingWindowFixture.dim)
      Seen(asked.toSeq, rows, laid)
    }

  test("a model of experts that the device holds with room to spare takes passes of twice the rows") {
    val seen = load(experts = true, spares = true)
    assert(seen.rows.contains(LoadParts.LargerPass), clues(seen.rows.distinct.sorted))
  }

  test("a model of experts that the device does not hold so takes the default rows") {
    val seen = load(experts = true, spares = false)
    assert(seen.asked.nonEmpty)
    assert(seen.rows.contains(Transformer.DefaultBatch), clues(seen.rows.distinct.sorted))
    assert(!seen.rows.contains(LoadParts.LargerPass), clues(seen.rows.distinct.sorted))
  }

  test("stable batching keeps the default rows where the device has room to spare: a later start, with less free, repeats its texts") {
    val seen = load(experts = true, spares = true, stable = true)
    assert(!seen.rows.contains(LoadParts.LargerPass), clues(seen.rows.distinct.sorted))
  }

  test("an image encoder that can give way to the experts does not count against the larger pass") {
    val (width, rows) = (16, 4 * 16)
    val random = scala.util.Random(5)
    def tensor(name: String, dims: Int*) = MadeUpGguf.Tensor(name, dims, f32 = Vector.fill(dims.product)(random.nextGaussian().toFloat * 0.05f))
    def linear(name: String, out: Int, in: Int) = Seq(tensor(s"$name.weight", out, in), tensor(s"$name.bias", out))
    val metadata = Seq("general.architecture" -> Meta.Str("clip"), "clip.projector_type" -> Meta.Str("qwen3vl_merger"), "clip.vision.patch_size" -> Meta.Num(16),
      "clip.vision.spatial_merge_size" -> Meta.Num(2), "clip.vision.embedding_length" -> Meta.Num(width), "clip.vision.attention.head_count" -> Meta.Num(2),
      "clip.vision.block_count" -> Meta.Num(1), "clip.vision.projection_dim" -> Meta.Num(SlidingWindowFixture.dim), "clip.vision.attention.layer_norm_epsilon" -> Meta.Real(1e-6f))
    val norms = Seq("v.blk.0.ln1", "v.blk.0.ln2", "v.post_ln").flatMap(n => Seq(tensor(s"$n.weight", width), tensor(s"$n.bias", width)))
    val tensors = norms ++ linear("v.blk.0.attn_qkv", 3 * width, width) ++ linear("v.blk.0.attn_out", width, width) ++ linear("v.blk.0.ffn_up", 2 * width, width) ++
      linear("v.blk.0.ffn_down", width, 2 * width) ++ linear("mm.0", rows, rows) ++ linear("mm.2", SlidingWindowFixture.dim, rows) ++
      Seq(tensor("v.patch_embd.weight", width, 3, 16, 16), tensor("v.patch_embd.bias", width), tensor("v.position_embd.weight", 16, width))
    val alone = load(experts = true, spares = false)
    MadeUpGguf.withFile(metadata, tensors) { file =>
      val seen = load(experts = true, spares = false, projector = Some(GgufFile.open(file.path)))
      assertEquals((seen.asked.head, seen.laid), (alone.asked.head, 0))
    }
  }

  test("an image encoder that cannot give way lies on the device when the rows of a pass are chosen, all of it and not only what a count knows") {
    val alone = load(experts = true, spares = false)
    scallama.vision.Gemma4TowerFixture.withFile(heads = 1, dim = SlidingWindowFixture.dim) { file =>
      val seen = load(experts = true, spares = false, projector = Some(GgufFile.open(file.path)))
      assertEquals(alone.laid, 0)
      assert(seen.laid > file.tensors.keysIterator.count(_.startsWith("v.blk.")), clues(seen.laid))
      assertEquals(seen.asked.head, alone.asked.head)
    }
  }

  test("a draft model counts against the larger pass with its own cache") {
    val alone = load(experts = true, spares = false)
    SlidingWindowFixture.modelFile(2, everywhere = true, trained = 8192, assistant = true) { file =>
      val seen  = load(experts = true, spares = false, draft = Some(GgufFile.open(file.path)))
      val needs = scallama.model.DeviceNeeds(file, None, ModelConfig.fromGguf(file), Transformer.DefaultBatch, 4096, _ * 2L)
      assertEquals(seen.asked.head - alone.asked.head, needs.needs(4096))
    }
  }

  test("a dense model is never asked about the larger pass") {
    val seen = load(experts = false, spares = true)
    assertEquals(seen.asked, Nil)
    assert(!seen.rows.contains(LoadParts.LargerPass), clues(seen.rows.distinct.sorted))
  }

  test("the device is asked for every weight and the cache of every slot at the whole context, with the larger pass") {
    val one    = load(experts = true, spares = false)
    val two    = load(experts = true, spares = false, parallel = 2)
    val longer = load(experts = true, spares = false, context = 8192)
    SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = true, trained = 8192, assistant = true) { file =>
      val config  = ModelConfig.fromGguf(file)
      val native  = (width: Int) => width * 2L
      def needs(context: Int, slots: Int) = LoadParts.largerPassNeeds(file, config, context, slots, native, 0L, 0L).get
      val experts = file.tensors.values.filter(_.name.contains("_exps")).map(_.data.byteSize()).sum
      assertEquals(one.asked.head, needs(4096, 1))
      assertEquals(two.asked.head, needs(4096, 2))
      assertEquals(longer.asked.head, needs(8192, 1))
      assert(experts > 0 && needs(4096, 1) > experts, clues(experts, needs(4096, 1)))
      assert(needs(4096, 2) > needs(4096, 1) && needs(8192, 1) > needs(4096, 1))
    }
  }

  test("an automatic context asks for the initial caches rather than the 32,768-position default, while an explicit context asks for itself") {
    SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = true, trained = 65536, assistant = true) { file =>
      val config = ModelConfig.fromGguf(file)
      val native = (width: Int) => width * 2L
      def needs(context: Int) = LoadParts.largerPassNeeds(file, config, context, 4, native, 0L, 0L).get
      val firstNeeds = needs(scallama.model.SessionCache.First)
      val autoNeeds  = needs(config.automaticContext)
      assert(autoNeeds > firstNeeds, clues(firstNeeds, autoNeeds))
      // A device that holds every expert beside four initial caches (4,096) but not beside four 32,768 caches.
      val allowance = (firstNeeds + autoNeeds) / 2
      def run(automatic: Boolean): (Seq[Long], Seq[Int]) =
        val asked = ArrayBuffer.empty[Long]
        val sizes = ArrayBuffer.empty[Int]
        val cpu   = CpuBackend()
        val backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
          val arguments = Option(args).toSeq.flatten
          (method.getName, arguments) match
            case ("spares", Seq(bytes: java.lang.Long)) => asked += bytes.longValue; java.lang.Boolean.valueOf(bytes.longValue <= allowance)
            case ("deviceMemory", _) => Some(MemoryUse(1L << 40, 1L << 40))
            case (name, values) =>
              if name == "alloc" then sizes += values.head.asInstanceOf[Integer].intValue
              try method.invoke(cpu, values*)
              catch case wrapped: InvocationTargetException => throw wrapped.getCause
        ).asInstanceOf[Backend]
        val options = EngineOptions(device = Device.Cpu, contextSize = config.automaticContext, contextAsFits = automatic, parallel = 4)
        Using.resource(Engine("model", GgufFile.open(file.path), _ => None, None, options, Some(() => backend)))(_ => ())
        asked.toSeq -> sizes.toSeq.filter(_ % SlidingWindowFixture.dim == 0).map(_ / SlidingWindowFixture.dim)
      val (autoAsked, autoRows) = run(automatic = true)
      val (fixedAsked, fixedRows) = run(automatic = false)
      assertEquals(autoAsked, Seq(firstNeeds))
      assertEquals(fixedAsked, Seq(autoNeeds))
      assert(autoRows.contains(LoadParts.LargerPass), clues(autoRows.distinct.sorted))
      assert(!fixedRows.contains(LoadParts.LargerPass), clues(fixedRows.distinct.sorted))
    }
  }
