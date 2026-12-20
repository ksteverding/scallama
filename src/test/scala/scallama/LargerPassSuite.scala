package scallama

import java.lang.reflect.{InvocationTargetException, Proxy}
import scallama.backend.{Backend, CpuBackend, MemoryUse}
import scallama.gguf.GgufFile
import scallama.model.{ModelConfig, SlidingWindowFixture, Transformer}
import scala.collection.mutable.ArrayBuffer
import scala.util.Using

/** Passes of `LoadParts.LargerPass` rows for a model of experts where the device holds it at its
  * whole context with room to spare (`Backend.spares`), and of the default elsewhere.
  */
class LargerPassSuite extends munit.FunSuite:
  private final case class Seen(asked: Seq[Long], rows: Seq[Int])

  // Loads the model on a processor that says `spares`, and returns what it was asked and the
  // rows of the buffers the model took for a pass (its width times the rows).
  private def load(experts: Boolean, spares: Boolean, context: Int = 4096, parallel: Int = 1, stable: Boolean = false): Seen =
    val asked = ArrayBuffer.empty[Long]
    val sizes = ArrayBuffer.empty[Int]
    val cpu   = CpuBackend()
    val backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val arguments = Option(args).toSeq.flatten
      (method.getName, arguments) match
        case ("spares", Seq(bytes: java.lang.Long)) => asked += bytes.longValue; java.lang.Boolean.valueOf(spares)
        case ("deviceMemory", _) => Some(MemoryUse(1L << 40, 1L << 40))
        case (name, values) =>
          if name == "alloc" then sizes += values.head.asInstanceOf[Integer].intValue
          try method.invoke(cpu, values*)
          catch case wrapped: InvocationTargetException => throw wrapped.getCause
    ).asInstanceOf[Backend]
    SlidingWindowFixture.modelFile(3, everywhere = true, routedFirst = experts, trained = 8192, assistant = true) { file =>
      val options = EngineOptions(device = Device.Cpu, contextSize = context, parallel = parallel, stableBatching = stable)
      Using.resource(Engine("model", GgufFile.open(file.path), _ => None, None, options, Some(() => backend)))(_ => ())
      val rows = sizes.toSeq.filter(_ % SlidingWindowFixture.dim == 0).map(_ / SlidingWindowFixture.dim)
      Seen(asked.toSeq, rows)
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
      def needs(context: Int, slots: Int) = LoadParts.largerPassNeeds(file, None, config, context, slots, native, 0L).get
      val experts = file.tensors.values.filter(_.name.contains("_exps")).map(_.data.byteSize()).sum
      assertEquals(one.asked.head, needs(4096, 1))
      assertEquals(two.asked.head, needs(4096, 2))
      assertEquals(longer.asked.head, needs(8192, 1))
      assert(experts > 0 && needs(4096, 1) > experts, clues(experts, needs(4096, 1)))
      assert(needs(4096, 2) > needs(4096, 1) && needs(8192, 1) > needs(4096, 1))
    }
  }
