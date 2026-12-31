package scallama.model

import java.nio.file.{Files, Path}
import scala.io.Source
import scala.util.Using
import scallama.backend.{CpuBackend, DeltaMemory, ExpertRouting, KvLayout, SquaredExperts, Routes, Routing, Span}
import scallama.gguf.TensorInfo

/** The fixed tokens and all eight boundaries of the F32 Nemotron-H MoE trace. */
class LightningPassSuite extends munit.FunSuite:
  import LayerTrace.{Point, Record}

  private val trace = Using.resource(Source.fromResource("nemotron-h/trace.json"))(s => ujson.read(s.mkString).arr.toVector)
  private val tokens = trace.map(_("token").num.toInt).toArray
  private val mamba = Vector(0, 2, 4)
  private val experts = Vector(1, 3, 6)
  private val tolerance = 2e-5

  private def check(found: Array[Float], expected: ujson.Value, label: String): Double =
    val values = expected.arr
    assertEquals(found.length, values.length, label)
    def difference(i: Int) = Math.abs(found(i).toDouble - values(i).num)
    val i = found.indices.maxBy(difference)
    val error = difference(i)
    assert(error <= tolerance, s"$label at $i was ${found(i)}, expected ${values(i).num}, absolute error $error")
    error

  // The trace keeps three raw values together for each channel, the processor a row for each time.
  private def history(window: Array[Float]): Array[Float] = window.grouped(96).toArray.transpose.flatten

  /** Read the actual scores and choice bias before the scratch is reused. Let the ordinary
    * expert products form the residual, also in the controlled run with tiny sigmoid shares.
    */
  private final class Recording(controlled: Boolean = false) extends CpuBackend:
    val selections = scala.collection.mutable.ArrayBuffer.empty[Routes]
    override private[scallama] def squaredExperts(up: TensorInfo, down: TensorInfo, bias: TensorInfo, used: Int,
        routing: ExpertRouting): SquaredExperts[Buf, Weight] =
      val run = super.squaredExperts(up, down, bias, used, routing)
      val choice = Some(IArray.unsafeFromArray(weight(bias).data))
      (x, by, router, n, out) =>
        val tiny = controlled && up.name == "blk.1.ffn_up_exps.weight"
        val logits = new Array[Float](n * up.shape(0))
        if tiny then java.util.Arrays.fill(logits, -Math.log((1 << 20) - 1.0).toFloat) else matmul(by, n)(router -> logits)
        val routes = Routing.select(logits, n, up.shape(0), used, routing, choice)
        // The publisher adds 1e-20 to the sum. The GGUF recorder floors it at 2^-14.
        // Check that none of the 24 recorded selections activates that floor.
        if !controlled then
          for i <- 0 until n do
            val sum = (0 until used).map { k =>
              val e = routes.experts(i * used + k)
              1.0 / (1.0 + Math.exp(-logits(i * up.shape(0) + e).toDouble))
            }.sum
            assert(sum > 1.0 / 16384, s"${up.name} row $i has selected sigmoid sum $sum")
        selections += routes
        if tiny then nemoOps.get.experts(x, logits, n, up, down, weight(bias), used, routing, out, minimum = 0.0, activate = CpuBackend.ExpertSet.squaredRelu)
        else run(x, by, router, n, out)

  private def checkRoutes(routes: Routes, start: Int, end: Int, layer: Int): Unit =
    val slot = experts.indexOf(layer)
    val expected = trace.slice(start, end).flatMap(_("routes")(slot).arr.map(_.num.toInt))
    assertEquals(routes.experts.toVector, expected, s"positions [$start, $end) block $layer")

  private def points(position: Int): Vector[Point] =
    def at(layer: Int, block: String, state: String) = Point(position, tokens(position), layer, layer, block, state)
    val visits = (0 until 7).toVector.flatMap { l =>
      if mamba.contains(l) then Vector("window", "matrix", "residual").map(at(l, "recurrent", _))
      else if experts.contains(l) then Vector(at(l, "experts", "residual"))
      else Vector("key", "value", "residual").map(at(l, "attention", _))
    }
    at(-1, "input", "residual") +: visits :+ at(-1, "output", "logits")

  test("one residual per physical block, both Mamba planes, keys, values, ranked experts and logits at every step") {
    LightningFiles.tiny { file =>
      Using.resource(Recording()) { cpu =>
        assertEquals(tokens.toVector, Vector(1, 7, 11, 23, 5, 41, 13, 7))
        val collected = Vector.newBuilder[Record]
        LayerCapture.run(cpu, file, tokens)(row => collected += row: Unit)
        val records = collected.result()
        assertEquals(records.map(_.at), trace.indices.toVector.flatMap(points))
        val errors = records.filterNot(_.at.block == "input").map { case Record(at, values) =>
          val row = trace(at.position)
          val expected = at.state match
            case "residual" => row("blocks")(at.layer)
            case "window"   => row("mamba")(mamba.indexOf(at.layer))("history")
            case "matrix"   => row("mamba")(mamba.indexOf(at.layer))("matrix")
            case "key"      => row("keys")
            case "value"    => row("values")
            case "logits"   => row("logits")
            case other      => fail(s"unexpected $other at $at")
          val found = if at.state == "window" then history(values) else values
          at.state -> check(found, expected, at.toString)
        }
        assertEquals(cpu.selections.size, trace.size * experts.size)
        for p <- trace.indices; j <- experts.indices do
          checkRoutes(cpu.selections(p * experts.size + j), p, p + 1, experts(j))
        val maxima = errors.groupMapReduce(_._1)(_._2)(Math.max(_, _))
        println(s"Lightning maximum absolute errors ${maxima.toSeq.sorted.mkString(", ")}")
      }
    }
  }

  test("six sigmoid shares of 2^-20 use the publisher's additive guard in the first expert block") {
    LightningFiles.tiny { file =>
      Using.resource(Recording(controlled = true)) { cpu =>
        val first = Vector.newBuilder[Float]
        LayerCapture.run(cpu, file, tokens.take(1), residualsOnly = true) { row =>
          if row.at.layer == 1 && row.at.state == "residual" then first += row.values(0): Unit
        }
        val selected = cpu.selections.head
        assertEquals(selected.experts.toVector, Vector(3, 2, 1, 6, 7, 5))
        assertEqualsDouble(selected.weights.sum.toDouble, 2.5, 1e-6)
        val residual = first.result()
        assertEquals(residual.size, 1)
        // The controlled reference gives -1.27308606 with the additive guard and -1.18773818 with the floor.
        assertEqualsDouble(residual.head, -1.27308606, tolerance)
      }
    }
  }

  test("every batch and continuation produces the recorded residuals and expert rankings") {
    LightningFiles.tiny { file =>
      Using.resource(Recording()) { cpu =>
        val config = ModelConfig.fromGguf(file)
        val weights = Weights[cpu.type](cpu, file, config)
        val stack = Layers[cpu.type](weights, config, tokens.length)
        for split <- 1 to tokens.length do
          val cache = cpu.kvCache(KvLayout.dense(tokens.length, config.kvWidths.toIndexedSeq))
          val memory = cpu.memory(config.recurrent.count(identity), config.memory.get)
          def batch(start: Int, end: Int): Unit =
            val n = end - start
            val x = cpu.alloc(n * config.dim)
            for i <- 0 until n do weights.embed(tokens(start + i), x, i * config.dim)
            val run = stack.Run(cache, Some(memory), Span(0, n, start), None)
            stack.begin(x, n, i => Some(tokens(start + i)))
            for l <- 0 until config.layers do
              val before = cpu.selections.size
              stack(l, x, n, Seq(run))
              if experts.contains(l) then
                assertEquals(cpu.selections.size, before + 1)
                checkRoutes(cpu.selections.last, start, end, l)
              for i <- 0 until n do
                val row = x.slice(i * config.dim, (i + 1) * config.dim)
                check(row, trace(start + i)("blocks")(l), s"split $split position ${start + i} block $l"): Unit
          batch(0, split)
          if split < tokens.length then batch(split, tokens.length)
      }
    }
  }

  test("the whole prompt and every split agree on all scores and the state at each boundary") {
    LightningFiles.tiny { file =>
      Using.resource(CpuBackend()) { cpu =>
        val model = Transformer(cpu, file, maxBatch = tokens.length)
        def read(session: model.Session, end: Int): Vector[Vector[Float]] =
          val start = session.position
          val rows = session.evalEach(tokens.slice(start, end))
          assertEquals(rows.size, end - start)
          assertEquals(session.position, end)
          for i <- rows.indices do check(rows(i), trace(start + i)("logits"), s"from $start position ${start + i} logits"): Unit
          session.recurrentState.live match
            case Some(memory: DeltaMemory) =>
              assertEquals(memory.maps.length, mamba.size)
              assertEquals(memory.inputs.length, mamba.size)
              for j <- mamba.indices do
                val label = s"after $end tokens block ${mamba(j)}"
                val state = trace(end - 1)("mamba")(j)
                check(memory.maps(j), state("matrix"), s"$label matrix"): Unit
                check(history(memory.inputs(j)), state("history"), s"$label history"): Unit
            case _ => fail("missing processor memory")
          session.cache match
            case cache: CpuBackend.Kv =>
              for p <- 0 until end do
                val offset = cache.layout.layers(5).slot(p) * 16
                check(cache.k(5).slice(offset, offset + 16), trace(p)("keys"), s"position $p keys"): Unit
                check(cache.v(5).slice(offset, offset + 16), trace(p)("values"), s"position $p values"): Unit
            case _ => fail("missing processor cache")
          rows.toVector.map(_.toVector)
        val whole = Using.resource(model.newSession(tokens.length))(read(_, tokens.length))
        for split <- 1 until tokens.length do
          Using.resource(model.newSession(tokens.length)) { session =>
            val prefix = read(session, split)
            assertEquals(prefix ++ read(session, tokens.length), whole, s"split at $split")
          }
      }
    }
  }

  test("a layer-only capture keeps the seven physical visits in file order") {
    LightningFiles.tiny { file =>
      val dir = Files.createTempDirectory(Path.of("target"), "lightning")
      val expected = dir.resolve("expected")
      val actual = dir.resolve("actual")
      try
        LayerTrace.write(expected) { emit =>
          for p <- trace.indices; l <- 0 until 7 do
            emit(Record(Point(p, tokens(p), l, l, "layer", "residual"), trace(p)("blocks")(l).arr.map(_.num.toFloat).toArray))
        }
        LayerCompare.main(Array("capture", "cpu-layers", file.path.toString, actual.toString) ++ tokens.map(_.toString))
        assertEquals(LayerTrace.compare(expected, actual, LayerTrace.Limits(tolerance, 0)), None)
      finally
        Files.deleteIfExists(actual): Unit
        Files.deleteIfExists(expected): Unit
        Files.delete(dir)
    }
  }
