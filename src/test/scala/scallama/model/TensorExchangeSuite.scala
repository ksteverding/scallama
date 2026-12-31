package scallama.model

class TensorExchangeSuite extends munit.FunSuite:
  import TensorExchange.Message

  private def copies(rows: Vector[Array[Float]], ranks: Int, expected: Vector[Float]): Unit =
    assertEquals(rows.map(_.toVector), Vector.fill(ranks)(expected))
    for i <- rows.indices; j <- 0 until i do assert(rows(i) ne rows(j))

  test("one rank keeps the input bits in separate buffers and sends nothing") {
    val exchange = TensorExchange(1)
    val row = Array(-0f, 1.25f)
    val results = exchange.broadcast(0, row) ++ exchange.sum(Vector(row)) ++ exchange.gather(Vector(row))
    copies(results, 3, row.toVector)
    results.foreach { got =>
      assert(got ne row)
      assertEquals(java.lang.Float.floatToRawIntBits(got(0)), Int.MinValue)
    }
    assert(exchange.messages.isEmpty)
  }

  test("a broadcast from rank three reaches both sides of the ring in two phases") {
    val exchange = TensorExchange(4)
    val row = Array(5f, 7f, 9f)
    val result = exchange.broadcast(3, row)
    row(0) = 0f
    copies(result, 4, Vector(5f, 7f, 9f))
    assertEquals(exchange.messages, Vector(
      Message("broadcast", 0, 3, 0, 12),
      Message("broadcast", 1, 3, 2, 12),
      Message("broadcast", 1, 0, 1, 12)))
  }

  test("two ranks exchange uneven chunks and restart phase numbering for each operation") {
    val exchange = TensorExchange(2)
    val a = Array(1f, 2f, 3f, 4f, 5f)
    val b = Array(7f, 11f, 13f, 17f, 19f)
    copies(exchange.broadcast(0, a), 2, a.toVector)
    val before = exchange.messages
    copies(exchange.sum(Vector(a, b)), 2, Vector(8f, 13f, 16f, 21f, 24f))
    copies(exchange.gather(Vector(a, b)), 2, Vector(1f, 2f, 3f, 4f, 5f, 7f, 11f, 13f, 17f, 19f))
    assertEquals(before, Vector(Message("broadcast", 0, 0, 1, 20)))
    assertEquals(exchange.messages, before ++ Vector(
      Message("sum", 0, 0, 1, 8), Message("sum", 0, 1, 0, 12),
      Message("sum", 1, 0, 1, 12), Message("sum", 1, 1, 0, 8),
      Message("gather", 0, 0, 1, 20), Message("gather", 0, 1, 0, 20)))
  }

  test("each chunk finishes summing on its owner before traveling around the ring") {
    val exchange = TensorExchange(4)
    // Cancellation makes the order of the float additions visible in each chunk's first value.
    val rows = Vector(1e20f, 1f, -1e20f, 3f).zipWithIndex.map { (x, rank) =>
      Array(x, rank.toFloat, x, rank + 1f, x, rank + 2f, x, rank + 3f)
    }
    copies(exchange.sum(rows), 4, Vector(0f, 6f, 1f, 10f, 0f, 14f, 3f, 18f))
    val sent = Vector.tabulate(6, 4)((phase, from) => Message("sum", phase, from, (from + 1) % 4, 8))
    assertEquals(exchange.messages, sent.flatten)
  }

  test("each rank forwards the shard it received and gathers all shards in rank order") {
    val exchange = TensorExchange(4)
    val rows = Vector(Array(0f), Array(1f, 2f), Array(3f, 4f, 5f), Array(6f, 7f, 8f, 9f))
    copies(exchange.gather(rows), 4, Vector.tabulate(10)(_.toFloat))
    val widths = Vector(Vector(4, 8, 12, 16), Vector(16, 4, 8, 12), Vector(12, 16, 4, 8))
    val sent = Vector.tabulate(3, 4)((phase, from) => Message("gather", phase, from, (from + 1) % 4, widths(phase)(from)))
    assertEquals(exchange.messages, sent.flatten)
  }

  test("two rounds of paired sends use only adjacent links and keep the inputs") {
    val exchange = TensorExchange(4, pairs = true)
    val rows = Vector(1e20f, 1f, -1e20f, 3f).zipWithIndex.map((x, rank) => Array(x, rank.toFloat))
    copies(exchange.sum(rows), 4, Vector(0f, 6f))
    assertEquals(rows.map(_(1)), Vector(0f, 1f, 2f, 3f))
    assertEquals(exchange.messages, Vector(
      Message("sum", 0, 1, 0, 8), Message("sum", 0, 0, 1, 8),
      Message("sum", 0, 3, 2, 8), Message("sum", 0, 2, 3, 8),
      Message("sum", 1, 3, 0, 8), Message("sum", 1, 2, 1, 8),
      Message("sum", 1, 1, 2, 8), Message("sum", 1, 0, 3, 8)))
  }
