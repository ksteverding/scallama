package scallama.tokenizer

class PyJsonSuite extends munit.FunSuite:
  test("a float is written as Python's repr writes it") {
    val numbers = Seq(
      0.0 -> "0.0",
      -0.0 -> "-0.0",
      1.0 -> "1.0",
      42.0 -> "42.0",
      100.0 -> "100.0",
      0.1 -> "0.1",
      0.5 -> "0.5",
      123.456 -> "123.456",
      3.141592653589793 -> "3.141592653589793",
      0.0001 -> "0.0001",
      0.00001 -> "1e-05",
      1.5e-7 -> "1.5e-07",
      1e-7 -> "1e-07",
      1e15 -> "1000000000000000.0",
      1e16 -> "1e+16",
      1.5e16 -> "1.5e+16",
      1.234e20 -> "1.234e+20",
      1e21 -> "1e+21",
      1e23 -> "1e+23",
      1e300 -> "1e+300",
      -2.5e-300 -> "-2.5e-300",
      Double.MaxValue -> "1.7976931348623157e+308",
      1e-323 -> "1e-323",
      java.lang.Double.MIN_VALUE -> "5e-324",
      5.9604644775390625e-8 -> "5.960464477539063e-08",
      6.189700196426902e26 -> "6.189700196426902e+26",
    )
    for (value, expected) <- numbers do assertEquals(PyJson.render(ujson.Num(value)), expected, clues(value))
  }

  test("a float matches Python repr for every power of two and fixed pseudo-random doubles") {
    val lines = scala.util.Using.resource(scala.io.Source.fromResource("pyjson/floats.txt"))(_.getLines().toVector)
    assert(lines.size > 3000, lines.size)
    for line <- lines do
      val space = line.indexOf(' ')
      val bits = line.take(space)
      val expected = line.drop(space + 1)
      val value = java.lang.Double.longBitsToDouble(java.lang.Long.parseUnsignedLong(bits, 16))
      assertEquals(PyJson.render(ujson.Num(value)), expected, clues(bits))
  }

  test("a tool schema writes a small number as Python writes it") {
    val schema = ujson.Obj("type" -> "number", "exclusiveMinimum" -> 1e-7, "default" -> 1.0)
    assertEquals(PyJson.render(schema), """{"type": "number", "exclusiveMinimum": 1e-07, "default": 1.0}""")
  }

  test("a schema keeps an integer token an integer and writes a float token as Python does") {
    val schema = HistoryJson("""{"minimum": 0, "fraction": 1.0, "exponent": 1e3}""")
    assertEquals(PyJson.render(schema), """{"minimum": 0, "fraction": 1.0, "exponent": 1000.0}""")
  }

  test("small integer tokens do not retain their source digits") {
    val body = "[" + List.fill(20000)("123456789").mkString(",") + "]"
    val parsed = HistoryJson(body)
    def count(value: ujson.Value): Int = value match
      case _: HistoryJson.IntegerLiteral => 1
      case ujson.Arr(items)              => items.map(count).sum
      case ujson.Obj(fields)             => fields.values.map(count).sum
      case _                             => 0
    assertEquals(count(parsed), 0)
    assertEquals(HistoryJson.scalar(HistoryJson("-0")), "0")
    assertEquals(HistoryJson.scalar(HistoryJson("9007199254740993")), "9007199254740993")
    assertEquals(PyJson.render(HistoryJson("""{"minimum": 0, "fraction": 1.0}""")), """{"minimum": 0, "fraction": 1.0}""")
  }
