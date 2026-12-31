package scallama.gguf

import java.nio.ByteBuffer
import java.nio.ByteOrder.LITTLE_ENDIAN
import java.nio.charset.StandardCharsets.UTF_8
import java.io.RandomAccessFile
import java.nio.file.{Files, Path}
import scala.util.{Try, Using}

/** Damaged files that are made up here: a count or a rank that the bytes of the file do not hold,
  * an alignment that no data can start from, and tensor shapes whose arithmetic leaves the range
  * of a byte count.
  */
class GgufSuite extends munit.FunSuite:
  private def fileWith(tensors: Long, metadata: Long, version: Int = 3)(entries: ByteBuffer => Unit): Array[Byte] =
    val buffer = ByteBuffer.allocate(512).order(LITTLE_ENDIAN)
    buffer.putInt(0x46554747).putInt(version).putLong(tensors).putLong(metadata)
    entries(buffer)
    java.util.Arrays.copyOf(buffer.array, buffer.position)

  private def metadataFile(entries: Int): Array[Byte] =
    val buffer = ByteBuffer.allocate(24 + entries * 32).order(LITTLE_ENDIAN)
    buffer.putInt(0x46554747).putInt(3).putLong(0).putLong(entries)
    for i <- 0 until entries do
      text(buffer, f"key.$i%08d")
      buffer.putInt(4).putInt(i): Unit
    java.util.Arrays.copyOf(buffer.array, buffer.position)

  private def text(buffer: ByteBuffer, value: String): Unit =
    val bytes = value.getBytes(UTF_8)
    buffer.putLong(bytes.length)
    buffer.put(bytes): Unit

  private def refused(bytes: Array[Byte]): String =
    val file = Files.createTempFile("scallama-gguf", ".gguf")
    try
      Files.write(file, bytes)
      Try(GgufFile.open(file)).toEither match
        case Right(opened) =>
          opened.close()
          fail("the damaged file was accepted")
        case Left(GgufError(text)) => text
        case Left(other)           => fail(s"another error than a damaged file: $other")
    finally Files.delete(file)

  test("tensor views also check the element count"):
    val t = TensorInfo("t", IArray(Int.MaxValue, Int.MaxValue, 4), GgmlType.F32, java.lang.foreign.MemorySegment.ofArray(Array.emptyByteArray))
    intercept[ArithmeticException](t.elems)
    assertEquals(t.copy(shape = IArray(Int.MaxValue, Int.MaxValue, 4, 0)).elems, 0L)

  test("a byte count cannot wrap when a tensor is recoded"):
    intercept[ArithmeticException](GgmlType.F32.byteSize(1L << 62))

  test("a metadata array larger than the file is refused before it is allocated"):
    val claimed = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(9).putInt(8).putLong(100_000): Unit
    }
    assert(refused(claimed).contains("beyond the file"))

  test("an array count that would wrap when narrowed is refused"):
    val wrapped = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(9).putInt(8).putLong(1L << 32): Unit
    }
    assert(refused(wrapped).contains("beyond the file"))

  test("a tensor rank larger than the file is refused before it is allocated"):
    val claimed = fileWith(tensors = 1, metadata = 0) { buffer =>
      text(buffer, "t")
      buffer.putInt(100_000).putLong(1).putInt(0).putLong(0): Unit
    }
    assert(refused(claimed).contains("rank"))

  test("the directory names the unreadable IQ1_S expert tensor"):
    val name = "blk.3.ffn_down_exps.weight"
    val file = fileWith(1, 0) { buffer =>
      text(buffer, name)
      buffer.putInt(3).putLong(256).putLong(256).putLong(2).putInt(19).putLong(0): Unit
    }
    val message = refused(file)
    assert(message.contains(name) && message.contains("IQ1_S"), message)

  test("NVFP4 blocks of 40 bytes, which some files have under the same number, are refused"):
    def file(blockBytes: Int) =
      val at = blockBytes * 32 // a whole number of alignments
      val head = fileWith(tensors = 2, metadata = 0) { buffer =>
        for (name, tpe, offset) <- Seq(("a.weight", 40, 0L), ("b.weight", 0, at.toLong)) do
          text(buffer, name)
          buffer.putInt(1).putLong(32 * 64).putInt(tpe).putLong(offset): Unit
      }
      java.util.Arrays.copyOf(head, (head.length + 31) / 32 * 32 + at + 4 * 32 * 64)
    assert(refused(file(40)).contains("NVFP4 blocks are longer"))
    val path = Files.createTempFile("scallama-gguf", ".gguf")
    try
      Files.write(path, file(36))
      Using.resource(GgufFile.open(path))(opened => assertEquals(opened.tensor("a.weight").data.byteSize(), 36L * 32))
    finally Files.delete(path)

  test("NVFP4 blocks of 40 bytes are refused for a single tensor and for the last tensor, while a padded right file is accepted"):
    def made(tensors: Seq[(String, Int, Int, Long)], tail: Int) =
      val head = fileWith(tensors = tensors.size, metadata = 0) { buffer =>
        for (name, tpe, elems, offset) <- tensors do
          text(buffer, name)
          buffer.putInt(1).putLong(elems.toLong).putInt(tpe).putLong(offset): Unit
      }
      java.util.Arrays.copyOf(head, (head.length + 31) / 32 * 32 + tail)
    val single = Seq(("a.weight", 40, 5 * 64, 0L))
    assert(refused(made(single, 5 * 40)).contains("NVFP4 blocks are longer"))
    val last = Seq(("a.weight", 0, 64, 0L), ("b.weight", 40, 5 * 64, 256L))
    assert(refused(made(last, 256 + 5 * 40)).contains("NVFP4 blocks are longer"))
    for padding <- Seq(12, 40) do
      val path = Files.createTempFile("scallama-gguf", ".gguf")
      try
        Files.write(path, made(single, 5 * 36 + padding))
        Using.resource(GgufFile.open(path))(opened => assertEquals(opened.tensor("a.weight").data.byteSize(), 5L * 36))
      finally Files.delete(path)

  test("a negative tensor rank is refused"):
    val negative = fileWith(tensors = 1, metadata = 0) { buffer =>
      text(buffer, "t")
      buffer.putInt(-1).putLong(1).putInt(0).putLong(0): Unit
    }
    assert(refused(negative).contains("rank"))

  test("a tensor dimension beyond what an int addresses is refused before it is narrowed"):
    for huge <- Seq(1L << 31, (1L << 32) + 5) do
      val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
        text(buffer, "token_embd.weight")
        buffer.putInt(2)
        buffer.putLong(8)    // the fastest-changing dimension is written first
        buffer.putLong(huge) // the rows the file declares
        buffer.putInt(0)     // F32
        buffer.putLong(0)    // at the start of the data
        buffer.position(96)  // data start: the header aligned to 32 bytes
        buffer.position(96 + 8 * 5 * 4): Unit // the payload of five such rows
      }
      val message = refused(bytes)
      assert(message.contains("token_embd.weight"), message)
      assert(message.contains(huge.toString), message)

  test("an alignment that is zero or not a power of two is refused"):
    for alignment <- Seq(0, 3) do
      val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
        text(buffer, "general.alignment")
        buffer.putInt(4).putInt(alignment): Unit
      }
      assert(refused(bytes).contains("alignment"), s"alignment $alignment")

  test("a tensor whose dimensions overflow the element count is refused"):
    val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
      text(buffer, "token_embd.weight")
      buffer.putInt(3)
      buffer.putLong(Int.MaxValue.toLong)
      buffer.putLong(Int.MaxValue.toLong)
      buffer.putLong(Int.MaxValue.toLong)
      buffer.putInt(0) // F32
      buffer.putLong(0)
      buffer.position(128): Unit
    }
    val message = refused(bytes)
    assert(message.contains("token_embd.weight"), message)
    assert(message.contains("elements"), message)

  test("a tensor whose block bytes overflow is refused"):
    val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
      text(buffer, "embedding.weight")
      buffer.putInt(2)
      buffer.putLong(Int.MaxValue.toLong)
      buffer.putLong(Int.MaxValue.toLong)
      buffer.putInt(0) // F32: four bytes an element
      buffer.putLong(0)
      buffer.position(128): Unit
    }
    val message = refused(bytes)
    assert(message.contains("embedding.weight"), message)
    assert(message.contains("bytes"), message)

  test("a tensor row that is not whole quantization blocks is refused"):
    val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
      text(buffer, "blk.0.attn_q.weight")
      buffer.putInt(2)
      buffer.putLong(33) // the fastest-changing dimension: a Q4_0 block holds 32 values
      buffer.putLong(1)
      buffer.putInt(GgmlType.Q4_0.id)
      buffer.putLong(0)
      buffer.position(128): Unit
    }
    val message = refused(bytes)
    assert(message.contains("blk.0.attn_q.weight"), message)
    assert(message.contains("block"), message)

  test("a tensor rank outside one to four is refused"):
    for rank <- Seq(0, 5) do
      val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
        text(buffer, "t")
        buffer.putInt(rank)
        for _ <- 0 until rank do buffer.putLong(1): Unit
        buffer.putInt(0)
        buffer.putLong(0)
        buffer.position(128): Unit
      }
      val message = refused(bytes)
      assert(message.contains("rank"), s"rank $rank: $message")

  test("a file whose writer gave every tensor four dimensions has its matrices and vectors, and any other file its shapes as they are"):
    import scallama.MadeUpGguf, MadeUpGguf.Tensor
    def shapes(tensors: Tensor*) = MadeUpGguf.withFile(Nil, tensors)(_.tensors.values.map(_.shape.toSeq).toSeq)
    assertEquals(shapes(Tensor("matrix", Seq(1, 1, 3, 2)), Tensor("vector", Seq(1, 1, 1, 5)), Tensor("one", Seq(1, 1, 1, 1)), Tensor("images", Seq(4, 1, 2, 2))),
      Seq(Seq(3, 2), Seq(5), Seq(1), Seq(4, 1, 2, 2)))
    assertEquals(shapes(Tensor("kernel", Seq(1, 1, 3, 3)), Tensor("vector", Seq(5))), Seq(Seq(1, 1, 3, 3), Seq(5)))
    assertEquals(shapes(Tensor("kernel", Seq(1, 1, 3, 3))), Seq(Seq(1, 1, 3, 3)))

  test("tensor data outside the file is refused before it is sliced"):
    for offset <- Seq(-60L, 1_000_000L, Long.MaxValue) do
      val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
        text(buffer, "t")
        buffer.putInt(1)
        buffer.putLong(1)
        buffer.putInt(0)
        buffer.putLong(offset)
        buffer.position(128): Unit
      }
      val message = refused(bytes)
      assert(message.contains("'t'"), s"offset $offset: $message")
      assert(message.contains("data"), s"offset $offset: $message")

  test("metadata keeps the first position of a repeated key and its last value"):
    val bytes = fileWith(tensors = 0, metadata = 3) { buffer =>
      for (key, value) <- Seq("b" -> 1, "a" -> 2, "b" -> 3) do
        text(buffer, key)
        buffer.putInt(4).putInt(value): Unit
    }
    val file = Files.createTempFile("scallama-gguf", ".gguf")
    try
      Files.write(file, bytes)
      val opened = GgufFile.open(file)
      try
        assertEquals(opened.metadata.keys.toList, List("b", "a"))
        assertEquals(opened.metadata("b"), MetaValue.Num(3))
      finally opened.close()
    finally Files.delete(file)

  test("the high bit of unsigned 16-bit metadata is part of the value"):
    val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(2).putShort(-1): Unit
    }
    withFile(bytes) { path =>
      assertEquals(Using.resource(GgufFile.open(path))(file => file[Int]("x")), 65535)
      assertEquals(GgufFile.summary(path).number("x"), Some(65535L))
    }

  test("an unsigned 64-bit metadata value is rendered as the unsigned number"):
    val bits = -1L
    val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(10).putLong(bits): Unit
    }
    withFile(bytes) { path =>
      Using.resource(GgufFile.open(path)) { opened =>
        assertEquals(opened.metadata("x"), MetaValue.WideUnsigned(bits))
        assertEquals(opened.metadata("x").render, java.lang.Long.toUnsignedString(bits))
        val error = intercept[GgufError](opened[Int]("x"))
        assert(error.message.contains(java.lang.Long.toUnsignedString(bits)), error.message)
      }
    }

  test("the parser grows near-linearly with the number of metadata entries"):
    def openTime(entries: Int): Long =
      val file = Files.createTempFile("scallama-gguf", ".gguf")
      try
        Files.write(file, metadataFile(entries))
        val started = System.nanoTime()
        val opened = GgufFile.open(file)
        try assertEquals(opened.metadata.size, entries)
        finally opened.close()
        System.nanoTime() - started
      finally Files.delete(file)

    openTime(64) // compile the parser and warm the file system before the compared runs
    val small     = 3_000
    val large     = 4 * small
    val smallTime = (1 to 3).map(_ => openTime(small)).min
    val largeTime = (1 to 3).map(_ => openTime(large)).min
    val growth    = largeTime.toDouble / smallTime
    assert(growth < 8.0, s"$small entries took $smallTime ns and $large entries took $largeTime ns (${growth}x): growth is not near-linear")

  private def withFile[A](bytes: Array[Byte], sparseTail: Long = 0L)(run: Path => A): A =
    val path = Files.createTempFile("scallama-gguf", ".gguf")
    try
      Files.write(path, bytes)
      if sparseTail > 0 then Using.resource(new RandomAccessFile(path.toFile, "rw"))(_.setLength(bytes.length + sparseTail))
      run(path)
    finally Files.delete(path)

  private def f32Tensor(buffer: ByteBuffer, name: String, width: Int, offset: Long): Unit =
    text(buffer, name)
    buffer.putInt(1).putLong(width.toLong).putInt(GgmlType.F32.id).putLong(offset): Unit

  private def dataStart(buffer: ByteBuffer): Int = (buffer.position() + 31) / 32 * 32

  // G10-001, G10-012, G10-CL: a count below the bytes left of a file over 4 GiB narrows to another count.
  test("an array count that a file over 4 GiB holds is not narrowed to another count"):
    val count = (1L << 32) + 1
    val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(9).putInt(0).putLong(count): Unit // a list of u8
    }
    withFile(bytes, sparseTail = count) { path =>
      intercept[GgufError](Using.resource(GgufFile.open(path))(_ => ()))
    }

  // G10-013: a count is held to one byte per element, so a list of wider elements reads past the file.
  test("a list of eight-byte values longer than the bytes left is refused as damaged"):
    val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(9).putInt(12).putLong(2).putLong(0): Unit // two f64, the bytes of one
    }
    refused(bytes): Unit

  // G10-002: a stored offset that is not aligned, or that overlaps another tensor, is accepted.
  test("tensor data that is not aligned or that overlaps another tensor is refused"):
    val misaligned = fileWith(tensors = 1, metadata = 0) { buffer =>
      f32Tensor(buffer, "weight", width = 1, offset = 4)
      buffer.position(dataStart(buffer) + 32): Unit
    }
    refused(misaligned): Unit
    val overlapping = fileWith(tensors = 2, metadata = 0) { buffer =>
      f32Tensor(buffer, "first", width = 16, offset = 0)
      f32Tensor(buffer, "second", width = 16, offset = 32)
      buffer.position(dataStart(buffer) + 96): Unit
    }
    refused(overlapping): Unit

  // G10-003: the later of two tensors of one name replaces the earlier.
  test("a tensor name that the file has twice is refused"):
    val bytes = fileWith(tensors = 2, metadata = 0) { buffer =>
      f32Tensor(buffer, "weight", width = 1, offset = 0)
      f32Tensor(buffer, "weight", width = 1, offset = 32)
      val start = dataStart(buffer)
      buffer.putFloat(start, 1f).putFloat(start + 32, 2f).position(start + 64): Unit
    }
    refused(bytes): Unit

  // G10-004, G10-016: an integer beyond an Int is read as another, valid-looking Int.
  test("an integer beyond the range of an Int is not read as another Int"):
    val key = "llama.block_count"
    for (tpe, value) <- Seq(10 -> ((1L << 32) + 1), 4 -> 0xffffffffL) do
      val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
        text(buffer, key)
        buffer.putInt(tpe)
        if tpe == 10 then buffer.putLong(value): Unit else buffer.putInt(value.toInt): Unit
      }
      withFile(bytes)(path => intercept[GgufError](Using.resource(GgufFile.open(path))(_.apply[Int](key))))
    val list = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, key)
      buffer.putInt(9).putInt(10).putLong(1).putLong((1L << 32) + 1): Unit
    }
    withFile(list)(path => intercept[GgufError](Using.resource(GgufFile.open(path))(_.apply[IArray[Int]](key))))

  // Qwen4's hash multipliers: a list of 64-bit numbers too wide for an Int is kept whole.
  test("a list of wide 64-bit numbers is read as longs, and a list of counts as either"):
    val multipliers = Seq(23703573157769L, 20109073645365L, 8052911324071L)
    def listOf(values: Seq[Long]) = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(9).putInt(10).putLong(values.length)
      values.foreach(buffer.putLong)
    }
    withFile(listOf(multipliers))(path => Using.resource(GgufFile.open(path)) { f =>
      assertEquals(f[IArray[Long]]("x").toSeq, multipliers)
      assertEquals(f.get[IArray[Int]]("x"), None)
    })
    withFile(listOf(Seq(0L, 10000019L)))(path => Using.resource(GgufFile.open(path)) { f =>
      assertEquals(f[IArray[Long]]("x").toSeq, Seq(0L, 10000019L))
      assertEquals(f[IArray[Int]]("x").toSeq, Seq(0, 10000019))
    })

  test("open and summary refuse versions outside GGUF 2 and 3"):
    for version <- Seq(1, 4) do
      withFile(fileWith(0, 0, version)(_ => ())) { path =>
        assert(intercept[GgufError](GgufFile.open(path).close()).message.contains(s"version $version"))
        assert(intercept[GgufError](GgufFile.summary(path)).message.contains(s"version $version"))
      }

  // G10-006: a negative count of tensors or metadata reads as none.
  test("negative header counts are refused by open and by summary"):
    for (tensors, metadata) <- Seq((-1L, 0L), (0L, -1L)) do
      withFile(fileWith(tensors, metadata)(_ => ())) { path =>
        intercept[GgufError](Using.resource(GgufFile.open(path))(_ => ()))
        intercept[GgufError](GgufFile.summary(path))
      }

  test("both readers reject a nested or unknown list type before reading the count"):
    for code <- Seq(9, -1, 13) do
      val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
        text(buffer, "x")
        buffer.putInt(9).putInt(code): Unit
      }
      withFile(bytes) { path =>
        val expected = s"$path: unknown metadata type $code"
        assertEquals(intercept[GgufError](Using.resource(GgufFile.open(path))(_ => ())).message, expected)
        assertEquals(intercept[GgufError](GgufFile.summary(path)).message, expected)
      }

  test("a truncated scalar metadata value is refused as damaged"):
    val bytes = fileWith(tensors = 0, metadata = 1) { buffer =>
      text(buffer, "x")
      buffer.putInt(12).putInt(0): Unit // four bytes of an f64 value
    }
    refused(bytes): Unit

  test("summary rejects invalid ranks and both readers reject oversized header counts"):
    for rank <- Seq(0, 5, -1) do
      val bytes = fileWith(tensors = 1, metadata = 0) { buffer =>
        text(buffer, "t")
        buffer.putInt(rank)
        buffer.position(128): Unit // enough bytes even for the five-dimensional directory entry
      }
      withFile(bytes) { path =>
        val error = intercept[GgufError](GgufFile.summary(path))
        assert(error.message.contains(s"rank of $rank"), error.message)
      }
    val count = 1L << 31
    for (tensors, metadata) <- Seq((count, 0L), (0L, count)) do
      withFile(fileWith(tensors, metadata)(_ => ())) { path =>
        intercept[GgufError](Using.resource(GgufFile.open(path))(_ => ()))
        intercept[GgufError](GgufFile.summary(path))
      }

  test("a file on overlayfs keeps its identity although its mapping names the device underneath"):
    // A rented RTX 3090's host, 11 Dec 2026: the file said device 61, its mapping 103:03.
    assert(MappedIdentity.sameFile(Seq(0x103L, 0x03L), Seq(0L, 61L), overlay = true))
    assert(!MappedIdentity.sameFile(Seq(0x103L, 0x03L), Seq(0L, 61L), overlay = false))
    assert(MappedIdentity.sameFile(Seq(8L, 2L), Seq(8L, 2L), overlay = false))

  test("a file takes the tensors it leaves out from another, refuses one it has itself, and closes the other with it"):
    def file(names: String*)(fill: Float) = fileWith(tensors = names.size, metadata = 0) { buffer =>
      names.zipWithIndex.foreach((name, i) => f32Tensor(buffer, name, width = 8, offset = 32L * i))
      buffer.position(dataStart(buffer))
      for _ <- 0 until 8 * names.size do buffer.putFloat(fill): Unit
    }
    withFile(file("weight")(1f)) { model =>
      withFile(file("table", "other", "weight")(2f)) { tables =>
        val (own, lender) = (GgufFile.open(model), GgufFile.open(tables))
        val both = own.supplied(lender, Seq("table", "absent"))
        assertEquals(both.tensors.keySet, Set("weight", "table"))
        assertEquals(both.tensor("table").data.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0), 2f)
        assertEquals(both.tensor("weight").data.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0), 1f)
        assertEquals(both.path, model)
        assertEquals(both.byteSize, Files.size(model) + 32)
        assert(intercept[GgufError](both.supplied(lender, Seq("weight"))).getMessage.contains("has the tensor 'weight' itself"))
        val lent = lender.tensor("table").data
        both.close()
        intercept[IllegalStateException](lent.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0)): Unit
        intercept[IllegalStateException](both.tensor("weight").data.get(java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED, 0)): Unit
      }
    }

  test("a file named for the n-gram table that has none is refused before the model is read"):
    def file(name: String) = fileWith(tensors = 1, metadata = 0) { buffer =>
      f32Tensor(buffer, name, width = 8, offset = 0)
      buffer.position(dataStart(buffer) + 32): Unit
    }
    withFile(file("weight")) { model =>
      withFile(file("another")) { other =>
        val error = intercept[IllegalArgumentException](scallama.EngineLoader.load(model.toString, scallama.EngineOptions(ngramTable = Some(other.toString))))
        assert(error.getMessage.contains("has no n-gram table (per_layer_token_embd.weight)"), error.getMessage)
      }
    }

