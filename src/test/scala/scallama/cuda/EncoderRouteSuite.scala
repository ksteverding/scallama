package scallama.cuda

import scallama.backend.Closing
import scala.util.Using
import scallama.{CardSuite, Fixtures}
import scallama.gguf.{GgmlType, GgufFile}
import scallama.model.{ModelConfig, ModelStore}

class EncoderRouteSuite extends CardSuite:
  test("Gemma is refused at load if a noncausal head has no CUDA route") {
    val path = ModelStore.resolve("embeddinggemma-2:740m").toOption
    assume(path.isDefined, "EmbeddingGemma 2 is absent")
    Using.resource(GgufFile.open(path.get)) { file =>
      val config = ModelConfig.fromGguf(file)
      val widths = config.attention.map(_.headDim).toSet
      val error = intercept[IllegalArgumentException](EncoderAttention.checkWhole(config, false, false, widths - widths.head))
      assert(error.getMessage.contains("cuBLAS"))
      EncoderAttention.checkWhole(config, false, false, widths)
      EncoderAttention.checkWhole(config, true, false, Set.empty)
      EncoderAttention.checkWhole(config, false, true, Set.empty)
      val invalid = config.copy(attention = config.attention.map(_.copy(kvHeads = config.heads + 1)))
      assert(intercept[IllegalArgumentException](EncoderAttention.checkWhole(invalid, false, false, widths)).getMessage.contains("KV heads"))
    }
  }

  test("encoder attention can force either route and refuses an unavailable grouped route") {
    assert(!EncoderAttention.grouped(Some(EncoderAttention.Route.Portable), true))
    assert(EncoderAttention.grouped(Some(EncoderAttention.Route.Grouped), true))
    assert(!EncoderAttention.grouped(None, false))
    intercept[IllegalArgumentException](EncoderAttention.grouped(Some(EncoderAttention.Route.Grouped), false))
    val sized = EncoderAttention.Route.values.filter(_.warps.isDefined)
    assertEquals(sized.map(_.name).toList, List("grouped-1", "grouped-2", "grouped-4", "grouped-8"))
    for (route, warps) <- sized.zip(Seq(1, 2, 4, 8)) do
      assertEquals(EncoderAttention.block(Some(route), 8, 16, 1, 1).warps, warps)
    intercept[IllegalArgumentException](EncoderAttention.block(Some(EncoderAttention.Route.Eight), 4, 16, 1, 1))
  }

  test("forcing a product route restores identical measured costs and pins the same weights in a partial cache") {
    assume(Fixtures.hasCuda, "requires CUDA")
    import Calibration.{Measured, Route, Sample}
    Using.resource(Driver()) { driver =>
      val memory = DeviceMemory(driver)
      val kernels = Kernels(driver, exact = false, FileStore.byDefault, memory)
      try
        val format = GgmlType.Q8_0
        assume(kernels.tiled.contains(format), "needs quantized product tiles")
        val kept = MeasureStore(FileStore(None), "encoder route comparison")
        val rows = 64
        def matrix(h: Int, w: Int, gain: Double) =
          val bytes = format.byteSize(h.toLong * w)
          val ptr = memory.alloc(bytes)
          driver.zero(ptr, bytes)
          val sample = Measured(Seq(Sample(Route.RowWise, rows, 10), Sample(Route.Float16, rows, 1)), Seq(rows -> None), gain)
          kept(s"product $format $h $w $rows") = sample.written
          CudaBackend.DevWeight(ptr, format, h, w)
        val expensive = matrix(4096, 1024, 8)
        val weights = Vector.fill(10)(matrix(2048, 2048, 1)) :+ expensive
        def pinned(only: Option[Route], encoder: Boolean) =
          val cache = DecodedWeights(memory, () => true, most = 64L << 20)
          val products = Products(driver, memory, kernels, None, 9, None, None, cache,
            only = only, remembered = Some(kept), rowWarps = Some(1), encoder = encoder)
          try
            products.calibrate(weights.map(w => Seq(w -> rows)))
            weights.filter(w => cache.holds(w.ptr))
          finally cache.giveBack(): Unit
        val auto = pinned(None, encoder = true)
        assert(auto.contains(expensive) && auto.size < weights.size)
        assertEquals(pinned(Some(Route.RowWise), encoder = true), auto)
        assert(pinned(Some(Route.RowWise), encoder = false).isEmpty)
      finally Closing.inOrder(() => kernels.unload(), () => memory.release())
    }
  }

  test("short-shape decisions use successful complete passes, interleave routes and stop the clock once settled") {
    var selected = "load"
    var clock = 0L
    var reads = 0
    val choice = EncoderPassTrials.Choice("example", Vector("load", "rows", "library"), selected = _)
    val trials = EncoderPassTrials(Seq(choice), () => { reads += 1; clock })
    val tried = scala.collection.mutable.ArrayBuffer.empty[String]
    for _ <- 0 until 30 do trials.run {
      tried += selected
      clock += (if selected == "rows" then 10 else 30)
    }
    assertEquals(tried.take(6).toList, List("load", "rows", "library", "library", "rows", "load"))
    assertEquals(tried.takeRight(6).toSet, Set("rows"))
    assertEquals(reads, 48)
    val failed = EncoderPassTrials(Seq(choice))
    intercept[IllegalStateException](failed.run(throw IllegalStateException("readback")))
    assertEquals(selected, "load")
  }

  test("encoder calibration follows the installed product images and survives unrelated source moves") {
    def fingerprint(products: Seq[(String, KernelCode)]) =
      val images = new EncoderImages
      products.foreach(images.loaded)
      images.key
    val row = "kernels.cu" -> KernelCode.Device(IArray[Byte](1, 2, 3))
    val tensor = "tensor.cu" -> KernelCode.Ptx("product ptx")
    val key = fingerprint(Seq(row, tensor))
    assertEquals(fingerprint(Seq(tensor, "attention.cu" -> KernelCode.Ptx("different attention"), row)), key)
    assertNotEquals(fingerprint(Seq(row)), key)
    assertNotEquals(fingerprint(Seq(row, "tensor.cu" -> KernelCode.Ptx("changed product"))), key)
  }

  test("short singleton product trials leave packed rows and other lengths on their original routes") {
    val routes = new EncoderPassTrials.Routes[String, String]
    routes.during(16)(routes.choose("qkv", Some("rows")))
    assertEquals(routes.get("qkv"), None)
    assertEquals(routes.during(17)(routes.get("qkv")), None)
    assertEquals(routes.during(16)(routes.get("qkv")), Some("rows"))
  }

  test("every head width the decoder tiles has a tensor-core encoder route") {
    for width <- Seq(32, 64, 72, 80, 96, 128) do assert(CudaEncoderOps.TiledWidths(width), clues(width))
  }
