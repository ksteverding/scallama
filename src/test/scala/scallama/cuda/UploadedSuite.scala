package scallama.cuda

/** What is on the card is what the last upload that succeeded put there. */
class UploadedSuite extends munit.FunSuite:
  private def place(at: Long) = DeviceMemory.Allocation(DevPtr(at), 64L)

  test("a value is uploaded once to a place, and again when the value or the place changes") {
    val uploads  = scala.collection.mutable.ArrayBuffer.empty[String]
    val uploaded = Uploaded[String](_ == _)
    val (here, there) = (place(4096), place(4096))
    for (value, block) <- Seq("a" -> here, "a" -> here, "b" -> here, "b" -> there, "a" -> there, "a" -> there) do
      assertEquals(uploaded(value, block)(uploads += _), value)
    assertEquals(uploads.toSeq, Seq("a", "b", "b", "a"))
    uploaded.forget()
    uploaded("a", there)(uploads += _): Unit
    assertEquals(uploads.size, 5)
  }

  test("after an upload that failed nothing counts as uploaded, neither the new value nor the one before") {
    for again <- Seq("b", "a") do
      val uploaded = Uploaded[String](_ == _)
      val block    = place(4096)
      var onCard   = ""
      uploaded("a", block)(onCard = _): Unit
      // The transfer can stop anywhere, so what was there before is gone as well.
      intercept[CudaError](uploaded("b", block) { _ => onCard = "half of b"; throw CudaError("upload") }): Unit
      uploaded(again, block)(onCard = _): Unit
      assertEquals(onCard, again)
  }
