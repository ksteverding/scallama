package scallama.model

import java.lang.reflect.{InvocationTargetException, Proxy}
import scallama.{CardSuite, Fixtures}
import scallama.backend.{Backend, CpuBackend}
import scallama.cuda.CudaBackend
import RecurrentModelFile.file
import scala.util.Using

class RecurrentRecoverySuite extends CardSuite:
  /** Delegate every operation to the real backend, then fail the selected call once.
    * A CUDA update is already on the stream when control returns to the host.
    */
  private class Injected(val operation: String) extends RuntimeException(operation)
  private class Faults(real: Backend):
    private var next = Option.empty[String]
    def after(operation: String): Unit = next = Some(operation)
    val backend: Backend = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      val value = try method.invoke(real, Option(args).getOrElse(Array.empty[AnyRef])*)
                  catch case e: InvocationTargetException => throw e.getCause
      if next.contains(method.getName) then
        next = None
        throw Injected(method.getName)
      value
    ).asInstanceOf[Backend]

  private def check(real: Backend, delta: Boolean): Unit = file(delta) { file =>
    val faults = Faults(real)
    val model = Transformer(faults.backend, file, maxBatch = 8)
    val update = if delta then "deltaNet" else "shortConv"
    def inputs(ids: Int*): Array[Input] = Input.tokens(ids.toArray)
    def expectFault(op: String)(run: => Any): Unit =
      faults.after(op)
      assertEquals(intercept[Injected](run).operation, op)

    val first = model.newSession(32)
    val prompt = inputs(7, 5, 3)
    expectFault(update)(first.eval(prompt))
    assertEquals(first.position, 0)
    assertEquals(first.truncate(0), 0)
    // A mark between failure and retry must itself be a snapshot of clean state.
    first.mark()
    assertEquals(first.eval(prompt).toList, model.newSession(32).eval(prompt).toList)
    first.truncate(0)
    assertEquals(first.eval(prompt).toList, model.newSession(32).eval(prompt).toList)

    val (marked, unmarked, other) = (model.newSession(32), model.newSession(32), model.newSession(32))
    val (prefix, tail) = (inputs(1, 4, 2), inputs(5, 8))
    marked.eval(prefix)
    marked.mark()
    marked.savePromptOutput(scallama.Top(Array(4), Array(1f)), 1)
    marked.eval(tail)
    unmarked.eval(tail)
    other.eval(prompt)
    val parts = Seq(marked -> inputs(9, 1), unmarked -> inputs(2, 3))
    expectFault(update)(model.evalTogether(parts))
    assertEquals((marked.position, unmarked.position, other.position), (prefix.length, 0, prompt.length))
    assertEquals(marked.commonPrefix(prefix ++ tail), prefix.length)
    assert(marked.promptOutput(prefix, 1).isEmpty)
    assertEquals(unmarked.commonPrefix(tail), 0)

    val next = Seq(marked -> (tail ++ inputs(6)), unmarked -> inputs(10, 4))
    expectFault("remember")(model.evalTogether(next))
    val retried = model.evalTogether(next).map(_.toList)
    val freshMarked = model.newSession(32)
    freshMarked.eval(prefix)
    assertEquals(retried, model.evalTogether(Seq(freshMarked -> next(0)(1), model.newSession(32) -> next(1)(1))).map(_.toList))

    // A later read can also be the first indication that a forward failed.
    expectFault("read")(marked.evalEach(Array(13, 21)))
    assertEquals(marked.position, prefix.length)
    val fresh = model.newSession(32)
    fresh.eval(prefix)
    assertEquals(marked.evalEach(Array(13, 21)).map(_.toList), fresh.evalEach(Array(13, 21)).map(_.toList))
    val reference = model.newSession(32)
    reference.eval(prompt)
    assertEquals(other.eval(tail).toList, reference.eval(tail).toList)
  }

  for (name, delta) <- Seq("short convolution" -> false, "delta rule" -> true) do
    test(s"CPU $name recovers after a partial forward") { check(CpuBackend(), delta) }
    test(s"CUDA $name recovers after a partial forward") {
      assume(Fixtures.hasCuda, "CUDA unavailable")
      Using.resource(CudaBackend(exact = true))(check(_, delta))
    }

  private def checkMultimodalSplit(backend: Backend): Unit = file(delta = true) { file =>
    val model = Transformer(backend, file, maxBatch = 16)
    val source = SourceId(1, Reading.InOrder)
    val picture = Rows(Fixtures.randomVector(4 * model.config.dim, 81), columns = 2)
    val text = Input.tokens(Array(1, 4, 2, 5))
    val rest = Array.tabulate(4)(Input.row(source, _)) ++ Input.tokens(Array(3, 7))
    val together = model.newSession(32)
    val split = model.newSession(32)
    def bits(logits: Array[Float]) = logits.map(java.lang.Float.floatToRawIntBits).toList
    // The plain text prefix has identical positions whether its pass also contains the image or not.
    val whole = bits(together.eval(text ++ rest, _ => picture))
    split.eval(text)
    assertEquals(bits(split.eval(rest, _ => picture)), whole)
    val next = Input.tokens(Array(9))
    assertEquals(bits(split.eval(next)), bits(together.eval(next)))
  }

  test("CPU interleaved RoPE preserves logits when the text prefix is a separate pass") {
    Using.resource(CpuBackend())(checkMultimodalSplit)
  }
  test("exact CUDA interleaved RoPE preserves logits when the text prefix is a separate pass") {
    assume(Fixtures.hasCuda, "CUDA unavailable")
    Using.resource(CudaBackend(exact = true))(checkMultimodalSplit)
  }
