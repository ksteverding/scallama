package scallama.model

import java.lang.reflect.{InvocationTargetException, Proxy}
import scallama.backend.Backend

/** Exercise the real backend operations while observing calls at the device boundary. */
private[model] object RecordingBackend:
  def apply(backend: Backend)(handle: (String, List[AnyRef], () => AnyRef) => AnyRef): Backend =
    val proxy = Proxy.newProxyInstance(classOf[Backend].getClassLoader, Array(classOf[Backend]), (_, method, args) =>
      def delegate() =
        try method.invoke(backend, Option(args).getOrElse(Array.empty[AnyRef])*)
        catch case error: InvocationTargetException => throw error.getCause
      handle(method.getName, Option(args).toList.flatten, delegate)
    )
    proxy match
      case backend: Backend => backend
      case _ => throw AssertionError("the test backend was not created")
