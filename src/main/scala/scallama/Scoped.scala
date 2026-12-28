package scallama

extension [A](key: ScopedValue[A])
  /** Binds `key` to `value` on this thread for the duration of `work`. The JVM restores any
    * outer binding even if the body throws. A jar compiled on Java 25 must also run on
    * Java 22, where `Carrier.call` takes a different interface. `Carrier.run` is synchronous
    * and takes `Runnable` on both.
    */
  private[scallama] def withValue[B](value: A)(work: => B): B =
    var result = Option.empty[B]
    ScopedValue.where(key, value).run(() => result = Some(work))
    result.get
