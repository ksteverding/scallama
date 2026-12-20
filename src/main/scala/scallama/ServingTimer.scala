package scallama

import java.util.concurrent.{ScheduledThreadPoolExecutor, TimeUnit}

private[scallama] object ServingTimer:
  type Alarm = (Long, Runnable) => (() => Unit)
  private lazy val timer =
    val pool = ScheduledThreadPoolExecutor(1, Thread.ofPlatform().daemon().name("serving-deadline").factory())
    pool.setRemoveOnCancelPolicy(true)
    pool

  def every(nanos: Long, observe: Runnable): () => Unit =
    val poll = timer.scheduleAtFixedRate(observe, nanos, nanos, TimeUnit.NANOSECONDS)
    () => { poll.cancel(false); () }

  def schedule(nanos: Long, expire: Runnable): () => Unit =
    val alarm = timer.schedule(expire, nanos, TimeUnit.NANOSECONDS)
    () => { alarm.cancel(false); () }
