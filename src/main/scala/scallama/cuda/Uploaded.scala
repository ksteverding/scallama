package scallama.cuda

/** What was uploaded last and where, so that it is uploaded again only when it or its place changes.
  *
  * It counts as uploaded once the upload has succeeded. After a failed one nothing does, whatever was
  * there before: the next call uploads anew.
  *
  * @param same whether what was uploaded still holds what is asked for
  */
private[cuda] final class Uploaded[A](same: (A, A) => Boolean):
  private var last = Option.empty[(A, DeviceMemory.Allocation)]

  def apply(asked: A, block: DeviceMemory.Allocation)(upload: A => Unit): A =
    last.collect { case (there, at) if (at eq block) && same(there, asked) => there }.getOrElse {
      last = None
      upload(asked)
      last = Some(asked -> block)
      asked
    }

  def forget(): Unit = last = None
