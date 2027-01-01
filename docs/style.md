# How scallama is written

scallama is meant to show that an inference engine can be written in Scala as Scala: not Java
or C++ that happens to compile. These are the rules the code follows, with the reason for each
and a place where it can be seen. `StyleSuite` checks the ones a program can check.

A change of style changes nothing that can be seen from outside. What to compare: defaults, fields
that are absent, `null` or of the wrong type, the order of results, entries that appear twice, which
of several faults is reported, when work starts and when memory and files are released.

## Values and types

- **A value that means something gets a type that says so.** Not a tuple, not an `Either` of
  tuples, not a number with a convention. A request the engine turns away is a `Rejection`
  (`Requests.scala`); the feed-forward block of a layer is `Dense` or `Routed`
  (`model/Transformer.scala`); a stretch of rows is a `Run`. A result of two parts is a small
  case class with named fields, not `(Option[Value], Option[Boolean])` (`Choice` in
  `server/MessagesRequest.scala`).
- **One of several kinds is an `enum`**, not a string, a flag or three lists side by side: a tool
  in a request is written, deferred or served (`Offered`, same file).
- **Numbers that are not interchangeable are opaque types.** They cost nothing at run time and
  cannot be mixed up. `DevPtr` is an address in device memory whose only arithmetic is moving
  by a distance (`cuda/Cuda.scala`); an `Input` is a token or a row of an image, packed in an
  `Int` so that a prompt stays a plain array (`model/Input.scala`).
- **Absence is `Option`, never `null`.** Where a Java API answers `null`, it is wrapped at the
  call (`Option(queue.poll())`).
- **No casts and no type tests.** A pattern match or a `collect` says the same and is checked.
- **Data is immutable.** Requests, results, configuration, metadata: case classes and enums.

## Failure

- **What a caller has to reckon with is a value.** A prompt that is too long, an image that
  cannot be read, a request with a wrong field: `Either`, combined in `for` comprehensions
  (`PromptEncoder.scala`, `server/RequestParser.scala`, `audio/Waveform.scala`).
- **Exceptions are for what should not happen**: a failing device, a broken model file, a
  violated precondition (`require`). Loading a model throws; using a loaded one does not.
- **A check that comes back is one method.** `server/JsonFields.scala` knows an object of a
  request and where it stands, checks the type of a field and words the refusal; nobody writes
  that `match` again.
- **A list whose items can fail goes through `traverse`**, not through a fold that carries an
  `Either` along. If the check of an item depends on the items before it, a small class holds what
  has been seen, so that the first fault is still the one reported (`ListReader` in
  `server/ResponsesTools.scala`).

## State

- **Mutable state has an owner and a reason.** A scheduler that one thread runs, a cache, a
  device buffer that a kernel fills. It is private, and the comment says why it may change.
- **A local `var` is a last resort.** A fold, a recursion (`@tailrec`) or `Iterator.unfold`
  usually says it better. `StyleSuite` holds the count of `var`s per file, so a new one is a
  decision.
- **A method may fill a builder, an array or a JSON object that it has just made.** Once it has
  handed the result on, it does not write to it again. What changes between calls belongs to a class
  that says what changes it and when it is cleared; this holds for a mutable collection in a `val` too.
- **`while` is for the numeric helpers.** Loops over arrays go through `loop`, `sumOf`, `countOf` and
  `argMax` (`Loops.scala`): inline methods that compile to the while loop one would write by
  hand, without a closure or boxing. Everything else is collection code. A queue or a wait for a
  condition may need a loop of its own; its comment says what ends it.
- **A long inline loop is a statement, not an operand.** `val best = argMax(n)(…)` or a call
  to a method whose body is the loop; not `Distribution(Array(argMax(n)(…)), …)`. The loop is
  pasted where it is used, and inside an expression that leaves values on the JVM's operand
  stack while it runs. The JIT cannot switch a running loop to compiled code in that state
  ("OSR starts with non-empty stack"), so the loop is interpreted until the method around it
  has been called often enough to be compiled as a whole. For a loop over a vocabulary that
  runs once per token this cost 2 to 4 ms per token for the first thousand tokens of a
  process. Short loops inside methods that are called often are not affected.

## Threads

- **State belongs to one thread where that is possible.** Where it does not, the comment says which
  thread writes it, which reads it, and which lock, queue or atomic operation lies between.
- **Whoever waits can be woken.** The comment says by whom, also after a failure or an interruption.
- **The end is planned too**: who closes a resource, and from when on a buffer may be used again. If
  a caller stops waiting, the work it waited for may still run on another thread.

## Speed

- **Speed first, idiomatic code second.** Where both cannot be had, the faster form stays, with a
  comment that says so. The per-token path and prompt reading are timed before and after a change, alternating old and new builds on the same machine (thermal drift is
  larger than most differences).
- **Where the machine needs it, say so.** `CpuBackend.dot` keeps four sums side by side for the
  JIT; `topIndices` keeps the best few in order. Each has a comment that says why it is written
  for the machine.
- `backend/AttentionVectors.scala` keeps its independent products and softmax reductions in
  local vector accumulators. These are the mutable registers inside the numeric loop.
- **Zero-cost abstractions are preferred to both hand-written loops and boxed collections**:
  `inline` with `inline` function parameters, opaque types, `IArray`, union types for kernel
  arguments, type members (`Backend#Buf`) that keep device and host buffers apart at compile
  time.

## Structure

- **One concern per file, and no file has much code.** `StyleSuite` holds a limit of 400
  lines of code; comments and blank lines do not count, so documentation never has to be
  cut or a file split to make room for it. The engine is
  requests, prompt encoding, scheduling and a facade; the CUDA backend is pointers and driver,
  memory, kernels, the expert cache and the operations; each chat format has its file.
- **A method does one thing and fits on a screen.** A `match` whose cases have bodies of their own
  names them as methods.
- **Arguments that travel together are a small case class** (`Capabilities` in
  `server/AgentHistory.scala`). A flag, and any argument that could be mistaken for its neighbour, is
  named at the call. If the steps of a method need different parts of a long list, it is split.
- **Type classes where behaviour depends on a type**: `MetaReader[A]` gives `file[Int](key)`
  and `file.get[IArray[String]](key)` (`gguf/Gguf.scala`).
- **Extension methods give foreign types the operations the code needs** (`MemorySegment.u8`,
  `IndexedSeq.runs`, `Seq[Either].sequence`).
- **`export` forwards, inheritance does not** (`Engine` exports what its prompt encoder knows).
- **The CPU backend is the specification.** It is written to be read; every GPU kernel is
  tested against it.

## Comments

A comment says what the code cannot: why, and what holds. It states what is true now, not how
the code came to be. It uses the usual terms of the field; words of our own are avoided, and
`CommentStyleSuite` refuses those that readers did not understand.
