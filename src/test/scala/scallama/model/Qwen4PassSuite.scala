package scallama.model

import scallama.CardSuite
import scallama.withValue
import java.nio.file.{Files, Path, StandardCopyOption}
import scala.io.Source
import scala.util.Using
import scallama.backend.{Backend, CpuBackend, KvCacheType, KvLayout, KvLost, LendingBenefit, MemorySize, StartProgress, Span, Spilled, StreamSize}
import scallama.cuda.{CudaBackend, CudaStreams, DeviceBudget}
import scallama.cpu.DenseProducts
import scallama.gguf.GgufFile

/** The processor's pass through Qwen4 against llama.cpp (b12969, processor only) on
  * `qwen4/tiny.gguf`, a small file of random weights with every part of the family
  * (`tools/qwen4/tiny_model.py`). `qwen4/tiny-reference.json` holds, per prompt, its tokens
  * and what llama.cpp's `llama-eval-callback` printed of each named tensor
  * (`tools/qwen4/dump_sums.py`): the sum and the first values.
  */
class Qwen4PassSuite extends CardSuite:
  // The optional 35B comparison reads the mapped weights twice and can take over a minute.
  override val cardLimit = scala.concurrent.duration.Duration(5, "min")

  private def read(resource: String) = Using.resource(Source.fromResource(resource))(s => ujson.read(s.mkString)).obj
  // The same of qwen4:35b-a3b (Q4_K_M) for one prompt: the state after each layer and the logits.
  private val reference = read("qwen4/tiny-reference.json") ++ read("qwen4/real-reference.json")
  // The engine maps a model from a file, and the test's resources may lie in an archive.
  private lazy val path: Path =
    val copy = Files.createTempFile("qwen4-tiny", ".gguf")
    Using.resource(getClass.getResourceAsStream("/qwen4/tiny.gguf"))(Files.copy(_, copy, StandardCopyOption.REPLACE_EXISTING))
    copy
  override def afterAll(): Unit = Files.deleteIfExists(path): Unit

  private def tokens(prompt: String): Array[Int] = reference(prompt)("tokens").arr.map(_.num.toInt).toArray
  private def tensor(prompt: String, name: String) = reference(prompt)("tensors").arr.findLast(_("name").str == name).get

  /** llama.cpp prints four decimals of a value and six of a sum of floats. */
  private def assertLike(found: Array[Float], prompt: String, name: String): Unit =
    val expected = tensor(prompt, name)
    val first    = expected("first").arr.map(_.num).toSeq
    assertEquals(found.length, expected("shape").arr.map(_.num.toInt).product, s"$name of '$prompt'")
    for (value, i) <- first.zipWithIndex do assertEqualsDouble(found(i).toDouble, value, 2e-3, s"$name($i) of '$prompt'")
    assertEqualsDouble(found.map(_.toDouble).sum, expected("sum").num, 2e-3 * Math.sqrt(found.length), s"the sum of $name of '$prompt'")

  /** The processor's pass, and the card's where there is a card. */
  private val devices = Seq("the processor" -> false, "a card" -> true)
  private def backendOf(card: Boolean): Backend =
    assume(!card || scallama.Fixtures.hasCuda, "no CUDA device")
    if card then CudaBackend() else CpuBackend()

  private def withModel[A](card: Boolean)(run: Transformer => A): A =
    Using.resource(GgufFile.open(path))(file => Using.resource(backendOf(card))(backend => run(Transformer(backend, file, maxBatch = 64))))

  for (device, card) <- devices; prompt <- Seq("short", "long", "cut", "far") do test(s"the logits after the prompt '$prompt' are llama.cpp's on $device") {
    withModel(card)(model => assertLike(model.newSession(64).eval(Input.tokens(tokens(prompt))), prompt, "result_output"))
  }

  for (device, card) <- devices do test(s"a prompt read token by token, or in two passes, ends in the logits of one pass on $device") {
    withModel(card) { model =>
      val ids      = tokens("long")
      val each     = model.newSession(64)
      val stepwise = ids.map(id => each.eval(Input.tokens(Array(id)))).last
      assertLike(stepwise, "long", "result_output")
      val halves = model.newSession(64)
      halves.eval(Input.tokens(ids.take(11))): Unit
      assertLike(halves.eval(Input.tokens(ids.drop(11))), "long", "result_output")
    }
  }

  for (device, card) <- devices do test(s"sequences read together in one pass each end in the logits of their own pass on $device") {
    withModel(card) { model =>
      val prompts = Seq("cut", "short", "long")
      val logits  = model.evalTogether(prompts.map(prompt => model.newSession(64) -> Input.tokens(tokens(prompt))))
      for (prompt, found) <- prompts.zip(logits) do assertLike(found, prompt, "result_output")
    }
  }

  // Two sequences beyond the indexer's budget choose their blocks in one pass: the second from the middle of a block.
  for (device, card) <- devices do test(s"sequences beyond the indexer's budget read together end in the logits of their own pass on $device") {
    Using.resource(GgufFile.open(path))(file => Using.resource(backendOf(card)) { backend =>
      val model  = Transformer(backend, file, maxBatch = 128)
      val ids    = tokens("far")
      val begun  = model.newSession(64)
      begun.eval(Input.tokens(ids.take(22))): Unit
      val logits = model.evalTogether(Seq(model.newSession(64) -> Input.tokens(ids), begun -> Input.tokens(ids.drop(22))))
      logits.foreach(assertLike(_, "far", "result_output"))
    })
  }

  test("a pass of Qwen4 holds several batches where its experts may have to be fetched") {
    Using.resource(GgufFile.open(path)) { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(Transformer.passRows(config, Transformer.DefaultBatch), 4 * Transformer.DefaultBatch)
      // The larger batch says that every expert is on the device, and without experts none is fetched.
      assertEquals(Transformer.passRows(config, 2 * Transformer.DefaultBatch), 2 * Transformer.DefaultBatch)
      assertEquals(Transformer.passRows(config.copy(experts = None), Transformer.DefaultBatch), Transformer.DefaultBatch)
    }
  }

  // Batches of 15 rows cut the indexer's blocks of 4, and the second begins at another row of its block than the first.
  for (device, card) <- devices do test(s"a pass of several batches ends in the logits of a pass of one on $device") {
    Using.resource(GgufFile.open(path))(file => Using.resource(backendOf(card)) { backend =>
      val model = Transformer(backend, file, maxBatch = 15)
      assertEquals(model.maxPass, 15)
      // As where a load finds that a part of the experts stays off the device.
      model.lengthenPasses()
      assertEquals(model.maxPass, 60)
      val far = Input.tokens(tokens("far"))
      assertLike(model.newSession(64).eval(far), "far", "result_output")
      // Two sequences whose rows meet inside a batch, the second from the middle of a block.
      val begun = model.newSession(64)
      begun.eval(far.take(22)): Unit
      val logits = model.evalTogether(Seq(model.newSession(64) -> Input.tokens(tokens("cut")), begun -> far.drop(22)))
      for (found, prompt) <- logits.zip(Seq("cut", "far")) do assertLike(found, prompt, "result_output")
      // A picture in the first batch: the places of the blocks that the later ones complete.
      assertClose(withPicture(model)(Seq(0, 59)), pictured("after59").arr.map(_.num.toFloat).toArray, 2e-3, "a picture in a pass of several batches")
    })
  }

  test("a pass of several batches brings the experts a layer lacks to the card once") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(GgufFile.open(path)) { file =>
      val experts = file.tensors.values.filter(t => t.name.startsWith("blk.0.") && t.name.contains("_exps")).map(_.data.byteSize()).sum
      def staged(long: Boolean): Long = Using.resource(CudaBackend(expertCacheBytes = Some(experts), expertsBy = Some("upload"))) { backend =>
        val model = Transformer(backend, file, maxBatch = 15, longPasses = Some(long))
        assertLike(model.newSession(64).eval(Input.tokens(tokens("far"))), "far", "result_output")
        backend.expertCache.get.staged
      }
      val (once, each) = (staged(long = true), staged(long = false))
      assert(once > 0 && once <= 4 * 8 && each >= 2 * once, clues(once, each))
    }
  }

  test("a start loads the kernels of the layers with its others, so the first long prompt waits for none") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    val loaded   = new java.util.concurrent.atomic.LongAdder
    val counting = new StartProgress:
      def started(step: StartProgress.Step, total: Option[Long]): Unit = ()
      def advanced(step: StartProgress.Step, by: Long): Unit           = if step == StartProgress.Step.Kernels then loaded.add(by)
      def finished(step: StartProgress.Step): Unit                     = ()
    Using.resource(GgufFile.open(path)) { file =>
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch = 64, positions = 64, slots = 1)
      Using.resource(CudaBackend(preparing = counting, dense = Some(request))) { backend =>
        val atStart = loaded.sum
        assertLike(Transformer(backend, file, maxBatch = 64).newSession(64).eval(Input.tokens(tokens("far"))), "far", "result_output")
        assertEquals(loaded.sum, atStart)
      }
    }
  }

  test("the host reads ahead the rows of the n-gram table that the next pass of a prompt looks up") {
    Using.resource(GgufFile.open(path)) { file =>
      val (shape, table) = (ModelConfig.fromGguf(file).ngrams.get, file.tensor("per_layer_token_embd.weight"))
      val ids = tokens("far")
      val (now, coming) = (Input.tokens(ids.take(20)), Input.tokens(ids.drop(20)))
      val looked = shape.rowsOfPass(coming.length, Seq(NgramShape.Read(0, coming, back => now.lift(now.length - back))))
      val ahead  = shape.rowsOfPass(coming.length, Seq(NgramShape.Read(0, coming, _ => None)))
      val known  = (shape.size - 1) * shape.heads // the windows that reach back into the pass before
      assertEquals(ahead.drop(known).toSeq, looked.drop(known).toSeq)
      val width = table.tpe.byteSize(table.cols)
      def byte(at: Long) = table.data.get(java.lang.foreign.ValueLayout.JAVA_BYTE, at).toLong
      assertEquals(Streams.touch(table, ahead), ahead.map(row => byte(row * width) + byte((row + 1) * width - 1)).sum)
      // The pass that carries what comes next ends in the same logits, and so does the next.
      Using.resource(CpuBackend()) { backend =>
        val model   = Transformer(backend, file, maxBatch = 64)
        val session = model.newSession(64)
        model.evalRows(Seq(session -> now), _ => Sources.none, LogitRows.last(1), None, () => (), retryable = false, decode = false,
          scheduled = false, coming = Seq(coming)): Unit
        assertLike(session.eval(coming), "far", "result_output")
      }
    }
  }

  test("a card that computes in 32-bit floats reads chosen blocks from its float cache") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(GgufFile.open(path))(file => Using.resource(CudaBackend(exact = true)) { backend =>
      assertLike(Transformer(backend, file, maxBatch = 64).newSession(64).eval(Input.tokens(tokens("far"))), "far", "result_output")
    })
  }

  test("a row of an image counts as the image token in the n-gram windows, its own and those after it") {
    Using.resource(GgufFile.open(path)) { file =>
      val shape = ModelConfig.fromGguf(file).ngrams.get
      val image = Array(Input.token(1), Input.row(SourceId(0, Reading.InOrder), 0), Input.token(2))
      val token = Array(1, shape.imageToken, 2).map(Input.token)
      assertEquals(shape.rowsOfPass(3, Seq(NgramShape.Read(0, image, _ => None))).toSeq, shape.rowsOfPass(3, Seq(NgramShape.Read(0, token, _ => None))).toSeq)
    }
  }

  test("a row of a video's frames counts as the video token in the n-gram windows, and one of a picture beside it as the image token") {
    Using.resource(GgufFile.open(path)) { file =>
      val shape = ModelConfig.fromGguf(file).ngrams.get.copy(videoToken = 7)
      val (picture, video) = (SourceId(0, Reading.InOrder), SourceId(1, Reading.InOrder))
      val rows  = Array(Input.token(1), Input.row(video, 0), Input.row(picture, 0), Input.row(video, 1), Input.token(2))
      val token = Array(1, 7, shape.imageToken, 7, 2).map(Input.token)
      assertEquals(shape.rowsOfPass(5, Seq(NgramShape.Read(0, rows, _ => None, _ == video))).toSeq, shape.rowsOfPass(5, Seq(NgramShape.Read(0, token, _ => None))).toSeq)
      // The window of a pass's first row reaches back into a video read before.
      val after = shape.rowsOfPass(1, Seq(NgramShape.Read(0, Array(Input.token(2)), back => Option.when(back == 1)(Input.row(video, 1)), _ == video)))
      assertEquals(after.toSeq, shape.rowsOfPass(1, Seq(NgramShape.Read(0, Array(Input.token(2)), back => Option.when(back == 1)(Input.token(7))))).toSeq)
    }
  }

  // The file's indexer chooses 32 tokens in blocks of 4: 'far' has 59, so its later rows leave blocks out.
  for (device, card) <- devices do test(s"a prompt beyond the indexer's budget, read token by token or in passes that cut blocks, ends in the logits of one pass on $device") {
    withModel(card) { model =>
      val ids  = tokens("far")
      val each = model.newSession(64)
      assertLike(ids.map(id => each.eval(Input.tokens(Array(id)))).last, "far", "result_output")
      val parts = model.newSession(64)
      val ends  = Seq(0, 6, 37, 38, 51, ids.length)
      assertLike(ends.zip(ends.drop(1)).map((from, until) => parts.eval(Input.tokens(ids.slice(from, until)))).last, "far", "result_output")
    }
  }

  for (device, card) <- devices do test(s"the indexer's keys take memory for the positions there is room for, and a sequence that outgrows them reads on on $device") {
    Using.resource(GgufFile.open(path)) { file =>
      val config = ModelConfig.fromGguf(file)
      val ix     = config.indexer.get
      val rooms  = scala.collection.mutable.ArrayBuffer.empty[Int]
      def noted(size: MemorySize) = if Indexing.state(config, 4096).forall(_ != size) then
        assertEquals(size.matrices, 0)
        rooms += size.window / ix.headDim * ix.block
      val backend =
        if card then RecordingBackend(backendOf(card)) { (name, args, delegate) =>
          args match
            case _ :: (size: MemorySize) :: Nil if name == "memory" =>
              noted(size)
              delegate()
            case _ => delegate()
        } else new CpuBackend:
          override def memory(layers: Int, size: MemorySize): Memory = { noted(size); super.memory(layers, size) }
      Using.resource(backend) { b =>
        val session = Transformer(b, file, maxBatch = 64).newSession(4096, paged = false, first = 8, cuts = false, pages = false)
        val ids = tokens("far")
        assertEquals(rooms.toSeq, Seq(8))
        assertLike(ids.grouped(5).map(part => session.eval(Input.tokens(part)).clone()).toVector.last, "far", "result_output")
        assert(rooms.size > 2 && rooms.last >= ids.length && rooms.last < 4096, clues(rooms))
      }
    }
  }

  test("beside lent memory, Qwen4's cache and block index start at 512, grow once for a longer prompt, trim back, and match 4,096") {
    Using.resource(GgufFile.open(path)) { base =>
      val fields = base.metadata.map((k, v) => k -> scallama.MadeUpGguf.meta(v)) + ("qwen4exp.context_length" -> scallama.MadeUpGguf.Meta.Num(8192))
      val tensors = base.tensors.valuesIterator.map(t => scallama.MadeUpGguf.Tensor(t.name, t.shape.toIndexedSeq, f32 = scallama.gguf.Dequant.all(t).toIndexedSeq)).toVector
      scallama.MadeUpGguf.withFile(fields.toSeq, tensors) { file =>
        val config = ModelConfig.fromGguf(file)
        val ix = config.indexer.get
        val ids = Array.tabulate(700)(i => tokens("far")(i % tokens("far").length))
        val expected = Using.resource(CpuBackend()) { plain =>
          val session = Transformer(plain, file, maxBatch = 64).newSession(8192)
          try
            assertEquals(session.reservedPositions, SessionCache.First)
            session.eval(Input.tokens(ids)).clone()
          finally session.release()
        }
        val indexSizes = scala.collection.mutable.ArrayBuffer.empty[Int]
        val kvSizes = scala.collection.mutable.ArrayBuffer.empty[Int]
        val lending = new CpuBackend:
          override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1.0, 1.0))
          override def memory(layers: Int, size: MemorySize): Memory =
            if Indexing.state(config, 8192).forall(_ != size) then
              assertEquals(size.matrices, 0)
              indexSizes += size.window / ix.headDim * ix.block
            super.memory(layers, size)
          override def grownKv(cache: KvCache, wanted: Seq[KvLayout], rows: Int) =
            val res = super.grownKv(cache, wanted, rows)
            res.layout.foreach(kvSizes += _.positions)
            res
        Using.resource(lending) { b =>
          val session = Transformer(b, file, maxBatch = 64).newSession(8192)
          try
            assertEquals((session.reservedPositions, indexSizes.toSeq), (SessionCache.Small, Seq(SessionCache.Small)))
            val found = session.eval(Input.tokens(ids)).clone()
            assertEquals((session.reservedPositions, kvSizes.toSeq, indexSizes.toSeq), (1024, Seq(1024), Seq(SessionCache.Small, 1024)))
            assertClose(found, expected, 1e-5, "512 vs 4,096 on Qwen4")
            assertEquals(session.truncate(0), 0)
            assertEquals((session.reservedPositions, indexSizes.last), (SessionCache.Small, SessionCache.Small))
          finally session.release()
        }
      }
    }
  }

  test("a sequence whose cache and index waited in host memory goes on as one that kept them, from its end, from a mark and anew") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    Using.resource(GgufFile.open(path)) { file =>
      val budget = DeviceBudget()
      budget.withBackend { gpu =>
        val model = Transformer(gpu, file, maxBatch = 64)
        val ids = tokens("far")
        def bits(logits: Array[Float]) = logits.map(java.lang.Float.floatToRawIntBits).toSeq
        def run(away: Boolean): Seq[Seq[Int]] =
          Using.resource(model.newSession(4096, paged = false, first = 8, cuts = false, pages = false)) { session =>
            def leave(): Unit = if away then
              val before = session.reservedPositions
              val loaded = budget.used
              assert(before >= session.position && session.capacity.stow(), clues(before))
              val parked = budget.used
              val layout = SessionCache.layout(model.config, model.maxBatch, model.maxPass)(before)
              val index = model.config.indexMemory(4096, before).toSeq.flatMap(_.devicePlanes(model.config.recurrent.count(!_))).sum
              assertEquals(loaded - parked, gpu.kvCacheBytes(layout) + index)
              assertEquals(session.reservedPositions, 0)
              assert(!session.capacity.stow(), "what is away was given back twice")
              assert(session.usable)
            session.eval(Input.tokens(ids.take(20))): Unit
            session.mark()
            session.eval(Input.tokens(ids.slice(20, 31))): Unit
            leave()
            assertEquals(session.truncate(31), 31)
            val on = bits(session.eval(Input.tokens(ids.drop(31))))
            leave()
            assertEquals(session.truncate(25), 20)
            val back = bits(session.eval(Input.tokens(ids.drop(20))))
            leave()
            assertEquals(session.truncate(0), 0)
            Seq(on, back, bits(session.eval(Input.tokens(ids))))
          }
        assertEquals(run(away = true), run(away = false))
      }
    }
  }

  test("a sequence that lost its cache or its index while they were given up, or found no memory to begin anew, reads its text again") {
    final class Failing(fails: String) extends CpuBackend:
      var short = false
      override private[scallama] def lendingWorth(bytes: Long) = Some(LendingBenefit(1.0, 1.0))
      private def lost = KvLost("injected", IllegalStateException("the free failed"))
      override private[scallama] def stowKv(cache: KvCache, rows: Int): Option[Spilled[KvLayout, KvCache]] =
        if fails == "cache" then throw lost
        Some(new Spilled[KvLayout, KvCache]:
          def bytes = 0L
          def back(size: KvLayout) = fail("rows of a sequence that lost its index came back")
          def close() = ())
      override private[scallama] def stowMemory(memory: Memory, part: MemorySize): Option[Spilled[MemorySize, Memory]] = throw lost
      override def memory(layers: Int, size: MemorySize): Memory =
        if short then throw scallama.cuda.CudaError("no memory", outOfMemory = true)
        super.memory(layers, size)
    Using.resource(GgufFile.open(path)) { file =>
      for fails <- Seq("cache", "index", "beginning") do
        val backend = Failing(fails)
        Using.resource(backend) { b =>
          val session = Transformer(b, file, maxBatch = 64).newSession(4096, paged = false, first = 8, cuts = false, pages = false)
          val ids = Input.tokens(tokens("far"))
          session.eval(ids): Unit
          if fails == "beginning" then
            backend.short = true
            intercept[ContextOverflow](session.truncate(0))
            backend.short = false
          else intercept[KvLost](session.capacity.stow())
          assert(!session.usable, clues(fails))
          assertEquals(session.truncate(ids.length), 0, clues(fails))
          assert(session.usable, clues(fails))
          assertLike(session.eval(ids), "far", "result_output")
        }
    }
  }

  // Read token by token, 'far' keeps keys while every block is read and then chooses, all in the 8-bit cache.
  test("a prompt beyond the indexer's budget reads its chosen blocks from an 8-bit cache, on a card as on the processor") {
    assume(scallama.Fixtures.hasCuda, "no CUDA device")
    def logits(backend: => Backend): Array[Float] =
      Using.resource(GgufFile.open(path))(file => Using.resource(backend) { b =>
        val session = Transformer(b, file, maxBatch = 64).newSession(64)
        tokens("far").map(id => session.eval(Input.tokens(Array(id)))).last
      })
    val (card, processor) = (logits(CudaBackend(kvCacheType = KvCacheType.Q8)), logits(CpuBackend(KvCacheType.Q8)))
    val (cardNative, native) = (logits(CudaBackend()), logits(CpuBackend()))
    assertClose(card, processor, 2e-3, "the 8-bit cache on a card and on the processor")
    // The 8-bit cache rounds the keys and values: near the float cache, not the same, and the
    // card's result lies nearer the processor's in 8 bits than its own in floats.
    def apart(a: Array[Float], b: Array[Float]) = a.indices.map(i => math.abs(a(i) - b(i))).max
    assert(apart(card, processor) < apart(card, cardNative), "the card did not read the 8-bit cache")
    assertClose(processor, native, 5e-2, "the 8-bit cache and the float cache")
  }

  test("a card that scores the blocks of a long pass a few rows at a time ends in the logits of one piece") {
    withModel(card = true) { model =>
      val ids = tokens("far")
      // 3 rows of up to 15 blocks a piece: the 59 rows go in 20 pieces, each seeing more blocks than the one before.
      val pieces = CudaStreams.scoreBytes.withValue(java.lang.Long.valueOf(4L * 15 * 3))(model.newSession(64).eval(Input.tokens(ids)).clone())
      assertLike(pieces, "far", "result_output")
    }
  }

  // A picture of 3 columns and 3 rows, after 6 tokens: its rows share a time, so later rows are not at their place in the sequence,
  // and the block of rows 4 to 7 begins before the picture; 59 rows in all, beyond the indexer's budget.
  private def withPicture(model: Transformer, context: Int = 64)(ends: Seq[Int]): Array[Float] =
    val ids     = tokens("far")
    val source  = SourceId(1, Reading.InOrder)
    val dim     = model.config.dim
    // The picture of tools/qwen4/picture_ref.cpp, which asked llama.cpp for the logits of this prompt.
    val picture = Rows(Array.tabulate(9 * dim)(k => (0.05 * Math.sin(0.37 * (k % dim) + 1.3 * (k / dim))).toFloat), columns = 3)
    val text    = Array.fill(4)(ids.take(50)).flatten
    val inputs  = Input.tokens(text.take(6)) ++ Array.tabulate(9)(Input.row(source, _)) ++ Input.tokens(text.drop(6))
    val session = model.newSession(context)
    ends.zip(ends.drop(1)).map((from, until) => session.eval(inputs.slice(from, until), _ => picture)).last

  private lazy val pictured = read("qwen4/tiny-picture-reference.json")

  // llama.cpp was given the picture's rows with a time, a row and a column each (tools/qwen4/picture_ref.cpp): after 33 rows
  // every block is still read, after 59 the indexer has left blocks out, and after all 209 it reads 8 blocks of 52.
  for (device, card) <- devices; (rows, context) <- Seq(33 -> 34, 33 -> 64, 59 -> 64, 209 -> 256) do
    test(s"the logits after $rows rows of a prompt with a picture are llama.cpp's in a context of $context on $device") {
      val ends = (0 until rows by 60) :+ rows
      withModel(card)(model => assertClose(withPicture(model, context)(ends), pictured(if rows == 209 then "afterAll" else s"after$rows").arr.map(_.num.toFloat).toArray, 2e-3, s"after $rows rows"))
    }

  // Up to 35 rows every block is read: a context beyond that, where the indexer keeps its keys, attends as one within it.
  for (device, card) <- devices do test(s"a prompt with a picture within the indexer's budget ends in the same logits in a context beyond the budget as within it on $device") {
    withModel(card)(model => assertClose(withPicture(model)(Seq(0, 33)), withPicture(model, context = 34)(Seq(0, 33)), 2e-3, "a context beyond the budget and one within"))
  }

  private def assertClose(found: Array[Float], expected: Array[Float], tolerance: Double, clue: String): Unit =
    assertEquals(found.length, expected.length, clue)
    for i <- found.indices do assertEqualsDouble(found(i).toDouble, expected(i).toDouble, tolerance, s"$clue, logit $i")

  // The passes below agree whichever place turns a block's key, as long as the same blocks are chosen: this is what pins the place down.
  test("a block's key turns by the place of its first row, whether the sequence holds that row or the pass brings it") {
    Using.resource(GgufFile.open(path)) { file =>
      val config = ModelConfig.fromGguf(file)
      // A picture of two columns from row 3 on: row 4 is its second cell, away from its place in the sequence.
      val held   = (0 until 3).map(InputPosition.text) ++ Seq(InputPosition(3, 3, 3, 3), InputPosition(3, 3, 4, 3), InputPosition(3, 4, 3, 3), InputPosition(3, 4, 4, 5))
      val coming = (5 until 11).map(InputPosition.text)
      // Rows 7 to 12 complete the blocks of rows 4 to 7 and 8 to 11: the first row of one is held, the other's is the pass's second.
      assertEquals(Indexing.firsts(config, Span(0, 6, 7), held, coming).map(_.toSeq), Some(Seq(3, 3, 4, 6, 6, 6)))
      assertEquals(Indexing.firsts(config, Span(0, 2, 5), held, coming).map(_.toSeq), Some(Seq.empty))
    }
  }

  for (device, card) <- devices do test(s"a prompt with a picture beyond the indexer's budget ends in the same logits however its passes cut blocks and the picture on $device") {
    withModel(card) { model =>
      val whole = withPicture(model)(Seq(0, 59))
      assert(whole.forall(_.isFinite))
      for ends <- Seq(Seq(0, 5, 7, 10, 13, 17, 38, 59), 0 to 59) do assertClose(withPicture(model)(ends), whole, 2e-3, s"passes ending at ${ends.mkString(", ")}")
    }
  }

  test("a prompt with a picture beyond the indexer's budget ends in the processor's logits on a card") {
    assertClose(withModel(card = true)(withPicture(_)(Seq(0, 59))), withModel(card = false)(withPicture(_)(Seq(0, 59))), 2e-3, "card and processor")
  }

  for (device, card) <- devices do test(s"a sequence beyond the budget taken back into a block reads on as one that never went further on $device") {
    withModel(card) { model =>
      val ids     = tokens("far")
      val session = model.newSession(64)
      session.eval(Input.tokens(ids.take(42))): Unit
      session.mark()
      session.eval(Input.tokens(Array(5, 6, 7, 8, 9, 10, 11))): Unit
      assertEquals(session.truncate(42), 42)
      assertLike(session.eval(Input.tokens(ids.drop(42))), "far", "result_output")
    }
  }

  for (device, card) <- devices do test(s"a sequence taken back to a mark reads on as one that never went further on $device") {
    withModel(card) { model =>
      val ids     = tokens("cut")
      val session = model.newSession(64)
      session.eval(Input.tokens(ids.take(6))): Unit
      session.mark()
      session.eval(Input.tokens(Array(5, 6, 7, 8))): Unit
      assertEquals(session.truncate(6), 6)
      assertLike(session.eval(Input.tokens(ids.drop(6))), "cut", "result_output")
    }
  }

  /** The state of all streams after each layer, by the layers themselves, for one sequence read from its beginning. */
  private def layerStates(file: GgufFile, ids: Array[Int], backend: => Backend): IndexedSeq[Array[Float]] =
    Using.resource(backend) { cpu =>
      val config   = ModelConfig.fromGguf(file)
      val weights  = Weights[cpu.type](cpu, file, config)
      val n        = ids.length
      val stack    = Layers[cpu.type](weights, config, n)
      val embedded = new Array[Float](n * config.dim)
      ids.indices.foreach(i => weights.embed(ids(i), embedded, i * config.dim))
      val x = cpu.alloc(n * config.dim)
      cpu.write(x, embedded, n * config.dim)
      val cache  = cpu.kvCache(KvLayout.dense(n, config.kvWidths.toIndexedSeq))
      val memory = cpu.memory(config.recurrent.count(identity), Indexing.state(config, n).get)
      stack.begin(x, n, i => Some(ids(i)), config.ngrams.get.rowsOfPass(n, Seq(NgramShape.Read(0, Input.tokens(ids), _ => None))))
      // A prompt beyond what attention reads whole reads the blocks its indexer chooses, as a session does.
      val index = config.indexMemory(n).map(cpu.memory(config.recurrent.count(!_), _))
      val run   = stack.Run(cache, Some(memory), Span(0, n, 0), None, index = index)
      (0 until config.layers).map { l =>
        stack(l, x, n, Seq(run))
        stack.streamState(n).get
      }
    }

  /** llama.cpp names the state after layer `l` `l_last-l`, and keeps only the last row of the
    * last layer. A deviation is measured against the root mean square of the state.
    */
  private def assertLayers(file: GgufFile, prompt: String, tolerance: Double, backend: => Backend): Unit =
    val deviations = for (state, l) <- layerStates(file, tokens(prompt), backend).zipWithIndex yield
      val expected = tensor(prompt, s"l_last-$l")
      val size     = expected("shape").arr.map(_.num.toInt).product
      val found    = state.takeRight(size)
      val scale    = Math.sqrt(found.map(v => v.toDouble * v).sum / size)
      // Four decimals are printed of a value, so a small state says little by its first values.
      val first = if size < state.length then 0.0 else
        expected("first").arr.map(_.num).zipWithIndex.map((value, i) => (Math.abs(found(i) - value) - 5e-5).max(0.0) / scale).max
      first.max(Math.abs(found.map(_.toDouble).sum - expected("sum").num) / (scale * Math.sqrt(size)))
    val beyond = deviations.zipWithIndex.filter(_(0) > tolerance)
    assert(beyond.isEmpty, s"'$prompt' deviates after layers ${beyond.map((d, l) => f"$l by $d%.4f").mkString(", ")}; all: ${deviations.map(d => f"$d%.4f").mkString(" ")}")

  for (device, card) <- devices; prompt <- Seq("short", "long", "cut", "far") do test(s"the streams after every layer of the prompt '$prompt' are llama.cpp's on $device") {
    Using.resource(GgufFile.open(path))(assertLayers(_, prompt, 2e-3, backendOf(card)))
  }

  test("a Qwen4 pass adds its shared expert while updating the streams in one backend call") {
    Using.resource(GgufFile.open(path)) { file =>
      val calls = new java.util.concurrent.atomic.AtomicInteger
      val fused = new CpuBackend:
        override private[scallama] def addSharedToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf, expert: Buf, gate: Buf): Unit =
          calls.incrementAndGet()
          super.addSharedToStreams(state, n, size, out, shares, expert, gate)
      val manual = new CpuBackend:
        override private[scallama] def addSharedToStreams(state: Buf, n: Int, size: StreamSize, out: Buf, shares: Buf, expert: Buf, gate: Buf): Unit =
          gateBy(expert, gate, n, size.dim)
          add(out, expert, n * size.dim)
          addToStreams(state, n, size, out, shares)
      val ids = tokens("short")
      val fusedStates  = layerStates(file, ids, fused)
      val manualStates = layerStates(file, ids, manual)
      assertEquals(calls.get(), ModelConfig.fromGguf(file).layers)
      for ((found, expected), l) <- fusedStates.zip(manualStates).zipWithIndex do
        assert(found.sameElements(expected), clues(l, scallama.Fixtures.relativeError(found, expected)))
    }
  }

  private def realModel = scallama.Fixtures.qwen4Model
  // Expanding the 35B weights would exceed the test heap.
  private def mappedCpu(file: GgufFile) = CpuBackend(products = Some(DenseProducts.mapped(file.tensors.values)))

  test("the streams after every layer of qwen4:35b-a3b are llama.cpp's, where the model is at hand") {
    assume(realModel.isDefined, s"requires local ${scallama.Fixtures.Qwen4}")
    Using.resource(GgufFile.open(realModel.get))(file =>
      Seq("capital", "haiku").foreach(assertLayers(file, _, 2e-3, mappedCpu(file))))
  }

  // A separate FP64 pass over the same five tokens. See docs/model-validation.md.
  // Resume for the last token, so the convolution and n-grams must reach into the prefix.
  for (label, card) <- Seq("the processor" -> false, "exact CUDA" -> true) do test(s"the Qwen4 next-token scores after resuming agree with FP64 on $label") {
    val digest = "sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5"
    assume(realModel.exists(p => p.getFileName.toString == digest && Files.isRegularFile(p)), "requires the recorded Qwen4 Q4_K_M")
    assume(!card || scallama.Fixtures.hasCuda, "no CUDA device")
    val prompt = tokens("capital")
    val expected = Seq(11751 -> -1.1675570, 31586 -> -2.3940258, 1259 -> -2.5391814, 3750 -> -2.5867093)
    Using.resource(GgufFile.open(realModel.get)) { file =>
      def device: Backend = if card then CudaBackend(exact = true) else mappedCpu(file)
      Using.resource(device) { backend =>
        val model = Transformer(backend, file, maxBatch = prompt.length, positions = prompt.length)
        Using.resource(model.predictor(prompt.length)) { draft =>
          Using.resource(model.newSession(prompt.length)) { session =>
            session.eval(Input.tokens(prompt.init)): Unit
            draft.advance(prompt.tail, 0, ask = false): Unit
            val actual = scallama.sampling.Sampler.topLogProbs(session.eval(Input.tokens(prompt.takeRight(1))), expected.size)
            assertEquals(actual.map(_._1), expected.map(_._1), clues(actual))
            for ((_, p), (_, q)) <- actual.zip(expected) do assertEqualsDouble(p, q, 0.0002, clues(actual))
            // The same final target streams paired with two different next tokens.
            assertEquals(draft.advance(Array(11751), prompt.length - 1, ask = true), Some(13))
            assertEquals(draft.advance(Array(114), prompt.length - 1, ask = true), Some(1076))
          }
        }
      }
    }
  }
