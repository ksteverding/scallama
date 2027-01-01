package scallama.server

import java.io.{ByteArrayInputStream, ByteArrayOutputStream, IOException}
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.{CountDownLatch, TimeUnit}
import scala.util.Using
import scallama.{CompletionRequest, Device, Engine, EngineOptions, Prompt}
import scallama.backend.CpuBackend
import scallama.gguf.GgufFile
import scallama.model.{LensWatchSuite, SlidingWindowFixture}
import scallama.sampling.SamplingParams

class LensDeltaSuite extends munit.FunSuite:
  private val path = "/v1/completions"
  private val options = EngineOptions(device = Device.Cpu, contextSize = 128, parallel = 3)
  private def watched(n: Int) = ujson.Obj("prompt" -> " alpha", "stream" -> true, "max_tokens" -> n, "temperature" -> 0,
    "lens" -> ujson.Obj("positions" -> "generated", "watch" -> ujson.Arr("beta"), "top" -> 2))

  private def choices(raw: String) = raw.linesIterator.filter(_.startsWith("data: ")).map(_.stripPrefix("data: "))
    .filterNot(_ == "[DONE]").map(line => ujson.read(line)("choices")(0)).toVector

  test("a watched word arrives on the text that completes it, including an unmatched stop prefix") {
    LensWatchSuite.withWordModel { (file, _, _) =>
      Using.resource(Engine.load(file.toString, options)) { engine =>
        for stop <- Seq(" betax", "ta", " beta", " beta beta!") do
          val body = watched(3)
          body("stop") = stop
          val (exchange, out) = HttpIngressSuite.post(engine, path, body)
          val raw = out.toString(UTF_8)
          assertEquals(exchange.status, 200, raw)
          val parts = choices(raw)
          val finish = parts.last("lens")
          val live = parts.init.flatMap(_.obj.get("lens"))
          if stop == "ta" || stop == " beta" then assertEquals(live, Vector.empty)
          else
            assert(live.nonEmpty)
            assertEquals(live.flatMap(_("content").arr), finish("content").arr.toVector)
            val hits = live.flatMap(_("watch")("words")(0)("hits").arr)
            assert(hits.nonEmpty)
            assertEquals(hits, finish("watch")("words")(0)("hits").arr.toVector)
            for part <- parts.init if part("text").str.nonEmpty do
              val read = part("lens")
              assertEquals(read("content").arr.map(_("token").str).mkString, part("text").str)
              assert(!read("watch").obj.contains("sampled"))
              assert(!read("watch").obj.contains("reply"))
      }
    }
  }

  test("disconnect on the first live reading cancels the request before it finishes") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, constantOutput = true, eos = 16) { file =>
      val gone = CountDownLatch(1)
      val cpu = new CpuBackend:
        private var passes = 0
        override def passed(sequences: Int, rows: Int, nanos: Long): Unit =
          passes += 1
          if passes == 2 then gone.await(3, TimeUnit.SECONDS): Unit
      Using.resource(new Engine("test", GgufFile.open(file.path), _ => None, None, options, makeBackend = Some(() => cpu))) { engine =>
        val out = new ByteArrayOutputStream:
          override def flush(): Unit =
            if toString(UTF_8).contains("\"lens\"") then
              gone.countDown()
              throw IOException("client gone")
        val request = HttpIngressSuite.Exchange(path, ByteArrayInputStream(watched(50).render().getBytes(UTF_8)), out)
        try HttpIngressSuite.routes(engine).route(request)
        finally gone.countDown()
        assert(out.toString(UTF_8).contains("\"lens\""))
        assert(engine.metrics.completionTokens.sum() < 50)
        assertEquals(engine.complete(CompletionRequest(Prompt.Raw("b"), SamplingParams.Greedy, maxTokens = 1))().toOption.get.text, "a")
      }
    }
  }

  test("a long stream keeps sending hits after the finish grid is full") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 384, constantOutput = true, eos = 16) { file =>
      Using.resource(Engine.load(file.path.toString, options.copy(contextSize = 384, parallel = 1))) { engine =>
        val body = watched(270)
        body("lens") = ujson.Obj("positions" -> "generated", "layers" -> (engine.config.layers - 1), "top" -> 1, "watch" -> ujson.Arr("a"))
        val (_, out) = HttpIngressSuite.post(engine, path, body)
        val parts = choices(out.toString(UTF_8))
        val finish = parts.last("lens")
        assertEquals(finish("content").arr.length, 256)
        assertEquals(parts.init.flatMap(_.obj.get("lens")).flatMap(_("content").arr).size, 270)
        assert(finish("truncated").bool)
        assertEquals(finish("watch")("words")(0)("hits").arr.length, 270)
      }
    }
  }

  test("a split stream reads layers on both sides of the cut") {
    SlidingWindowFixture.modelFile(7, trained = 128, everywhere = true, assistant = true, constantOutput = true, eos = 16) { file =>
      def open() = new CpuBackend():
        override private[scallama] def splitting = true
        override private[scallama] def densePlacement(f: GgufFile) = Some(scallama.model.DensePlacement(2, CpuBackend(), None, "split", hostRoom = _ => true))
      Using.resource(new Engine("test", GgufFile.open(file.path), _ => None, None, options.copy(parallel = 1), makeBackend = Some(() => open()))) { engine =>
        assert(engine.denseSaid.isDefined)
        val (_, out) = HttpIngressSuite.post(engine, path, watched(3))
        val parts = choices(out.toString(UTF_8))
        val cells = parts.init.flatMap(_.obj.get("lens")).flatMap(_("content").arr)
        assertEquals(cells.size, 3)
        assertEquals(cells, parts.last("lens")("content").arr.toVector)
        assertEquals(cells.head("layers").arr.map(_("layer").num.toInt).toList, (0 until engine.config.layers).toList)
      }
    }
  }

  test("noncausal models still refuse a generated stream before opening it") {
    SlidingWindowFixture.modelFile(7, trained = 128, everywhere = true, assistant = true, noncausal = true) { file =>
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        val (exchange, out) = HttpIngressSuite.post(engine, path, watched(3))
        assertEquals(exchange.status, 400, out.toString(UTF_8))
        assert(ujson.read(out.toString(UTF_8))("error")("message").str.contains("does not generate"))
      }
    }
  }

  /** Prescribe the next token on each vocabulary read. Only the last layer is requested. */
  private def scripted(file: GgufFile, ids: Seq[Int], chat: Boolean): Vector[ujson.Value] =
    val cpu = new CpuBackend:
      private val next = ids.iterator
      override def read(src: Buf, offset: Int, dst: Array[Float]): Unit =
        super.read(src, offset, dst)
        if dst.length == SlidingWindowFixture.vocab && next.hasNext then dst(next.next()) = 10f
    Using.resource(new Engine("test", GgufFile.open(file.path), _ => None, None, options.copy(parallel = 1), makeBackend = Some(() => cpu))) { engine =>
      val body = ujson.Obj("temperature" -> 0, "max_tokens" -> ids.size, "stream" -> true,
        "lens" -> ujson.Obj("positions" -> "generated", "layers" -> (engine.config.layers - 1), "top" -> 1))
      if chat then body("messages") = ujson.Arr(ujson.Obj("role" -> "user", "content" -> "hi"))
      else body("prompt") = "hi"
      val (_, out) = HttpIngressSuite.post(engine, if chat then "/v1/chat/completions" else path, body)
      choices(out.toString(UTF_8))
    }

  test("the letter h inside a channel marker is not the h that the next two steps write") {
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, constantOutput = true,
        eos = 16, firstToken = "<|channel>thoughtĊ") { file =>
      val parts = scripted(file, Seq(0, 7, 7), chat = true)
      val thoughts = parts.init.filter(_("delta").obj.contains("reasoning_content"))
      assertEquals(thoughts.map(_("delta")("reasoning_content").str).mkString, "hh")
      assertEquals(thoughts.flatMap(_.obj.get("lens")).flatMap(_("content").arr), parts.last("lens")("content").arr.tail.toVector)
    }
  }

  test("two halves of a UTF-8 character travel with it, an unfinished character stays back") {
    import scallama.{ExpertFixture, MadeUpGguf}
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, constantOutput = true, eos = 16) { base =>
      val key = "tokenizer.ggml.tokens"
      val words = Seq("Ã", "©") ++ ('c' to 'q').map(_.toString)
      val meta = base.metadata.toSeq.map((k, v) => k -> (if k == key then MadeUpGguf.Meta.Strings(words) else MadeUpGguf.meta(v)))
      MadeUpGguf.withFile(meta, base.tensors.values.toSeq.flatMap(ExpertFixture.stored)) { file =>
        val parts = scripted(file, Seq(0, 1, 0), chat = false)
        assertEquals(parts.init.map(_("text").str).mkString, "é")
        val rows = parts.init.find(_("text").str == "é").get("lens")("content").arr
        assertEquals(rows.map(_("bytes")(0).num.toInt).toList, List(195, 169))
        assertEquals(rows.toVector, parts.last("lens")("content").arr.take(2).toVector)
      }
    }
  }

  test("a forced name and brace have no sampled position, a retry has only its own") {
    import scallama.model.{LensCell, LensReading}
    import scallama.tokenizer.ResponseEvent
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, eos = 16) { file =>
      Using.resource(Engine.load(file.path.toString, options)) { engine =>
        def row(i: Int) = LensReading(Nil, Seq(LensCell(1, i - 1, Nil)), Nil, Some(Seq(0)))
        def positions(live: LensDeltas, piece: ResponseEvent): Seq[Int] =
          val seen = Vector.newBuilder[Int]
          live.write(piece)(_.foreach(json => seen ++= json("content").arr.map(_("position").num.toInt)))
          seen.result()
        val forced = LensDeltas(engine.tokenizer, None, forced = true)
        forced.add(Seq(row(9)), "{a", original = true)
        assertEquals(positions(forced, ResponseEvent.CallStart("a")), Nil)
        assertEquals(positions(forced, ResponseEvent.Arguments("{a")), Seq(9))
        val live = LensDeltas(engine.tokenizer, None, forced = false)
        live.add(Seq(row(10)), "a", original = true)
        live.add(Seq(row(20)), "a", original = false)
        live.useRetry()
        assertEquals(positions(live, ResponseEvent.Content("a")), Seq(20))
      }
    }
  }

  test("a JSON tool named name gets the position of its value, never the key") {
    import scallama.{ExpertFixture, MadeUpGguf}
    import scallama.model.{LensCell, LensReading}
    import scallama.tokenizer.ResponseEvent
    SlidingWindowFixture.modelFile(42, everywhere = true, assistant = true, trained = 128, eos = 16) { base =>
      val words = Seq("{\"", "name", "\":\"", "\",\"arguments\":", "{") ++ ('f' to 'q').map(_.toString)
      val meta = base.metadata.toSeq.map((k, v) => k -> (if k == "tokenizer.ggml.tokens" then MadeUpGguf.Meta.Strings(words) else MadeUpGguf.meta(v)))
      MadeUpGguf.withFile(meta, base.tensors.values.toSeq.flatMap(ExpertFixture.stored)) { file =>
        Using.resource(Engine.load(file.path.toString, options)) { engine =>
          val live = LensDeltas(engine.tokenizer, None, forced = false)
          val ids = Seq(0, 1, 2, 1, 3, 4)
          val rows = ids.zipWithIndex.map((id, i) => LensReading(Nil, Seq(LensCell(1, i, Nil)), Nil, Some(Seq(id))))
          live.add(rows, ids.map(words).mkString, original = true)
          live.write(ResponseEvent.CallStart("name"))(lens => assertEquals(lens.get("content")(0)("position").num.toInt, 4))
          live.write(ResponseEvent.Arguments("{"))(lens => assertEquals(lens.get("content")(0)("position").num.toInt, 6))
        }
      }
    }
  }
