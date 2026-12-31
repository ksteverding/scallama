package scallama.cuda

import java.nio.file.{Files, Path}
import scala.concurrent.duration.*
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scallama.{Qwen35MoeFixture, argMax}
import scallama.model.{DenseRequest, Input, ModelConfig, Transformer}

/** Driver call counts for mixtures of experts with part of their experts in host memory:
  * the upload pool (`SCALLAMA_EXPERTS=upload`) covering async router readbacks, pool admission,
  * LRU eviction, and staged async uploads across streams and events; and the automatic exact
  * partial pool (`ExactStream`) covering on-device routing with streamed per-expert admission.
  */
class CountDriverPartialMoeSuite extends munit.FunSuite:
  override val munitTimeout = 4.minutes

  private val SlotBytes = 127488L
  private val RingBytes = ExpertUploads.Slots * ExpertUploads.PieceBytes

  private def attention(rows: Int, rotaryUpload: Boolean): List[String] =
    val prep = Option.when(rotaryUpload)("upload 512").toList :+ s"launch prepare_qkv_f32 ${4 * rows}x1x1"
    List(
      s"launch rms_norm ${rows}x1x1", s"launch matmul_f32 32x${rows}x1",
      s"launch matmul_f32 16x${rows}x1", s"launch matmul_f32 16x${rows}x1",
    ) ++ prep ++ List(
      s"launch attention 2x${rows}x1", s"launch matmul_f32 32x${rows}x1", s"launch add ${rows}x1x1",
    )

  private def readBeside(bytes: Int, first: Boolean): List[String] =
    val setup = Option.when(first)(List(s"alloc-host $bytes", "stream create", "event create", "event create")).toList.flatten
    setup ++ List("event record", "stream wait", s"download-async $bytes", "event record stream", "wait event")

  private def stageUploads(experts: Int, first: Boolean): List[String] =
    val setup = Option.when(first)(s"alloc-host $RingBytes" :: "stream create" :: List.fill(ExpertUploads.Slots + 1)("event create")).toList.flatten
    val pieces = (0 until experts).toList.flatMap { i =>
      Option.when(i >= 4)("wait event").toList ++ List(s"upload-async $SlotBytes", "event record stream")
    }
    setup ++ pieces :+ "wait stream"

  private def uploadLayer(rows: Int, rotaryUpload: Boolean, firstRead: Boolean, firstAdmit: Boolean,
      admits: Int, staged: Int, firstStage: Boolean): List[String] =
    val slots = 2 * rows
    val admitCalls = Option.when(firstAdmit)(s"alloc-host $SlotBytes").toList ++ List.fill(admits)(s"upload $SlotBytes")
    val stageCalls = if staged > 0 then stageUploads(staged, firstStage) else Nil
    val tables = List(s"upload ${slots * 28}")
    val ffn = List(
      s"launch expert_gather 1x${slots}x1", s"launch expert_pairs 32x${slots}x1",
      s"launch expert_pairs 32x${slots}x1", s"launch gated ${slots}x1x1",
      s"launch expert_pairs 32x${slots}x1", s"launch expert_mix 1x${rows}x1", s"launch residual 1x${rows}x1",
    )
    attention(rows, rotaryUpload) ++ List(s"launch rms_norm ${rows}x1x1", s"launch matmul_f32 1x${rows}x1") ++
      readBeside(rows * 8 * 4, firstRead) ++ admitCalls ++ stageCalls ++ tables ++ ffn

  private def exactStreamLayer(rows: Int, rotaryUpload: Boolean, firstRead: Boolean, firstAdmit: Boolean,
      misses: Int): List[String] =
    val slots = 2 * rows
    val experts = (0 until slots).toList.flatMap { i =>
      val upload =
        if i < misses then Option.when(firstAdmit && i == 0)(s"alloc-host $SlotBytes").toList :+ s"upload $SlotBytes"
        else Nil
      val gather = Option.when(i == 0)(s"launch expert_gather 1x${slots}x1").toList
      upload ++ gather ++ List(
        "launch matmul_q4_k 32x1x1", "launch matmul_q4_k 32x1x1", "launch gated 1x1x1", "launch matmul_q6_k 32x1x1",
      )
    }
    attention(rows, rotaryUpload) ++ List(
      s"launch rms_norm ${rows}x1x1", s"launch matmul_f32 1x${rows}x1", s"launch expert_route_exact 1x${rows}x1",
    ) ++ readBeside(slots * 8, firstRead) ++
      List(s"upload ${slots * 12}") ++ experts ++
      List(s"launch expert_mix 1x${rows}x1", s"launch residual 1x${rows}x1")

  private val outputTail = List(
    "launch copy_floats 1x1x1", "launch rms_norm 1x1x1", "launch matmul_f32 4x1x1", "download 128",
  )

  test("count the driver's work for a partial upload expert pool") {
    CountDriver.withDriver("count-driver-partial-upload") { root =>
      val env = Map(
        "RECORDING_VOCAB" -> Qwen35MoeFixture.Vocabulary.toString,
        "RECORDING_ROUTER_EXPERTS" -> "8",
      )
      val steps = CountDriverPartialMoeProbe.steps("upload", extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", steps, Seq("upload", "plain"), extraEnv = env)
      Files.write(Path.of("target/count-driver-partial-upload.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      val prompt = ("upload 4096" ::
        uploadLayer(4, rotaryUpload = true, firstRead = true, firstAdmit = true, admits = 4, staged = 4, firstStage = true)) ++
        uploadLayer(4, rotaryUpload = false, firstRead = false, firstAdmit = false, admits = 0, staged = 8, firstStage = false) ++
        outputTail
      // Decode 1: layer 0 hits {0,1} in the 4-slot pool; layer 1 misses {0,1} and evicts layer 0's {2,3}.
      // Superseded exact-score scratch retires in the workspace with one context wait and no cuMemFree.
      val decode1 = ("upload 1024" ::
        uploadLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, admits = 0, staged = 0, firstStage = false)) ++
        uploadLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, admits = 2, staged = 0, firstStage = false) ++
        outputTail :+ "wait context"
      // Decode 2: both layers hit {0,1} in the pool (zero expert uploads).
      val decode2 = ("upload 1024" :: List.fill(2)(
        uploadLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, admits = 0, staged = 0, firstStage = false),
      ).flatten) ++ outputTail
      // Decode 3: both layers switch to {2,3}, evicting {0,1} and admitting four experts.
      val decode3 = ("upload 1024" :: List.fill(2)(
        uploadLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, admits = 2, staged = 0, firstStage = false),
      ).flatten) ++ outputTail

      assertEquals(CountDriver.calls(trace, "upload prompt"), prompt)
      assertEquals(CountDriver.calls(trace, "upload decode 1"), decode1)
      assertEquals(CountDriver.calls(trace, "upload decode 2"), decode2)
      assertEquals(CountDriver.calls(trace, "upload decode 3"), decode3)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", steps, Seq("upload", "plain"), extraEnv = env), trace)
      val controlSteps = CountDriverPartialMoeProbe.steps("upload", extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", controlSteps, Seq("upload", "extra"), extraEnv = env)
      for label <- controlSteps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "upload decode 2")
      CountDriver.report("upload decode 2 with extra calls", changed)
      assertEquals(changed, CountDriver.ControlCalls ++ decode2)
    }
  }

  test("count the driver's work for an automatic exact partial expert pool") {
    CountDriver.withDriver("count-driver-partial-exact") { root =>
      val env = Map(
        "RECORDING_VOCAB" -> Qwen35MoeFixture.Vocabulary.toString,
        "RECORDING_ROUTER_EXPERTS" -> "8",
        "RECORDING_ROUTER_IDS" -> "2",
      )
      val steps = CountDriverPartialMoeProbe.steps("exact", extra = false)
      val trace = CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", steps, Seq("exact", "plain"), extraEnv = env)
      Files.write(Path.of("target/count-driver-partial-exact.trace"), trace.asJava): Unit
      steps.foreach(label => CountDriver.report(label, CountDriver.calls(trace, label)))

      // ExpertRouter.select sizes expertTables to 64 bytes and GroupedExperts immediately grows
      // the same scratch to 384 bytes in layer 0; finishPass retires the 64-byte block with a wait.
      val prompt = ("upload 4096" ::
        exactStreamLayer(4, rotaryUpload = true, firstRead = true, firstAdmit = true, misses = 8)) ++
        exactStreamLayer(4, rotaryUpload = false, firstRead = false, firstAdmit = false, misses = 8) ++
        outputTail :+ "wait context"
      // After prompt, the 4-slot pool holds layer 1's {4,5,6,7}. Decode 1 misses {0,1} on both layers.
      val decode1 = ("upload 1024" :: List.fill(2)(
        exactStreamLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, misses = 2),
      ).flatten) ++ outputTail :+ "wait context"
      // Decode 2 hits {0,1} on both layers (zero expert uploads).
      val decode2 = ("upload 1024" :: List.fill(2)(
        exactStreamLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, misses = 0),
      ).flatten) ++ outputTail
      // Decode 3 switches to {2,3} and misses on both layers.
      val decode3 = ("upload 1024" :: List.fill(2)(
        exactStreamLayer(1, rotaryUpload = false, firstRead = false, firstAdmit = false, misses = 2),
      ).flatten) ++ outputTail

      assertEquals(CountDriver.calls(trace, "exact prompt"), prompt)
      assertEquals(CountDriver.calls(trace, "exact decode 1"), decode1)
      assertEquals(CountDriver.calls(trace, "exact decode 2"), decode2)
      assertEquals(CountDriver.calls(trace, "exact decode 3"), decode3)

      assertEquals(CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", steps, Seq("exact", "plain"), extraEnv = env), trace)
      val controlSteps = CountDriverPartialMoeProbe.steps("exact", extra = true)
      val control = CountDriver.walk(root, "scallama.cuda.CountDriverPartialMoeProbe", controlSteps, Seq("exact", "extra"), extraEnv = env)
      for label <- controlSteps.init do
        assertEquals(CountDriver.calls(control, label), CountDriver.calls(trace, label), label)
      val changed = CountDriver.calls(control, "exact decode 2")
      CountDriver.report("exact decode 2 with extra calls", changed)
      assertEquals(changed, CountDriver.ControlCalls ++ decode2)
    }
  }

object CountDriverPartialMoeProbe:
  private val PoolCapBytes = 4L * 127488L

  def steps(prefix: String, extra: Boolean): List[String] =
    s"$prefix prompt" :: (1 to (if extra then 2 else 3)).map(i => s"$prefix decode $i").toList

  def main(args: Array[String]): Unit =
    CountDriver.verifyLoaded()
    val mode = args.head
    val extra = args.contains("extra")
    val expertsBy = Option.when(mode == "upload")("upload")
    CountDriverMoeProbe.pureAttentionMoe { file =>
      val request = DenseRequest(file, ModelConfig.fromGguf(file), batch = 8, positions = 64, slots = 1)
      Using.resource(CudaBackend(exact = true, expertCacheBytes = Some(PoolCapBytes), expertsBy = expertsBy, dense = Some(request))) { gpu =>
        val model = Transformer(gpu, file, maxBatch = 8)
        Using.resource(model.newSession(64)) { session =>
          gpu.prefetch(0L)
          model.calibrate(1, 64)
          gpu.servingReady()
          val scratch = Option.when(extra)(gpu.alloc(1))
          val prompt = Input.tokens(Array(1, 2, 4, 5))
          val labels = steps(mode, extra)
          labels.foldLeft(prompt) { (inputs, label) =>
            println(label)
            val logits = model.evalTogether(
              Seq(session -> inputs),
              meanwhile = () => if extra && label == s"$mode decode 2" then scratch.foreach(CountDriver.injectControl(gpu, _)),
            ).head
            val token = argMax(logits.length)(logits(_))
            require(token == 3)
            println("end")
            Array(Input.token(token))
          }: Unit
        }
      }
    }
    println("finished")
