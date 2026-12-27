package scallama.model

import scallama.{Device, Engine, EngineOptions}

class LightningAdmissionSuite extends munit.FunSuite:
  test("the first seven Lightning blocks need three recurrent states and one cache") {
    LightningFiles.tiny { file =>
      val config = ModelConfig.fromGguf(file)
      assertEquals(config.recurrent.toList, List(true, false, true, false, true, false, false))
      assertEquals(config.kvWidths.toList, List(0, 0, 0, 0, 0, 16, 0))
      assertEquals(config.statePlanes(64).sum, 3 * 4L * (32 * 8 + 3 * 96))
      assert(!config.cutsRows && !config.allowsSharedKv)
    }
  }

  test("the public engine refuses a second file before building a backend") {
    for device <- Seq(Device.Cuda, Device.Auto, Device.Cpu) do
      LightningFiles.tiny { file =>
        LightningFiles.tiny { other =>
          val error = intercept[IllegalArgumentException] {
            Engine("Lightning", file, _ => None, Some(other), EngineOptions(device = device), Some(() => fail("opened backend")))
          }
          assert(error.getMessage.contains("without a projector"), error.getMessage)
        }
      }
  }
