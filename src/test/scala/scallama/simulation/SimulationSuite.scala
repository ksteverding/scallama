package scallama.simulation

import scallama.{CardSuite, Device, Fixtures}
import scallama.gguf.{GgufFile, MetaValue}
import scallama.model.Architecture
import scala.concurrent.duration.Duration
import scala.util.{Try, Using}

/** Whole engines on small models with random clients and random settings (`Simulation`). A case is found
  * again by its number: `SCALLAMA_SIMULATE=FROM-TO` runs others than those of every build.
  */
class SimulationSuite extends CardSuite:
  override val cardLimit = Duration(10, "min")

  test("every option of the engine is drawn, or named with a reason why not") {
    val drawn = (1 to 200).map(n => Scenario.of(n, Device.Cuda, Family.All.head).options)
    val changed = drawn.head.productElementNames.zipWithIndex.collect { case (name, i) if drawn.map(_.productElement(i)).distinct.size > 1 => name }.toSet
    assertEquals(changed & Scenario.Fixed.keySet, Set.empty[String], "drawn, and named as fixed")
    assertEquals(drawn.head.productElementNames.toSet -- changed, Scenario.Fixed.keySet)
  }

  test("every architecture has a small model here, or is named with what looks after it instead") {
    val here = Family.All.flatMap { family =>
      var found = Option.empty[Architecture]
      family.open(path => found = Using.resource(GgufFile.open(path))(file => file.metadata.get("general.architecture").collect { case MetaValue.Str(id) => id }.flatMap(id => Architecture.values.find(_.id == id))))
      found
    }.toSet
    assertEquals(here & Family.Without.keySet, Set.empty[Architecture], "simulated, and named as left out")
    assertEquals(Architecture.values.toSet -- here, Family.Without.keySet)
  }

  for family <- Family.ofThisPart; device <- Seq(Device.Cpu, Device.Cuda) if device == Device.Cuda || !family.cardOnly do
    test(s"every answer is the model's own: ${family.name} on $device") {
      assume(device == Device.Cpu || Fixtures.hasCuda, "no CUDA device")
      def drafted(run: Option[String] => Unit): Unit = family.draft.fold(run(None))(_(small => run(Some(small.toString))))
      family.open { path => drafted { small =>
        Using.resource(Simulation.Reference(path, family.context)) { reference =>
          for number <- Scenario.chosen.getOrElse(1 to family.cases) do
            val drawn = Scenario.of(number, device, family)
            val scenario = if family.draftsOn(device) then Scenario.drafting(drawn, number, family, small) else drawn
            val found = Try(Simulation.run(path, scenario, reference)).fold(e => Some(s"raised $e\n${e.getStackTrace.take(14).mkString("\n")}"), identity)
            found.foreach(why => fail(s"case $number of ${family.name} on $device: $why\n${scenario.shown}"))
          assert(reference.drafts > 0 || !family.draftsOn(device) || Scenario.chosen.exists(_.size == 1), "the drafter of the family has drafted nothing, so nothing was shown of it")
        }
      } }
    }
