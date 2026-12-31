package scallama.model

import scallama.{ListCommand, ModelKind}

class LargeModelListSuite extends munit.FunSuite:
  private def check(id: String, expected: ModelKind, state: String): Unit =
    BigHeaders.fixture(id) { paths =>
      val bytes = BigHeaders.models.find(_.id == id).get.parts.map(_.size).sum
      val listed = ListCommand.described(StoredModel(id, bytes, paths.head, None))
      assertEquals(listed.kind, expected, id)
      assertEquals(listed.state, state, id)
    }

  for id <- Seq("flash", "flash2", "flash434", "flashiq", "flashq4") do
    test(s"list recognizes $id as an untested text model of NemoChonk") {
      check(id, ModelKind.Text, "supported, not tested")
    }

  for id <- Seq("super3", "super35", "ultra3") do
    test(s"list recognizes $id as an untested text model of Nemotron-H MoE") {
      check(id, ModelKind.Text, "supported, not tested")
    }
