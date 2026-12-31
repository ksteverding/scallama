package scallama

import java.nio.file.{Files, Path, StandardCopyOption}

class ModelStampSuite extends MadeUpStore:
  private def stamp(path: Path, parts: Int = 1): ModelStamp =
    ModelStamp.read(path, parts).getOrElse(fail(s"no identity for $path"))

  store.test("a file, a hard link and a symbolic link have one identity") { root =>
    val file = Files.writeString(root.resolve("weights"), "abc")
    val hard = Files.createLink(root.resolve("other"), file)
    val link = Files.createSymbolicLink(root.resolve("alias"), file.getFileName)
    val original = stamp(file)
    assertEquals(original.parts, 1)
    assertEquals(stamp(hard), original)
    assertEquals(stamp(link), original)
    Files.delete(file)
    assertEquals(ModelStamp.read(link), None)
    assertEquals(ModelStamp.read(root), None)
  }

  store.test("a replacement of the same size and modification time changes the key") { root =>
    val file = Files.writeString(root.resolve("weights"), "abc")
    val replacement = Files.writeString(root.resolve("new"), "def")
    Files.setLastModifiedTime(replacement, Files.getLastModifiedTime(file))
    val before = stamp(file)
    Files.move(replacement, file, StandardCopyOption.REPLACE_EXISTING)
    assertNotEquals(stamp(file).key, before.key)
  }

  store.test("a later part that changes or disappears invalidates the whole model") { root =>
    val first = Files.writeString(root.resolve("small-00001-of-00002.gguf"), "first")
    val last = Files.writeString(root.resolve("small-00002-of-00002.gguf"), "last")
    val entry = stamp(first)
    val both = stamp(first, 2)
    assertEquals(both.parts, 2)
    assertNotEquals(both.key, entry.key)
    Files.writeString(last, "changed")
    assertEquals(stamp(first), entry)
    assertNotEquals(stamp(first, both.parts).key, both.key)
    Files.delete(last)
    assertEquals(ModelStamp.read(first, both.parts), None)
  }

  store.test("a split model needs the first path and a matching five-digit count") { root =>
    val first = Files.writeString(root.resolve("small-00001-of-00002.gguf"), "first")
    val last = Files.writeString(root.resolve("small-00002-of-00002.gguf"), "last")
    for count <- Seq(-1, 0, 3, 100000, Int.MaxValue) do
      assertEquals(ModelStamp.read(first, count), None)
    assertEquals(ModelStamp.read(last, 2), None)
  }
