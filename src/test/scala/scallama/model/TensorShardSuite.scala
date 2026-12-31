package scallama.model

import java.lang.foreign.{MemorySegment, ValueLayout}
import scallama.gguf.{GgmlType, TensorInfo}
import scallama.gguf.GgmlType.{F32, MXFP4, NVFP4, Q4_K}

class TensorShardSuite extends munit.FunSuite:
  private def tensor(tpe: GgmlType, dims: Int*): TensorInfo =
    val bytes = new Array[Byte](Math.toIntExact(tpe.byteSize(dims.product.toLong)))
    scala.util.Random(7).nextBytes(bytes)
    TensorInfo("weights", IArray.from(dims), tpe, MemorySegment.ofArray(bytes), None)

  private def reassemble(t: TensorInfo, axis: Int, size: Int): Unit =
    val shape = t.shape.toList.updated(axis, t.shape(axis) / size)
    val width = Math.toIntExact(t.tpe.byteSize(shape.drop(axis).product.toLong))
    val parts = Vector.tabulate(size) { rank =>
      val part = TensorShard.slice(t, axis, rank, size)
      assertEquals(part.shape.toList, shape)
      assertEquals(part.tpe, t.tpe)
      part.data.toArray(ValueLayout.JAVA_BYTE).toVector.grouped(width).toVector
    }
    assertEquals(parts.transpose.flatten.flatten, t.data.toArray(ValueLayout.JAVA_BYTE).toVector)

  test("joining the ranks along each axis restores every stored byte"):
    for
      t <- Seq(tensor(F32, 8, 12), tensor(Q4_K, 4, 1024), tensor(MXFP4, 4, 8, 128))
      size <- Seq(1, 2, 4)
      axis <- t.shape.indices
    do reassemble(t, axis, size)

  test("NVFP4 factors follow whole experts and stay replicated when each expert is split"):
    val t = tensor(NVFP4, 4, 8, 128).copy(factors = Some(IArray(1f, 2f, 3f, 4f)))
    def factors(axis: Int) = TensorShard.slice(t, axis, rank = 1, size = 2).factors.get.toList
    assertEquals(factors(0), List(3f, 4f))
    assertEquals(factors(1), List(1f, 2f, 3f, 4f))
    assertEquals(factors(2), List(1f, 2f, 3f, 4f))
    val shared = t.copy(factors = Some(IArray(5f)))
    assertEquals(TensorShard.slice(shared, axis = 0, rank = 1, size = 2).factor(0), 5f)

  test("Q4_K requires whole 256-value blocks in both source and shard rows"):
    val two = tensor(Q4_K, 4, 512)
    reassemble(two, axis = 1, size = 2)
    intercept[IllegalArgumentException](TensorShard.slice(two, axis = 1, rank = 0, size = 4))
    for size <- Seq(2, 4) do
      intercept[IllegalArgumentException](TensorShard.slice(tensor(Q4_K, 4, 768), axis = 1, rank = 0, size = size))
    intercept[IllegalArgumentException](TensorShard.slice(tensor(Q4_K, 4, 384), axis = 0, rank = 0, size = 2))

  test("a rank needs a valid axis and an equal share"):
    val t = tensor(F32, 6, 8)
    intercept[IllegalArgumentException](TensorShard.slice(t, axis = 0, rank = 0, size = 4))
    intercept[IllegalArgumentException](TensorShard.slice(t, axis = 2, rank = 0, size = 2))
    intercept[IllegalArgumentException](TensorShard.slice(t, axis = 1, rank = 2, size = 2))
    intercept[IllegalArgumentException](TensorShard.slice(t, axis = 1, rank = 0, size = 0))
