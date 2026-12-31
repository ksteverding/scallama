package scallama.cpu

import java.lang.foreign.Arena
import scallama.ExpertFixture
import scallama.gguf.{Dequant, GgmlType}

class CodebookExpertSuite extends munit.FunSuite:
  for tpe <- Seq(GgmlType.IQ1_M, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.IQ3_XXS, GgmlType.IQ3_S, GgmlType.Q2_K, GgmlType.Q3_K) do
    test(s"a row of $tpe decoded in vectors is the row the reference decodes, bit for bit") {
      val vectors = ExpertRows(768, vectorized = true)
      val arena = Arena.ofConfined()
      try
        val t = ExpertFixture.quantized("weights", IArray(3, 5, 768), tpe, 417 + tpe.id, arena)
        for r <- Seq(0, 4, 5, 14) do
          val expected = new Array[Float](768)
          Dequant.range(t, r.toLong * 768, 768, expected, 0)
          vectors.read(t, r, 768)
          for c <- 0 until 768 do
            val unit = new Array[Float](768)
            unit(c) = 1f
            assertEquals(vectors.dot(unit, 0, 768), expected(c) + 0f, clues(r, c))
      finally arena.close()
    }
