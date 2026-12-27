package scallama.model

import scallama.MadeUpGguf
import scallama.MadeUpGguf.{Meta, Tensor}

/** Gemma 3's sliding-window pattern as llama.cpp reads it: a scalar is the period between
  * global layers, an array is one flag per layer, and a file that omits both keeps five
  * local layers then a global one.
  */
class Gemma3WindowSuite extends munit.FunSuite:
  private val layers = 13
  private val window = 4

  private def config(pattern: Option[Meta]): ModelConfig =
    val metadata = Seq(
      "general.architecture" -> Meta.Str("gemma3"),
      "gemma3.block_count" -> Meta.Num(layers),
      "gemma3.embedding_length" -> Meta.Num(8),
      "gemma3.feed_forward_length" -> Meta.Num(8),
      "gemma3.attention.head_count" -> Meta.Num(2),
      "gemma3.attention.head_count_kv" -> Meta.Num(1),
      "gemma3.attention.sliding_window" -> Meta.Num(window),
      "gemma3.context_length" -> Meta.Num(64),
    ) ++ pattern.map(value => "gemma3.attention.sliding_window_pattern" -> value)
    val blocks = Seq.tabulate(layers)(layer => Tensor(s"blk.$layer.attn_norm.weight", Seq(8)))
    MadeUpGguf.withFile(metadata, Tensor("token_embd.weight", Seq(16, 8)) +: blocks)(ModelConfig.fromGguf)

  private def global(config: ModelConfig): List[Int] =
    config.attention.toSeq.zipWithIndex.collect { case (shape, layer) if shape.window == ModelConfig.Unlimited => layer }.toList

  test("a scalar Gemma 3 window pattern names every sixth layer global"):
    assertEquals(global(config(Some(Meta.Num(6)))), List(5, 11))

  for (period, full) <- Seq(3 -> Set(2, 5, 8, 11), 0 -> Set.empty[Int]) do
    test(s"a Gemma 3 period of $period sets the window width of every layer"):
      val expected = List.tabulate(layers)(l => if full(l) then ModelConfig.Unlimited else window)
      assertEquals(config(Some(Meta.Num(period))).attention.map(_.window).toList, expected)

  test("an array Gemma 3 window pattern keeps one flag per layer"):
    val flags = Seq.tabulate(layers)(layer => if layer % 3 == 2 then 0 else 1)
    assertEquals(global(config(Some(Meta.Ints(flags)))), List(2, 5, 8, 11))

  test("an absent Gemma 3 window pattern keeps five local layers then a global one"):
    assertEquals(global(config(None)), List(5, 11))
