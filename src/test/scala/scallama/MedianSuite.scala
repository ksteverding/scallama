package scallama

class MedianSuite extends munit.FunSuite:
  test("the median is the middle value, whatever the order"):
    assertEquals(Seq(9L, 1L, 5L).median, 5L)
    assertEquals(Seq(3.0).median, 3.0)

  test("the median of an even number of values is the upper one in the middle"):
    assertEquals(Seq(4, 1, 3, 2).median, 3)

  test("the median takes an ordering of its own"):
    assertEquals(Seq("ccc", "a", "bb").median(using Ordering.by(_.length)), "bb")
