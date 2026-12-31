package scallama.server

import java.nio.charset.StandardCharsets.UTF_8

class SeedPrecisionSuite extends munit.FunSuite:
  private val parser = RequestParser("fixture", false, false, false)
  private val invalidSeed = HttpError(400, "invalid_request", "'seed' must be a whole number that a 64-bit integer holds")

  // Write the token directly so the test client cannot round it before the server reads it.
  private def seed(token: String, chat: Boolean): Either[HttpError, Option[Long]] =
    val input = if chat then """"messages":[{"role":"user","content":"hi"}]""" else """"prompt":"hi""""
    val body = s"""{$input,"seed":$token}"""
    parser.parse(body.getBytes(UTF_8), chat).map(_.request.sampling.seed)

  test("both completion routes keep adjacent seeds distinct beyond 2^53"):
    val boundary = 1L << 53
    for chat <- Seq(false, true); value <- Seq(boundary, boundary + 1, -boundary, -boundary - 1) do
      assertEquals(seed(value.toString, chat), Right(Some(value)), clues(value, chat))

  test("both ends of the signed 64-bit seed range are accepted exactly"):
    for chat <- Seq(false, true); value <- Seq(Long.MinValue, Long.MaxValue, Long.MinValue + 1, Long.MaxValue - 1) do
      assertEquals(seed(value.toString, chat), Right(Some(value)), clues(value, chat))

  test("a seed one step outside either end of the range gets a 400 naming the field"):
    for chat <- Seq(false, true); token <- Seq("-9223372036854775809", "9223372036854775808") do
      assertEquals(seed(token, chat), Left(invalidSeed), clues(token, chat))

  test("integral decimal and exponent spellings give the same seed beyond 2^53"):
    for chat <- Seq(false, true); token <- Seq("9007199254740993.0", "9.007199254740993e15") do
      assertEquals(seed(token, chat), Right(Some(9007199254740993L)), clues(token, chat))
    assertEquals(seed("9223372036854775807.0", true), Right(Some(Long.MaxValue)))
    assertEquals(seed("-9223372036854775808e0", true), Right(Some(Long.MinValue)))
    assertEquals(seed("-9223372036854775809.0", false), Left(invalidSeed))

  test("a fraction that rounds to a whole double is refused"):
    for token <- Seq("9007199254740992.5", "1.00000000000000001", "1e-400") do
      assertEquals(seed(token, false), Left(invalidSeed), clues(token))

  test("a number of very many digits is refused at once, as a seed and inside a tool's arguments"):
    val digits = "1" + "0" * 4_000_000
    for token <- Seq(digits, s"1.$digits") do
      assertEquals(seed(token, true).left.map(_.status), Left(400))
      assertEquals(parser.parse(s"{\"prompt\":\"hi\",\"extra\":{\"x\":[$token]}}".getBytes(UTF_8), false).left.map(_.status).map(_ => ()), Left(400))
    assertEquals(seed("1." + "0" * 900, true), Right(Some(1L)))

  test("an integral exponent is a seed, a string is the wrong type and null leaves it unset"):
    assertEquals(seed("7e1", false), Right(Some(70L)))
    assertEquals(seed(""""9007199254740993"""", false), Left(HttpError(400, "invalid_request", "'seed' has the wrong type")))
    assertEquals(seed("null", false), Right(None))
