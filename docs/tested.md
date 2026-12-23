# Cards and models tested

Which cards ran which release candidate, what passed, and how fast three reference models
were. **Verified** means `tools/measure/verify.sh` passed on that card: fast kernels against
exact mode, known answers, JSON by schema, a tool call, four requests at once, and a
repeatable greedy answer unless a model's experts are split between card and processor
([test requirements](testing.md#hardware-and-model-files)). For which models run and what was
checked of each, see [models.md](models.md#which-models-work).

Every figure is one host on one day. Another host of the same card can differ by 10% or more
(power limit, cooling, firmware). Speeds are warm: the card had worked for a minute or more.

## Release candidate 10: targeted reruns (18 December 2026)

RC10 (`ffa351e9`) carries the fixes for the faults of the RC9 round below. Each fault was run again on a
rented card of the kind that showed it, with the suites that failed:

| Card | CC | Driver | Suites | Result |
|---|---|---|---|---|
| RTX 5060 | 12.0 | 610.57.04 | `ChosenExtremeSuite`, `ChosenHeadsSuite`, `ChosenBlocksSuite` | 34 passed, 2 skipped (no recorded bits for 12.0) |
| Quadro RTX 6000 | 7.5 | 615.71.09 | `Qwen4LogitsSuite`, `ShortInputSuite` | passed; Qwen4 worst KL 0.015, same winner on 6 of 6 prompts |
| GTX 1660 Super | 7.5 | 620.73.04 | `SlotPressureSuite`, `FlintCudaSuite`, `ShortInputSuite` | passed; `SlotPressureSuite` fails on the same host with the commit before the fix |

On the RTX A4000, `tools/measure/verify.sh` verified all seven models given: qwen3:0.6b, 1.7b and 14b,
llama3.2:1b, gemma3:1b, gpt-oss:20b and qwen4:35b-a3b. Qwen4's experts were split between card and processor,
so its greedy repeat counts as skipped ([limitations](limitations.md#a-mixture-of-experts-split-between-card-and-processor)).

## Release candidate 9 on rented cards (17 December 2026)

Seventeen cards from Pascal to Blackwell ran RC9 (`f0d23c98`, the tree of `ffb2dbf3` with the A4000
record): build, a cold and a warm start, the full suite, `verify.sh` on every model given, and
`scallama bench` of the first model. The consumer cards follow the
[Steam hardware survey](https://store.steampowered.com/hwsurvey/videocard/) of November 2026. Two hosts
had a consumer card beside 126 and 188 GB of memory, to run gpt-oss:120b, llama3.3:70b, Qwen4,
Mixtral and qwen3:30b mostly from host memory. The P100 host ran driver 550 with the CUDA 12.4 toolkit.

Suite: passed / skipped / failed. Bench: tokens/s, one request / four requests.

**The one-request figure can be too high.** `bench` then let the engine draft from a request's own
text, and bench text repeats itself. The figure can therefore include drafted tokens and be above
what a chat gets; the four-request figure had no such drafts. `bench` has timed plain decoding since
21 December. The figures below were not taken again: for the speed of a card, read
[the card table](#the-cards). Against that table the RTX 4060 row is implausible: 319 tokens/s for one
request, 170 there. The RTX 3090 row (173 / 387) is far below it (449 / 1,366) with one and with four
requests, which drafts do not explain. The two qwen3:30b rows had no drafts: the engine makes none
from the text for a mixture of experts.

| Card | CC | Driver | Suite | Models verified | Cold start | Bench 1 / 4 |
|---|---|---|---|---|---|---|
| GTX 1650 | 7.5 | 595.91.07 | 3,124 / 272 / 4 | 4 of 4 | 53 s | qwen3:0.6b: 249 / 405 |
| Tesla P100 | 6.0 | 550.54.14 | 3,024 / 373 / 3 | 5 of 5 | 56 s | llama3.2:1b: 166 / 488 |
| Tesla V100 (32 GB) | 7.0 | 580.178.04 | 3,029 / 368 / 3 | 4 of 4 | 36 s | llama3.2:1b: 331 / 1218 |
| RTX 2060 | 7.5 | 620.85.02 | 3,027 / 373 / 0 | 5 of 5 | 43 s | llama3.2:1b: 182 / 683 |
| Quadro RTX 6000 | 7.5 | 595.99.02 | 3,007 / 392 / 1 | 4 of 4 | 60 s | llama3.2:1b: 236 / 1060 |
| RTX 3060 | 8.6 | 615.71.09 | 3,070 / 330 / 0 | 5 of 5 | 52 s | llama3.2:1b: 200 / 732 |
| RTX 3090 | 8.6 | 595.91.07 | 3,083 / 317 / 0 | 6 of 6 | 67 s | llama3.2:1b: 173 / 387 |
| RTX 3090, 126 GB host memory | 8.6 | 595.99.02 | 3,040 / 360 / 0 | 3 of 5 | 42 s | qwen3:30b: 210 / 468 |
| RTX 3070 | 8.6 | 615.71.09 | 3,046 / 354 / 0 | 4 of 4 | 31 s | llama3.2:1b: 255 / 941 |
| RTX 4060 Ti | 8.9 | 620.85.02 | 3,066 / 334 / 0 | 4 of 4 | 31 s | llama3.2:1b: 184 / 701 |
| RTX 4060 | 8.9 | 610.57.04 | 3,045 / 355 / 0 | 4 of 4 | 42 s | llama3.2:1b: 319 / 664 |
| RTX 5070 | 12.0 | 595.99.02 | 3,061 / 332 / 7 | 5 of 5 | 32 s | llama3.2:1b: 376 / 1445 |
| RTX 5060 | 12.0 | 595.71.05 | 3,037 / 356 / 7 | 4 of 4 | 78 s | llama3.2:1b: 239 / 902 |
| RTX 5060 Ti | 12.0 | 610.57.04 | 3,058 / 335 / 7 | 4 of 4 | 46 s | llama3.2:1b: 248 / 997 |
| RTX 5070 Ti, 188 GB host memory | 12.0 | 620.85.02 | 3,029 / 364 / 7 | 4 of 5 | 80 s | qwen3:30b: 174 / 340 |
| RTX 5090 | 12.0 | 595.91.07 | 3,074 / 319 / 7 | 6 of 6 | 27 s | llama3.2:1b: 693 / 2858 |
| GB10 | 12.1 | 580.178.04 | 3,059 / 334 / 7 | 6 of 6 | 28 s | llama3.2:1b: 255 / 600 |

What failed, by cause:
- **Every Blackwell card (compute capability 12.x):** seven `ChosenExtremeSuite` tests. Qwen4's chosen-block
  attention returns NaN for scores beyond the float range with the 8-bit cache. Qwen4 itself verified on the
  RTX 5090 and GB10. Fixed after the round: the suites pass on an RTX 5060
  ([RC10 reruns](#release-candidate-10-targeted-reruns-18-december-2026)).
- **Quadro RTX 6000:** Qwen4 with every expert on the card differs from exact mode by up to KL 0.44
  (`Qwen4LogitsSuite`), the same winner on all six prompts. Fixed after the round: short prompts on a card
  before 8.0 took float16 products; they stay on 16-bit integer rows now, and the same host gives KL 0.015
  (float16 forced: 0.54).
- **GTX 1650, P100, V100:** a made-up Flint model's fast path differs by 7.1e-4 relative, against a
  bound of 6e-4 (`FlintCudaSuite`). These cards choose float16 products there (7.1e-4 to 7.9e-4); the
  bound is 1e-3 since.
- **GTX 1650:** `SlotPressureSuite` runs out of the 4 GB card's memory.
- **The two hosts with large memory:** gpt-oss:120b and Mixtral do not repeat a greedy answer exactly while
  their experts are split between card and processor. That is a known limit
  ([limitations](limitations.md#a-mixture-of-experts-split-between-card-and-processor)); `verify.sh` counts it.

The RTX 3090 and RTX 5070 Ti benches with qwen3:30b ran with experts partly in host memory.

## Release candidates on rented cards (10–12 December 2026)

Each card ran a release candidate: build, a cold start (compiles the kernels for the card), a
warm start, the full test suite on the card, `verify.sh` on every model that fits, and
`scallama bench --model qwen3:0.6b`. Builds: RC2 `bb1bddc`, RC3 `6f01e3c`, RC4 `ad3cd73`,
RC5 `b797ab4`, RC6 `348ff71`; `0eb48a8` is the shared-memory change that RC6 took in.

Suite: tests passed / skipped / failed (a test skips when the card or model cannot run it).
Bench: qwen3:0.6b, tokens/s, one request / four requests.

**The one-request figure can be too high** here too, for the reason given above
[the RC9 table](#release-candidate-9-on-rented-cards-17-december-2026); these figures were not taken
again either. The card table below has no qwen3:0.6b. Against its llama3.2:1b with one request, most
cards here read 0.9 to 2.0 times as much. The RTX 4060 Ti (495) and RTX 4070 (774) read 2.6 times and
the RTX 5070 (921) 2.3 times as much: these three are implausible. So is the GTX 1650 (301 here, 249 in
the RC9 table), which is not in the card table: llama3.2:1b gives 113 on it.

| Card | CC | Build | Suite | Models verified | Bench 1 / 4 |
|---|---|---|---|---|---|
| GTX TITAN X | 5.2 | RC3 | not completed (16 GB host) | 15 of 15 | 158 / 240 |
| Tesla P100 (16 GB) | 6.0 | RC3 | 2,846 / 157 / 0 | 16 of 16 | 343 / 667 |
| GTX 1060 (3 GB) | 6.1 | RC5 | 2,777 / 231 / 0 | 5 of 5 | 195 / 321 |
| GTX 1070 | 6.1 | RC3 | not run | 13 of 13 | 256 / 454 |
| GTX 1080 Ti | 6.1 | RC3 | 2,821 / 182 / 0 | 15 of 15 | 346 / 536 |
| Quadro P4000 | 6.1 | RC6 | not run | 13 of 13 | 231 / 433 |
| GTX 1650 (4 GB) | 7.5 | RC3 | 2,794 / 209 / 0 | 10 of 10 | 301 / 418 |
| GTX 1660 Super | 7.5 | RC3 | 2,794 / 209 / 0 | 10 of 10 | 339 / 545 |
| RTX 2060 (12 GB) | 7.5 | RC5 | 2,826 / 182 / 0 | 15 of 15 | 325 / 780 |
| RTX 2070 | 7.5 | RC5 | 2,818 / 190 / 0 | 13 of 13 | 347 / 989 |
| RTX 3060 | 8.6 | RC6 | 2,851 / 160 / 0 | 15 of 15 | 365 / 1,039 |
| RTX 3070 Ti | 8.6 | RC5 | 2,838 / 168 / 2 (test faults, fixed) | 13 of 13 | 254 / 1,198 |
| RTX 3090 | 8.6 | RC6 | 2,881 / 130 / 0 | 17 of 17 | 559 / 1,460 |
| RTX 4060 Ti | 8.9 | RC3 | 2,835 / 168 / 0 | 12 of 13 | 495 / 1,307 |
| RTX 4070 | 8.9 | RC3 | 2,843 / 160 / 0 | 15 of 15 | 774 / 1,832 |
| RTX 5060 | 12.0 | RC4 | not completed (time limit) | 13 of 13 | 228 / 979 |
| RTX 5070 | 12.0 | RC5 | 2,848 / 160 / 0 | 15 of 15 | 921 / 1,958 |
| A100 SXM4 (40 GB) | 8.0 | RC5 | 2,878 / 130 / 0 | 17 of 17 | 575 / 1,547 |
| A100 PCIE (40 GB) | 8.0 | `0eb48a8` | 2,881 / 130 / 0 | 19 of 19 | 506 / 1,501 |
| GB10 (DGX Spark, aarch64) | 12.1 | `0eb48a8` | 2,867 / 143 / 1 (test fixed) | 19 of 19 | 543 / 1,096 |

Drivers 535.230.02 to 615.71.09, toolkit 12.8 (12.2 on the P100). Cold starts (kernel compile)
took about 25 to 45 s, warm starts 2 to 3 s; the suite took 15 to 54 minutes.

What the failures were:

- **RTX 3070 Ti**: its Xeon has no FMA; one test computed its reference with `Math.fma` and
  one hit a time limit. Both were faults in the tests and are fixed.
- **GB10**: one memory test compared device memory before and after, which cannot hold where
  device memory is host memory. It now skips on such devices.
- **RTX 3090** (RC4, another host): its overlay file system gave a mapped file two device
  numbers. Fixed in RC5; RC6 passed on another host.
- **RTX 4060 Ti**: one known-answer check on qwen3:0.6b.
- Earlier candidates that failed and passed on the next: P100 and GTX 1650 on RC2.
- **GTX 1060 (3 GB)**, below the 4 GB floor, ran the small models only; all passed.
- **GTX TITAN X** host (16 GB RAM): the test process was killed; verify and bench passed.
- Not tested: RTX 4060 (no host offered) and RTX 5090 (hosts failed before the run; it ran
  the suite on 7 December, below).

### The whole suite on three cards (7 December 2026)

| Card | CC | Passed | Failed | Skipped |
|---|---|---:|---:|---:|
| RTX 4090 (24 GB) | 8.9 | 2,741 | 0 | 65 |
| RTX 5090 (32 GB) | 12.0 | 2,692 | 2 | 112 |
| RTX 2080 Ti (11 GB) | 7.5 | 2,679 | 4 | 123 |

The failures were faults in the tests: an absent model failed instead of skipping (both
cards), a check of the whole-run script (RTX 5090), and on the RTX 2080 Ti an expected batch
kernel that a pre-8.0 card does not have, an assumed driver reserve and a strict audio check.
The engine's answers were right. The tests were fixed afterwards; the fix is not yet rerun on
a Turing card.

## The cards

Generation for the three reference models, total tokens/s for one and four requests, warm,
context 1,024, one slot per request: rented cards, 21 December 2026, release candidate 16
(the code of 0.1.0), one host for each card. A dash: not run, or does not fit (gemma3:4b needs
more than 4 GB, qwen3:14b more than 8 GB). **Power limit** is what the host had set for the
card. "130 W of 150" means the host ran the card below its own limit of 150 W, and no host
at the full limit was on offer. The README's chart takes its llama3.2:1b values from
`tools/measure/charts.py`.

| Card | GB | CC | Power limit | Host processor | llama3.2:1b | gemma3:4b | qwen3:14b |
|---|---|---|---|---|---|---|---|
| Quadro P2000 | 5 | 6.1 | 75 W | Xeon Gold 5115 | 80 / 192 | – | – |
| Quadro P4000 | 8 | 6.1 | 105 W | Xeon E5-2682 v4 | 127 / 310 | 60 / 152 | – |
| GTX 1070 | 8 | 6.1 | 130 W of 150 | Xeon E5-2630 v4 | 130 / 340 | 63 / 161 | – |
| GTX 1080 Ti | 11 | 6.1 | 250 W | Core i5-8500 | 203 / 554 | 91 / 236 | 29 / 73 |
| Tesla P100 | 16 | 6.0 | 300 W | Xeon Gold 6134 | 223 / 576 | 80 / 198 | 33 / 74 |
| Tesla V100 | 16 | 7.0 | 300 W | Xeon E5-2686 v4 | 386 / 1,122 | 165 / 446 | 67 / 164 |
| GTX 1660 | 6 | 7.5 | 130 W | Core i3-6098P | 116 / 428 | 60 / 165 | – |
| GTX 1660 Super | 6 | 7.5 | 125 W | Xeon E5-2673 v4 | 184 / 488 | 82 / 196 | – |
| GTX 1660 Ti | 6 | 7.5 | 120 W | Xeon E5-2673 v4 | 169 / 511 | 79 / 186 | – |
| Tesla T4 | 16 | 7.5 | 70 W | Xeon Platinum 8173M | 155 / 413 | 67 / 175 | 21 / 58 |
| RTX 2060 | 6 | 7.5 | 130 W of 160 | Xeon E5-2673 v3 | 201 / 605 | 93 / 232 | – |
| RTX 2060 Super | 8 | 7.5 | 175 W | Xeon E5-2673 v4 | 245 / 641 | 103 / 248 | – |
| RTX 2070 | 8 | 7.5 | 175 W | Xeon E5-1680 v3 | 249 / 683 | 109 / 258 | – |
| RTX 2080 Ti | 11 | 7.5 | 260 W | Xeon E5-2690 v2 | 318 / 985 | 152 / 413 | 54 / 143 |
| TITAN RTX | 24 | 7.5 | 180 W of 280 | Xeon E5-2673 v3 | 319 / 928 | 142 / 355 | 53 / 128 |
| A100 | 40 | 8.0 | 250 W | EPYC 7513 | 539 / 1,328 | 224 / 584 | 96 / 292 |
| RTX A2000 | 12 | 8.6 | 70 W | Ryzen 5 5600X | 176 / 578 | 82 / 278 | 26 / 88 |
| RTX 3060 | 12 | 8.6 | 170 W | Core i7-4930K | 220 / 736 | 107 / 390 | 34 / 127 |
| RTX 3060 Ti | 8 | 8.6 | 220 W | Xeon E5-2697 v3 | 255 / 833 | 128 / 445 | – |
| RTX 3070 | 8 | 8.6 | 240 W | Ryzen 5 5600X | 272 / 928 | 134 / 488 | – |
| RTX 3080 | 10 | 8.6 | 380 W | Xeon E5-2680 v4 | 395 / 1,161 | 188 / 642 | – |
| RTX 3080 Ti | 12 | 8.6 | 400 W | Core i5-10400F | 482 / 1,472 | 219 / 758 | 78 / 270 |
| RTX 3090 | 24 | 8.6 | 420 W | Xeon E5-2680 v4 | 449 / 1,366 | 214 / 720 | 78 / 268 |
| RTX A4000 | 16 | 8.6 | 140 W | Xeon Platinum 8180M | 252 / 759 | 120 / 420 | 40 / 143 |
| RTX A5000 | 24 | 8.6 | 230 W | Ryzen 9 7900X | 363 / 1,149 | 167 / 546 | 58 / 194 |
| A10 | 24 | 8.6 | 150 W | Xeon Gold 6342 | 292 / 881 | 136 / 429 | 48 / 156 |
| L4 | 24 | 8.9 | 72 W | EPYC 7702 | 168 / 581 | 83 / 279 | 26 / 88 |
| RTX 4060 | 8 | 8.9 | 115 W | EPYC 7502 | 170 / 599 | 86 / 325 | – |
| RTX 4060 Ti | 16 | 8.9 | 165 W | Ryzen Threadripper PRO 3945WX | 190 / 684 | 97 / 360 | 29 / 112 |
| RTX 4070 | 12 | 8.9 | 200 W | Xeon E5-2698 v3 | 297 / 970 | 148 / 493 | 48 / 170 |
| RTX 4080 | 16 | 8.9 | 340 W | Ryzen 9 5900X | 419 / 1,436 | 203 / 724 | 68 / 248 |
| RTX 4090 | 24 | 8.9 | 450 W | Ryzen Threadripper PRO 3975WX | 562 / 1,672 | 260 / 878 | 92 / 334 |
| RTX 4090 (our own machine) | 24 | 8.9 | 450 W | Core i9-13900KF | 562 / 2,044 | 265 / 980 | 92 / 345 |
| RTX 5060 | 8 | 12.0 | 145 W | Xeon E5-2683 v4 | 264 / 911 | 131 / 441 | – |
| RTX 5060 Ti | 16 | 12.0 | 180 W | EPYC 7502 | 278 / 892 | 137 / 468 | 44 / 154 |
| RTX 5070 | 12 | 12.0 | 250 W | Ryzen 7 9700X | 409 / 1,449 | 197 / 697 | 65 / 238 |
| RTX 5070 Ti | 16 | 12.0 | 300 W | Ryzen 5 7600X | 516 / 1,827 | 243 / 850 | 84 / 282 |
| RTX 5080 | 16 | 12.0 | 360 W | Core Ultra 9 285K | 534 / 1,802 | 255 / 895 | 89 / 320 |
| RTX 5090 | 32 | 12.0 | 600 W | Ryzen 7 9800X3D | 818 / 2,847 | 356 / 1,279 | 148 / 514 |

**The README's table of recent models** was measured on our own two machines on 22 December 2026,
with the code of 0.1.0: a warm server with four slots and a context of 4,096, chat requests for a
story of 400 tokens at temperature 0 without reasoning (GPT-OSS always reasons), three rounds with
one request and three with four at once. The middle round counts: the server's own rate for one
request, and for four all tokens over the whole time, prompt reading included. The RTX 4090 ran at
its full 450 W, the RTX A4000 at 125 W of 140. The rounds lie within 8% of each other, qwen4's with
four requests within 13%. All experts of qwen4:35b-a3b and qwen3-coder:30b were on the card.

**What the host adds.** The two RTX 4090 rows are the same card in two hosts. With one request
both gave 562 tokens/s for llama3.2:1b. With four requests the rented host gave 1,672 and our
own machine, with a faster processor, 2,044: several requests of a small model load the host's
processor as well as the card. The power limit counts more. An RTX 3090 that its host ran at
200 W of 350 gave 339 / 803 for llama3.2:1b, the one in the table at its full limit
449 / 1,366.

The GTX 1650 (4 GB) had no host on offer on 21 December. On 22 November, on build `0ab9cc1`,
it gave 113 / 278 for llama3.2:1b.

On an RTX 4090 (450 W, 27 November) qwen3:30b reached about 263 / 637 tokens/s with all
experts on the card, and gemma4:12b about 168 / 347 at 300 W.

**First start.** `serve` for llama3.2:1b with empty caches took 7 to 27 s (most of it
compiling kernels), later starts 1.3 to 2.8 s. A toolkit older than the card makes the first
start longer: the RTX 5060 took 20 s with CUDA 12.8 and 32 s with 12.4, which has no target
for compute capability 12.0 ([tuning.md](tuning.md#what-a-new-device-needs)). Drivers from
535.230.02 to 620.73.04 and toolkits 12.2 to 13.1 ran.

In a user's first session from the packed archive on four rented cards (GTX 1080 Ti, RTX 3060,
RTX 4060 Ti, RTX 5070; 19 December) the first `run` compiled kernels for 30 to 67 s. Another
model's first start and the first `serve` compiled a few more (4 to 38 s). Later starts took
3 to 10 s to a short answer, by the size of the model, and 15 s at best on the slowest of the
four hosts.

Cards that ran a smaller check (Qwen3 0.6B top tokens against a reference card, two to four
clients) are listed in [model-validation.md](model-validation.md): among them the TITAN V,
Quadro RTX 5000 and 8000, RTX 3070, RTX A6000 and ASUS GX10.

## How the figures were taken

- **Card table**: a fresh server per setting, warmed with 45 s of requests, then three
  requests of 200 tokens; the median of three, averaged over two rounds. Context 1,024, one
  slot per request, the engine's own choices (no `tune`). Before each setting the card rests
  for up to 60 s, toward 60 °C.
- **Release-candidate bench**: `scallama bench` at the end of each check, after the verify
  runs, so the card was warm.
- **Warm against cooled.** A card that works for minutes is slower than a cooled one working
  for seconds. On an RTX A4000 (140 W, 90 °C target), cooled runs of one request gave 210,
  90 and 34 tokens/s for the three models; warm, 211, 71 and 25.
- **Hosts differ.** Of the 70 rented hosts that answered on 21 December, 33 had lowered their
  card's power limit (an RTX 5090 to 500 W of 600, an RTX 3090 to 200 W of 350). The card table
  takes a host at the card's own limit where one was on offer and names the limit where none
  was. Hosts can also share the card with other work, and their processors differ: see "What
  the host adds" under the card table. Two Tesla T4 hosts differed by 14% in November.

## Reference checks

Checks against a reference implementation cover prompt tokens, generated text, log
probabilities, vectors, decision probabilities and media layout. The
[model table](models.md#which-models-work) says what was checked for each model.

## Not covered

- AMD and Intel GPUs: not supported. The engine needs an NVIDIA card (CUDA driver, NVRTC,
  cuBLAS); without one, `--backend cpu` runs slowly ([install.md](install.md)).
- Hopper cards.
- More than four requests, contexts beyond 1,024 and hours of load in the card table.
- Models other than the three reference ones in the card table.
