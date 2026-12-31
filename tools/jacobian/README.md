# Jacobian lens experiment on Qwen3.5-0.8B

## Convert the matrices

[Neuronpedia's collection](https://huggingface.co/neuronpedia/jacobian-lens) holds Jacobian lenses for many models, each
under the licence its page names. `convert.py` turns one of its `.pt` files into a GGUF file for `scallama lens --lens`.
It needs Python 3.11 or newer and nothing else:

```sh
python3 -I tools/jacobian/convert.py Qwen3.5-0.8B_jacobian_lens.pt lens.gguf --model Qwen/Qwen3.5-0.8B
python3 -I tools/jacobian/test_convert.py
```

A `.pt` file is a PyTorch archive with a pickle, and a pickle can run code. The converter lets it name only the three
things that a table of F16 matrices needs, puts plain values in their place, and refuses the file otherwise. It checks
that each matrix is square, as wide as the file says, and stored row after row. The GGUF tensor `jlens.blk.N.weight` keeps
those rows: to apply it to a row of activations, multiply by its transpose. The header holds the model, the digest of the
`.pt` file, the width, the layer the matrices lead to and the number of prompts. That layer is the one after the last matrix;
the collection's page names the few lenses that end earlier, which need `--target`. Lenses with BF16 matrices are refused.

The experiment below uses [the lens of Qwen3.5-0.8B](https://huggingface.co/neuronpedia/jacobian-lens/resolve/d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33/qwen3.5-0.8b/jlens/Salesforce-wikitext/Qwen3.5-0.8B_jacobian_lens.pt)
(Apache-2.0, SHA-256 `aa26b68ed73cf903280dbd8d1806f4ed8580aad205f396a5c997ee19259c9b48`) as `target/fetched/jlens.pt`,
converted into `target/jlens.gguf`. Its [fit](https://huggingface.co/neuronpedia/jacobian-lens/blob/d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33/qwen3.5-0.8b/jlens/Salesforce-wikitext/config.yaml)
used BF16 weights and 233 WikiText prompts. The model has
[24 layers](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json), so the matrices of layers 0 to 22 lead to layer 23.

## Save states on the processor

Use the three GGUF text models from [Unsloth's Qwen3.5-0.8B GGUFs](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0)
(Apache-2.0). Check the SHA-256 of each download.

| File under `target/fetched/` | SHA-256 |
| --- | --- |
| `Qwen3.5-0.8B-BF16.gguf` | `cedf89af31c9041b601fa58303285bc46d99c51baee1b13f5e919626ca526ee5` |
| `Qwen3.5-0.8B-Q4_K_M.gguf` | `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517` |
| `Qwen3.5-0.8B-Q8_0.gguf` | `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c` |

Use new directories. Each capture needs about 1 GB for its decoded head alone.
The reference needs Python 3.11 or newer and NumPy.

```sh
set -e
python3 -I tools/jacobian/test_reference.py
for kind in BF16 Q4_K_M Q8_0; do
  model=target/fetched/Qwen3.5-0.8B-$kind.gguf
  sbt -J-Xmx4g -batch "Test/runMain scallama.model.JacobianCapture $model tools/jacobian/prompts.txt target/$kind"
  python3 -I tools/jacobian/reference.py target/fetched/jlens.pt target/$kind
done
```

`JacobianCapture` reads one raw prompt per line in a fresh session, one token
at a time. For its last token, it saves the state after each feed-forward
residual addition (`states.f32`) and the model's own logits (`logits.f32`).
It also writes the final RMS gain, output matrix, prompt token IDs and decoded
vocabulary. All float files hold little-endian float32 values in row order.
The projection uses each file's own tied embedding table. In Q4_K_M that
table is stored as Q6_K.

## Read the saved rows

The [paper, §2.1](https://arxiv.org/html/2607.15495v1#S2.SS1)
(arXiv v1, [nonexclusive distribution licence](https://arxiv.org/licenses/nonexclusive-distrib/1.0/))
applies the Jacobian before the final normalization. See also the
[block hooks](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/hooks.py#L46-L63),
[matrix product](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/lens.py#L135-L143)
and [output projection](https://github.com/anthropics/jacobian-lens/blob/581d398613e5602a5af361e1c34d3a92ea82ba8e/jlens/hf.py#L166-L174)
in the released code (Apache-2.0).

For each saved row `h`, set `z = h @ J.T` for the Jacobian lens and `z = h`
for the logit lens. Read logits as
`(z / sqrt(mean(z²) + 1e-6) * gain) @ head.T`. The reference reads the
original FP16 rows independently of the GGUF writer. It uses float32
for the products and normalization. The processor rounds differently, so
the check allows a small absolute and relative error. BF16 describes the stored
weights. The publisher casts to the head's precision before normalization.
The exact revision of the model used in the fit was not recorded.

`reference.py` checks the last block without a Jacobian against all saved
output logits and the ordered top ten. It writes `top.json` with the prompt
IDs, top ten IDs and logits for both lenses and the recomputed final row. It ranks
the full vocabulary by logit, with the lower token ID first in a tie.
Softmax preserves this order.

## Compare precisions and lenses

Run the comparison across BF16, Q8_0 and Q4_K_M:

```sh
python3 -I tools/jacobian/test_compare.py
python3 -I tools/jacobian/compare.py target/BF16 target/Q8_0 target/Q4_K_M --prompts tools/jacobian/prompts.txt
```

`compare.py` checks that all three captures share the same prompt token IDs and
vocabulary, then compares the raw top-10 token IDs (no filtering) over all
8 prompts × 23 source blocks = 184 cells (excluding the final block 23, which
has no Jacobian matrix).

### Measured result on Qwen3.5-0.8B (CPU backend)

Final-layer self-check (`reference.py` vs saved engine logits, 1,986,560 values):
max absolute error `2.57e-5` (BF16), `2.96e-5` (Q8_0) and `3.43e-5` (Q4_K_M),
with exact ordered top-10 agreement on every prompt.

The bar, set before any output was read: mean top-10 intersection strictly
above 5 of 10 on Q4_K_M vs BF16, and strictly more than half of the 184 cells
sharing more than 5 of 10. **Result: PASS.**

| Comparison (blocks 0–22, 184 cells) | Mean top-10 | Min–max | Cells >5/10 | Mean top-5 | Top-1 exact |
| --- | ---: | :---: | ---: | ---: | ---: |
| Jacobian Q4_K_M vs BF16 | 8.77 / 10 | 6–10 | 184 / 184 (100.0%) | 4.38 / 5 | 164 / 184 (89.1%) |
| Jacobian Q8_0 vs BF16 | 9.88 / 10 | 9–10 | 184 / 184 (100.0%) | 4.93 / 5 | 182 / 184 (98.9%) |
| Logit lens Q4_K_M vs BF16 | 8.25 / 10 | 6–10 | 184 / 184 (100.0%) | 4.10 / 5 | 163 / 184 (88.6%) |
| Logit lens Q8_0 vs BF16 | 9.80 / 10 | 8–10 | 184 / 184 (100.0%) | 4.89 / 5 | 181 / 184 (98.4%) |
| Final block 23 Q4_K_M vs BF16 (8 prompts) | 8.88 / 10 | 7–10 | 8 / 8 (100.0%) | 4.12 / 5 | 4 / 8 (50.0%) |
| Final block 23 Q8_0 vs BF16 (8 prompts) | 9.88 / 10 | 9–10 | 8 / 8 (100.0%) | 5.00 / 5 | 8 / 8 (100.0%) |

Across layer bands on Q4_K_M vs BF16, Jacobian-lens top-10 agreement stays high
throughout the model: 9.09/10 in blocks 0–7, 8.69/10 in blocks 8–15, and
8.48/10 in blocks 16–22 (lowest single layer: block 17 at 7.75/10). BF16's
top-1 token appears inside Q4_K_M's top-10 in all 184/184 cells.

Jacobian lens vs logit lens: within each precision the two lenses largely
disagree on raw top-10 tokens (mean intersection 2.06/10 on BF16, 2.04/10 on
Q8_0, 1.73/10 on Q4_K_M; top-1 match 18–19%).

- Prompts 0–3 have a country between the question and its answer. In blocks 8–15,
  the window chosen before the run (32 cells), the Jacobian lens alone has the
  right country in its top-10 in 2 cells on BF16, 3 on Q8_0 and 4 on Q4_K_M, and
  one of the other three countries in 3, 4 and 9. So this check does not speak
  for the lens on a model of this size.
- Over all source blocks 0–22 (92 cells), looked at afterwards, it has the right
  country in 8, 9 and 13 cells and another one in 3, 4 and 10. It has the right
  capital in 18, 18 and 19 cells, all in blocks 17–22, and another one in 4, 4
  and 5. In no cell does the logit lens alone have one of these words. The
  tests below ask the same of a 4B model.

## The same numbers as the publishers' code

`original.py` reads prompts with the publishers' own code and the original model in PyTorch, and compares every list of
tokens with ours. `published.py` below makes the list of questions:

```sh
sbt -batch "Test/runMain scallama.model.JacobianReadings cpu target/fetched/Qwen3.5-0.8B-BF16.gguf target/questions.tsv 0-22 last target/small target/jlens.gguf"
python3 tools/jacobian/original.py CODE MODEL target/fetched/jlens.pt target/questions.tsv target/small
```

`CODE` is a copy of the [released code](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e)
and `MODEL` the folder of the
[original weights](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), which the BF16 file above
holds without quantization. On 30 December 2026, with PyTorch 2.16.0 and transformers 5.27.1, both sides on a processor in 32-bit floating
point, 180 prompts at 23 layers gave 4,140 lists of ten tokens for each lens. All 8,280 hold the same tokens with the same first
one. The logits in them differ by less than 0.0001.

## Does it show more than the logit lens?

A question in two steps such as "The capital of the country containing Milan is" has a word in between, Italy, that neither
the question nor the answer names. `JacobianReadings` reads a list of such questions with the logit lens and with each lens
file named, and `between.py` counts in how many a lens shows that word among its first ten:

```sh
sbt -batch "Test/runMain scallama.model.JacobianReadings auto MODEL tools/jacobian/questions.tsv 11-26 all target/readings jlens.gguf jpp.gguf"
python3 -I tools/jacobian/between.py target/readings tools/jacobian/questions.tsv
```

`auto` takes the graphics card and `cpu` the processor, where a 4B model needs a heap of 22 GB (`-J-Xmx22g`).

### First test, 30 December 2026

Qwen3.5 4B, [Unsloth's Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
on the processor, with two lenses of
[the collection](https://huggingface.co/neuronpedia/jacobian-lens/tree/d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33/qwen3.5-4b): the Jacobian
lens fitted on 1,000 prompts, and the J++ lens, for which matrices of several kinds of states are
[mixed so that they show more concepts](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace)
([bubskee's fit](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses)).
Fixed before the first reading: the 24 questions of `questions.tsv` (a city, its country, and the country's capital, currency or
language), layers 11 to 26 of 0 to 31, every position from the end of the city's name on, and the bar. A lens shows more if it has the
country in at least five questions more than the logit lens, and if its margin over the other countries of the same group is
larger by 0.20. **The bar was not met:**

| Lens | Country shown | Another country of the group | Margin |
| --- | ---: | ---: | ---: |
| logit lens | 16 of 19 questions | 0.000 | 0.84 |
| Jacobian lens | 19 of 19 | 0.023 | 0.98 |
| J++ lens | 19 of 19 | 0.015 | 0.98 |

Five questions do not count, as the model does not answer them. A look at the same readings afterwards shows where the lenses
differ. The logit lens has the country from layer 24 on (median, never before 21), the other two mostly from layer 11, the first
that was read. Behind the city's name alone, the logit lens has the country in 2 questions, the Jacobian lens in 7 and the J++ lens
in 15.

### Second test

It asks for what that look suggests, with new questions (`questions-2.tsv`: continents, animals, people), and was fixed before any of
them was read. The model, the lenses, the first ten tokens and the rule for the questions that count are the same. For each of the two
lenses, two claims stand on their own:

1. It shows the word earlier: layers 8 to 20, from the end of the description on (`between.py ... 8-20`).
2. It shows the word where the model uses it: layers 11 to 26, behind the description alone (`between.py ... 11-26`).

The bar for each: at least 8 questions more than the logit lens, and another word of the group in at most a quarter as many. With
fewer than 14 questions that count there is no result.

**There is no result:** only 7 of the 24 questions count. Their wording was at fault. After "The country where the author of
Hamlet was born is" the model goes on with "known" or "located" and not with the answer. In the seven that count, the logit
lens, the Jacobian lens and the J++ lens show the word in 0, 3 and 4 for the first claim, and in 2, 3 and 6 for the second.

### The publishers' own evaluation

The third test takes neither its questions nor its measure from us. The publishers released
[six sets](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e/data/evaluations) (Apache-2.0):
facts in two steps, questions in other languages, arithmetic, couplets, scenes that suggest a word, and misspelt words. Each question
names the words that the model should have in mind at one position. It passes at k as far as a lens lists these words among its first k
tokens there, in any layer. `published.py` chooses 30 questions of each set, spread evenly over it, and counts:

```sh
python3 -I tools/jacobian/published.py choose target/evaluations 30 > target/questions.tsv
sbt -batch "Test/runMain scallama.model.JacobianReadings auto MODEL target/questions.tsv 0-30 last target/published jlens.gguf jpp.gguf"
python3 -I tools/jacobian/published.py count target/published target/questions.tsv
```

Model, lenses and file are those of the first test, read in all layers that the matrices start from. The bar for each of the two lenses:
pass@10 over the 180 questions at least 0.10 above the logit lens's, and above it in at least four of the six sets, while the words of
the other questions of a set are listed at most a quarter as often. This was fixed before the first reading, and it is the last test
with this model.

**The J++ lens meets the bar, the Jacobian lens does not** (30 December 2026):

| Lens | pass@10 | pass@1 | Words of the other questions, at 10 | Sets above the logit lens |
| --- | ---: | ---: | ---: | ---: |
| logit lens | 0.347 | 0.169 | 0.031 | |
| Jacobian lens | 0.388 | 0.157 | 0.072 | 4 of 6 |
| J++ lens | 0.557 | 0.318 | 0.121 | 5 of 6 |

The J++ lens shows more of the words than the logit lens in 61 questions and fewer in one. By set, at 10:

| Set | Logit lens | Jacobian lens | J++ lens |
| --- | ---: | ---: | ---: |
| facts in two steps | 0.367 | 0.567 | 0.567 |
| other languages | 0.300 | 0.392 | 0.658 |
| arithmetic | 0.383 | 0.633 | 0.817 |
| couplets | 0.033 | 0.033 | 0.133 |
| scenes | 0.000 | 0.067 | 0.167 |
| misspelt words | 1.000 | 0.633 | 1.000 |

A look afterwards adds three things:

- 24 of the 180 questions are among the 64 that these J++ matrices were [tuned on](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/blob/c1b9747f3861977df31482adc142eb3b38811546/evaluation/split.json). Without
  them the J++ lens has 0.551 and the logit lens 0.335.
- In arithmetic the J++ lens also lists 0.544 of the other questions' numbers and words. Without this set it has 0.505 and the logit lens
  0.340, while the Jacobian lens shows no more than the logit lens (0.338).
- The 4-bit file loses next to nothing. The author published [the rank of each word](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/blob/c1b9747f3861977df31482adc142eb3b38811546/evaluation/heldout_raw_ranks.csv)
  on the full weights, for 82 of these questions. There the logit lens has 0.409 and the J++ lens 0.540, here 0.412 and 0.549, and the
  single questions come out the same in 81 and in 78.

So take the J++ matrices for `--lens` where the collection has them.

## Run inside scallama

With the converted GGUF from step 1 (`target/jlens.gguf`), pass `--lens` to
`scallama lens`:

```sh
bin/scallama lens --model target/fetched/Qwen3.5-0.8B-Q4_K_M.gguf \
  --lens target/jlens.gguf --prompt "The capital of France is" --raw --top 10
```

Each source layer's matrix is loaded and freed one layer at a time on the active
backend (CPU or CUDA, using the existing matrix products), keeping extra memory
bounded to a single `d × d` matrix. The final target layer uses the identity map
and matches the model's own distribution.
