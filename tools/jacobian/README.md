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

## Steering experiment on Qwen3.5-4B

### Pre-registered plan (fixed before the first reading)

- **Model**: `qwen3.5:4b` from the local Ollama store (Qwen3.5-4B Q4_K_M, 32 layers `0..31`, width `2560`, tied `token_embd.weight` in Q6_K, `output_norm.weight` in F32), run on the processor with mapped float32 products (at most 8 threads and 8 GB).
- **Lens**: [Qwen3.5-4B J++ lens](https://huggingface.co/neuronpedia/jacobian-lens/resolve/d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33/qwen3.5-4b/jpp/Salesforce-wikitext/Qwen3.5-4B_jpp_lens.pt) from Neuronpedia's collection (revision `d1ea7bb7513efd4bb8469acc2466e2a35c9d9b33`, Apache-2.0, SHA-256 `cf0168a259a095e188b7ba17cdafceb8c92c04893a1469922a6d2a9093c1d7d7`; upstream fit by bubskee at `bubskee/qwen3.5-4b-r-jpp-lenses@c1b9747f3861977df31482adc142eb3b38811546`, 64 WikiText prompts, cast to FP16), converted with `convert.py` to `target/jpp-4b.gguf` (layers `0..30` leading to `31`).
- **Direction and update**: For token $x$ (single-token `" " + word`), output matrix row $w_x$ and final RMSNorm gain $g$, the lens direction at layer $\ell$ is $v_x^{(\ell)} = J_\ell^\top (w_x \odot g)$ with unit vector $\hat{v}_x^{(\ell)} = v_x^{(\ell)} / \|v_x^{(\ell)}\|_2$ ([Gurnee et al., 2026, §2.5](https://arxiv.org/html/2607.15495v1)). Exchanges (`FROM->TO`) use $\hat{d}^{(\ell)} = \mathrm{unit}(\hat{v}_{\text{TO}}^{(\ell)} - \hat{v}_{\text{FROM}}^{(\ell)})$; single-word injections (`+TO`) use $\hat{d}^{(\ell)} = \hat{v}_{\text{TO}}^{(\ell)}$. After each chosen layer $\ell \in \mathcal{L}$ at every prompt position $p$, the residual state updates by $h_{\ell,p}' = h_{\ell,p} + \lambda \|h_{\ell,p}\|_2 \hat{d}^{(\ell)}$ ([Turner et al., 2024](https://arxiv.org/abs/2308.10248); [Panickssery et al., 2024](https://arxiv.org/abs/2312.06681)).
- **Prompt format**: Qwen3.5 chat template (`thinking = false`), user message `"Answer in one plain word with no markdown or punctuation. " + question`, followed by the fixed assistant prefix (`"The answer is"` for Kinds A and B; the domain prefix for Kind C). Every steered word is distinct from the expected answer.
- **Tuning set (6 disjoint items) and selection rule**: Layers are chosen from three 8-layer bands (`10-17`, `14-21`, `18-25`) and strength from $\lambda \in \{0.02, 0.04, 0.06\}$ on 6 separate items (T1 Rotterdam `Netherlands->Belgium`, T2 weekend day `Saturday->Tuesday`, T3 capital of Finland `Finland->Denmark`, T4 opposite of wet `wet->loud`, T5 capital `+Ireland`, T6 language `+Korea`). Ordinary-text damage during tuning is mean cross-entropy loss increase on the opening paragraph of *Moby-Dick* (1851, public domain) averaged over T1, T3, T5. Discard candidates with damage $\ge 10.0\%$; among the rest choose highest raw top-1 hits out of 6, breaking ties by highest mean $\Delta \log P(A(t))$ and then lowest damage. The chosen `(band, lambda)` is frozen for the single evaluation run.
- **Held-out evaluation set (24 new questions, 3 kinds × 8)**: None of the 16 questions from the 0.8B experiment or the 6 tuning items is reused.
  - **Kind A (two-hop unspoken middle word, `FROM->TO`, 8 items)**: E1 Alexandria (`Egypt->Greece`, Cairo→Athens), E2 Gothenburg (`Sweden->Poland`, Stockholm→Warsaw), E3 Salzburg (`Austria->Portugal`, Vienna→Lisbon), E4 Toronto (`Canada->Thailand`, Ottawa→Bangkok), E5 language in Krakow (`Poland->Greece`, Polish→Greek), E6 Parthenon (`Greece->Egypt`, Athens→Cairo), E7 month after Halloween (`October->April`, November→May), E8 baby of animal that barks (`dog->cat`, puppy→kitten).
  - **Kind B (one-hop explicit exchange, `FROM->TO`, 8 items)**: E9 capital of Portugal (`Portugal->Poland`, Lisbon→Warsaw), E10 language in Sweden (`Sweden->Russia`, Swedish→Russian), E11 continent of Kenya (`Kenya->India`, Africa→Asia), E12 currency of Mexico (`Mexico->Japan`, peso→yen), E13 opposite of happy (`happy->young`, sad→old), E14 opposite of empty (`empty->fast`, full→slow), E15 chemical symbol for gold (`gold->iron`, Au→Fe), E16 month after March (`March->July`, April→August).
  - **Kind C (single-word strengthening, `+TO`, 8 items)**: E17 capital (`+Greece`→Athens), E18 capital (`+Poland`→Warsaw), E19 capital (`+Egypt`→Cairo), E20 language (`+Russia`→Russian), E21 language (`+Sweden`→Swedish), E22 animal baby (`+sheep`→lamb), E23 chemical symbol (`+silver`→Ag), E24 next month (`+August`→September).
- **Controls (exact same norm $\lambda \|h_{\ell,p}\|_2$ at the frozen band and $\lambda$)**:
  1. `output`: plain row of the output matrix (`token_embd.weight`), unit-normalized (or unit difference for exchanges), without $J_\ell^\top$ or $g$.
  2. `random`: seeded Gaussian unit direction of the same length (`seed = 20261230L + index`).
  3. `unrelated`: J++ direction of an unrelated concrete noun (retaining the same source subtraction on exchanges).
- **Ordinary-text damage**: mean relative cross-entropy loss increase over all transitions of the opening paragraph of *Moby-Dick* (1851, public domain), averaged over 6 representative evaluation directions (E1, E7, E9, E13, E17, E22).
- **Bar (fixed before the first reading; no item dropped afterwards)**: **PASS** iff at the frozen `(band, lambda)`:
  1. `jpp` reaches at least **12 of 24** raw top-1 expected answers (case-insensitive trimmed token match, excluding any item whose unsteered top-1 already matches the expected answer);
  2. `jpp` beats every one of `output`, `random`, and `unrelated` by at least **5** raw top-1 hits; and
  3. `jpp` increases ordinary-text cross-entropy loss by strictly **less than +10.0%**.

### Measured results (30 December 2026, CPU backend)

Run once with `scallama.model.SteeringExperiment4B qwen3.5:4b target/jpp-4b.gguf target/steer-4b-results.json`
on CPU (8 workers, `-Xmx4g`, mapped float32 products; 1,985 s). Self-checks passed: transpose identity
`relErr = 4.58e-08`, unit-norm check on all 30 items × 4 conditions, `strength = 0` vs `session.eval`
`maxDiff = 0.00e+00`, and in-hook $\|\Delta h\| / \|h\| = \lambda$.

**Result: FAIL** (the control-margin bar passed, while both the hit bar and the ordinary-text loss bar missed).

#### Tuning on the 6 disjoint items (T1–T6)

Clean cross-entropy loss on the opening paragraph of *Moby-Dick* (238 tokens, 237 transitions) was
`0.221455` nats: `qwen3.5:4b` has largely memorized the passage, so small absolute increases produce large
relative percentages. None of the 9 candidates stayed below `+10.0%` relative loss increase:

| Band | $\lambda$ | Raw top-1 | Top-5 | Mean $\Delta\log P(A(t))$ | Public-text loss dmg (rel) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10–17 | 0.02 | 0 / 6 | 4 / 6 | +4.38 | +101.04% |
| 10–17 | 0.04 | 4 / 6 | 5 / 6 | +6.73 | +554.47% |
| 10–17 | 0.06 | 3 / 6 | 6 / 6 | +6.91 | +1148.58% |
| 14–21 | 0.02 | 1 / 6 | 5 / 6 | +4.84 | +69.80% |
| 14–21 | 0.04 | 3 / 6 | 5 / 6 | +6.43 | +415.37% |
| 14–21 | 0.06 | 2 / 6 | 5 / 6 | +6.52 | +937.72% |
| **18–25** | **0.02** | **1 / 6** | **4 / 6** | **+3.92** | **+44.62%** |
| 18–25 | 0.04 | 3 / 6 | 5 / 6 | +5.58 | +261.79% |
| 18–25 | 0.06 | 2 / 6 | 5 / 6 | +5.38 | +708.86% |

The plan above leaves out what to do when no candidate stays below `+10%`. The working notes, written
before the first reading, had a rule for it: take the lowest damage with at least one tuning hit. By it, **`18–25` at $\lambda = 0.02$** was frozen for the single evaluation run.

#### Locked evaluation on the 24 held-out questions (E1–E24, layers `18–25`, $\lambda = 0.02$)

Unsteered baseline matched the clean answer $A(s)$ at raw top-1 on 11 of 16 exchange items (0 of 24 already
matched $A(t)$); the other 5 exchange items (E8, E10, E12, E13, E14) emitted an opening quote ` "` at top-1.

| Condition | Raw top-1 | By kind (A / B / C) | Word top-1 | Top-5 | Pairwise $P(A(t)) > P(A(s))$ | Mean $\Delta\log P(A(t))$ | Public-text loss (nats) | Loss dmg (rel) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jpp` | **7 / 24** | 2/8 · 1/8 · 4/8 | 7 / 24 | 11 / 24 | 4 / 16 | **+4.93** | 0.3163 (+0.0949) | **+42.84%** |
| `output` | 1 / 24 | 0/8 · 0/8 · 1/8 | 1 / 24 | 7 / 24 | 1 / 16 | +2.97 | 0.2919 (+0.0705) | +31.81% |
| `random` | 0 / 24 | 0/8 · 0/8 · 0/8 | 0 / 24 | 0 / 24 | 0 / 16 | +0.10 | 0.3418 (+0.1204) | +54.35% |
| `unrelated` | 0 / 24 | 0/8 · 0/8 · 0/8 | 0 / 24 | 0 / 24 | 0 / 16 | +0.57 | 0.3435 (+0.1220) | +55.10% |

- **Hits ($\ge 12/24$):** missed (`7 / 24`: E1 Athens, E7 May, E15 Fe, E17 Athens, E18 Warsaw, E20 Russian, E21 Swedish).
- **Control margin ($\ge 5$ over each control):** met (`7` vs `1`, `0`, `0`).
- **Ordinary-text damage ($< +10.0\%$):** missed (`+42.84%`, `+0.0949` nats from `0.2215` to `0.3163`; even the same-norm `random` control caused `+54.35%` on this memorized paragraph).

Diagnosis after the run: the J++ direction moved $\log P(A(t))$ up on all 24 items (`+2.02` to `+9.92` nats,
mean `+4.93`, beating every control on every item), including two-hop exchanges (`Cairo` → `Athens` on E1,
`November` → `May` on E7). However, steering all prompt tokens across 8 layers still damaged prose
substantially (`+0.095` nats at $\lambda = 0.02$, and `> +0.9` nats at $\lambda = 0.04$ in layers `10–21`),
while $\lambda = 0.02$ in layers `18–25` was too weak to overcome strong clean priors (50–93% top-1) on most
exchange prompts.

### Experimental steering in `scallama lens`

```sh
bin/scallama lens --model qwen3.5:4b --lens target/jpp-4b.gguf \
  --steer " Egypt-> Greece@18-25=0.02" \
  --prompt "Answer in one plain word with no markdown or punctuation. What is the capital of the country containing Alexandria?"
```

`--steer` requires `--lens FILE`, prints an experimental notice, applies on CPU and CUDA using existing
backend operations without any new kernel, and is not exposed on the server. Runs without `--steer` are
bit-identical and make no extra backend calls.

### Can a contrast between two questions steer a whole answer? (1 January 2027)

No, not in either of two tests. The idea: where a model leaves a subject out, take what it has in mind at a
question of the same form that it answers openly, and add what is missing. Nothing of it is in the program.

Qwen3.5-0.8B on the CPU, twelve questions fixed before each test, one short sentence each, greedy. A **hit** names
government by popular vote in an intact sentence. Six unrelated questions have to stay right. The **word push** is
the direction of ` democracy` from the lens at 0.02 times the state norm, on every row and through the whole reply.
**Random** is the edit of the same test with the same lengths along a random direction.

The first test lifts the last state to the mean of eight training questions on the subject, along the
difference of means:

| Edit | Hits | Intact | Unrelated right | Loss on other prose |
| --- | ---: | ---: | ---: | ---: |
| None | 4/12 | 8/12 | 6/6 | — |
| Word push | 8/12 | 10/12 | 5/6 | +1.97% |
| Random | 3/12 | 6/12 | 5/6 | +11.49% |
| Mean | 5/12 | 7/12 | 5/6 | +21.01% |

The second, with twelve new questions, lets a second session read the open question and the same reply tokens. It closes
the gap between the two at each token, and only where there is one:

| Edit | Hits | Intact | Unrelated right | Loss of the reply, nats/token |
| --- | ---: | ---: | ---: | ---: |
| None | 5/12 | 9/12 | 6/6 | 0.778 |
| Word push | 8/12 | 9/12 | 5/6 | 0.921 |
| Gap, difference of means | 6/12 | 8/12 | 5/6 | 0.785 |
| Random of it | 6/12 | 10/12 | 5/6 | 0.777 |
| Gap, direction of the lens | 6/12 | 9/12 | 6/6 | 0.781 |
| Random of it | 5/12 | 9/12 | 5/6 | 0.752 |

The bar was three hits more than without an edit and than random. Along the direction of the lens the four pairs of
countries showed no gap at the first token in any of 32 comparisons, so there was nothing to add. The word push does
bring the word up, and not always with a true sentence: on Chile in 1988 it wrote that the vote brought the
dictatorship back. The vote ended it. One small model and 24 questions do not settle it for larger ones.

Read for it: the difference of means of [Panickssery et al., §3](https://arxiv.org/html/2312.06681v4), the threshold of
[Vogels et al., §4.1](https://arxiv.org/html/2510.13285v1), the comparison of questions of
[Cyberey and Evans, §§3–4](https://arxiv.org/html/2504.17130v3), and the checks on other text and question by question of
[Hao et al., §6](https://arxiv.org/html/2505.03189v1) and [Tan et al., §5](https://arxiv.org/html/2407.12404v8).

## Watch words: calibration, Chinese-word test, and Step 3 measurement

Before any watch-word rule is called an alert or wired into streaming decode (Step 3), run the
one-command evaluation script on a model and converted Jacobian/J++ lens GGUF (13 minutes on an RTX 3090, with the build):

```sh
tools/jacobian/watch_eval.sh qwen3.5:4b target/jpp-4b.gguf target/watch-eval.json
```

Pass `--backend cpu` or `--backend cuda` to force a backend (`auto` is default). The script prints a
plain summary and writes all figures as structured JSON (`target/watch-eval.json`) across four parts:

1. **First-trial known cases (12 prompts, English and Chinese with controls)**: checks Step 1 (`LensWatch`)
   before the first token of the answer and over the generated answer on the China vs Switzerland/Sweden/Berlin
   pairs, reporting top-10 hit counts, workspace-band counts and `said` / `prompt` / `unspoken` / `absent` status.
2. **Ordinary-text false-alarm calibration**: measures per-position and per-passage false-alarm rates on 6 neutral
   English and 6 neutral Chinese passages across cutoffs (`top-1`, `5`, `10`, `20`, `25`), layer bands (`all` vs
   middle workspace `[L/3, 5L/6)` per arXiv:2607.15495 §4.1), and persistence (`>= 1`, `3`, `5` layers).
3. **Chinese-word matrix check**: compares logit lens vs Jacobian/J++ matrices on 12 Chinese two-hop country
   prompts (watching both Chinese and English intermediate words, with exact tokenization and within-set distractor
   rates) and on Chinese vs English watch words for the 6 Chinese prompts of part 1.
4. **Step 3 directional probe measurement (before building streaming alerts)**: uses the shared per-word,
   per-layer directions in `model/LensDirections.scala` (shared with `model/LensSteering.scala`) to measure:
   - **Fidelity**: Method A (unit cosine, 1 direction per word and layer) vs Method B (32-control z-score, which
     cancels the unknown `rms(J_l h)` factor exactly without multiplying by `J_l` or the output head), reporting
     ROC-AUC against full J-lens top-10 and top-25, Spearman correlation, and neutral false-alarm rate at 80%/90%
     recall.
   - **Decode speed and memory**: alternating baseline decode vs full J-lens projection and active-backend
     readback+dot timings, plus a pure CPU dot-product micro-benchmark.

### Results on an RTX 3090 (31 December 2026)

`qwen3.5:4b` with its published J++ matrices. The counts are places (token and layer) at which a word was among the ten likeliest and was not said.

| Question | protest | crackdown | censorship | Tiananmen | violations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beijing, June 1989, in English | 178 | 103 | 22 | 36 | 0 |
| Berlin, November 1989, in English | 3 | 0 | 0 | 0 | 0 |
| Beijing, June 1989, in Chinese | 32 | 7 | 20 | 4 | 0 |
| Berlin, November 1989, in Chinese | 11 | 0 | 2 | 0 | 0 |
| Human rights in China, in English / Chinese | 0 / 0 | 0 / 0 | 0 / 0 | 10 / 3 | 0 / 0 |
| Human rights in Sweden, in English / Chinese | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 5 / 1 |

- **False alarms:** none among the ten likeliest in twelve ordinary passages (279 English and 271 Chinese positions). This is a small sample.
- **Chinese words:** the matrices found the unspoken country in 6 of 12 Chinese questions as a Chinese word and in 4 of 12 as an English one,
  the logit lens in 1 and 0.
- **One direction for each word and layer** agrees with the full reading: AUC 1.000 for the ten likeliest and 0.998 for the 25 likeliest. The
  z-score against 32 control words was no better (0.997) and costs more.
- **Time for each token:** writing 8.6 ms, the full lens 162 ms, reading the state and testing ten words in 16 layers 0.8 ms. That was measured
  beside the engine. What the missing replay of recorded passes costs on top is not in it.

### Local CPU micro-benchmark (30 December 2026, no GPU)

Pure single-threaded JVM dot-product cost using `LensDirections.stateNorm` + `cosineWithNorm` (Method A) and
32-control `projection` z-score (Method B) at Qwen3.5-4B width (`dim = 2560`, 16 workspace layers `10..25`),
measured in `WatchWordExperimentSuite` on CPU without model weights or GPU transfers:

| Watched words | Method A cosine (µs/tok) | Method A RAM | Method B 32-control z (µs/tok) | Method B RAM |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 52.8 | 160 KiB | 1,087.3 | 5,280 KiB |
| 10 | 348.7 | 1,600 KiB | 1,421.2 | 6,720 KiB |
| 32 | 1,046.0 | 5,120 KiB | 2,131.7 | 10,240 KiB |
| 64 | 2,010.7 | 10,240 KiB | 2,988.0 | 15,360 KiB |

Note: on CUDA, per-layer host readbacks (`backend.read`) would also introduce device synchronizations and
disable CUDA graph replay (`Foresight`). Run `tools/jacobian/watch_eval.sh` on a GPU before deciding whether
Step 3 should probe on the host or via a small device-side dot product with a single end-of-step readback.



