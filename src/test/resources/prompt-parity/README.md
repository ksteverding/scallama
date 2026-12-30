# Prompt token fixtures

The baseline is `84ff48ebefde10d4d4308c922b1e15ffeb9bd454`. Each line of
`main-ids.tsv.gz` contains a complete sequence of IDs and the tab-separated
model/format/history keys that produced it. Additional keys ending in an exception ID
contain main's tokenization after the listed text edit or literal-tag encoding.
The file also contains nine ordinary decision, embedding and read-out inputs. The first
integer of a decision row is the reusable state prefix length. [Exception manifest](exceptions.json)

In image cases, negative entries identify the media source and row at that input position.
The clock in the Llama and Harmony templates is fixed to the day of the recording.
The chat matrix is 21 histories × 21 formats × 24 installed model tokenizers; 20 formats are
held since 1 December 2026. The format `nemo` was main's renderer of the template that the
Mistral NeMo file carries, with a space of the template's beside each tag. Mistral's models
are written as Mistral's own tokenizer library writes them since (`templates.Mistral`), and
`MistralReferenceSuite` holds them to that library's token ids, so the `nemo` rows of the
baseline are no longer read and its finish rows are taken out. Six intended
Harmony differences affect eight format/history pairs. D1 Omni also reserves the word
`python`. For its three histories carrying that name, the suite re-encodes only the runs
where main read caller-written `python` as a control. Every structural ID, including those
in the printed native Python manual and Llama's `ipython` role, still comes from the baseline.

Since 30 December 2026 the formats of Qwen3.5 and DeepSeek write what the publishers' templates write,
which `PublishedTemplatesSuite` checks. Their rows are no longer read. ChatML and Phi no longer take
the white space off a text, so the suite gives them texts without any.

The schema-extension history includes a boolean and an object containing a list of strings.
Both Coder templates turn the caller's `tool_call` key into XML. Twelve vocabularies
reserve the resulting tags. For those 24 rows, the recorder re-encodes the ordinary text
between the surrounding structural IDs with special parsing off. All other formats and
vocabularies use main's full sequence for this history. [Exception manifest](exceptions.json)

`main-finishes.tsv` records what main's buffered, streaming and constrained readers emitted
at four cuts in each of the 18 other formats. The HTTP suite checks the resulting whole and
streaming finish reasons at both limits.

Gemma 2 came after that baseline. `gemma2-ids.tsv.gz` and `gemma2-finishes.tsv` hold the
rows of its format on all 25 vocabularies and of its vocabulary (`gemma2:2b`) under all 22
formats, recorded on `5dc2255`, the last revision that had the family and encoded a prompt as
one string. One difference is intended there (G01 in the manifest): system text before an
answer is a user turn of its own. To reproduce them, run the commands below with `5dc2255`
in place of the baseline and `'Test/runMain scallama.tokenizer.RecordMain gemma2'`, and
compare the two `gemma2-` files. Without the argument the recorder leaves Gemma 2's rows
out. The recorder now omits NeMo on both baselines, including the 21 histories that
paired the Gemma 2 vocabulary with the NeMo format.

The compressed baseline still holds the 504 rows of the format `nemo`; a new recording
writes none, so the `diff` at the end of the commands below shows exactly those rows.

To reproduce the fixtures with the model files installed, run these commands in Bash from
the branch containing the tests. The build and recorder run in a temporary copy of main.

```bash
baseline=$(mktemp -d)
git archive 84ff48ebefde10d4d4308c922b1e15ffeb9bd454 | tar -x -C "$baseline"
tests=src/test/scala/scallama/tokenizer
resources=src/test/resources/prompt-parity
mkdir -p "$baseline/$resources"
cp "$tests"/{PromptParityCases,OtherPromptParity,FinishParity}.scala tools/measure/prompt-parity/RecordMain.scala "$baseline/$tests/"
cp "$resources/exceptions.json" "$baseline/$resources/"
(cd "$baseline" && sbt 'Test/runMain scallama.tokenizer.RecordMain')
diff <(gzip -dc "$resources/main-ids.tsv.gz") <(gzip -dc "$baseline/$resources/main-ids.tsv.gz")
diff "$resources/main-finishes.tsv" "$baseline/$resources/main-finishes.tsv"
```
