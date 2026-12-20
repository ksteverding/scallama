#!/bin/bash
# Compare sustained median tokens/s. Without a reference checkout, --smallest uses the lightest
# current row that is timed.
# With a reference checkout (docs/testing.md, "Checking sustained speed"), time both builds of each of four mid-size models at all
# widths, in turn: five samples each, one a process, the first place alternating. Only one request
# decides. The smallest model only has to run: its rates do not decide. Every timed run
# has prompt lookup off: its gain depends on the text generated (docs/testing.md).
# Exit 3 means unavailable, 4 means inconclusive, and 1 means a loss or failed check.
set -euo pipefail
export LC_ALL=C CUDA_DEVICE_ORDER=PCI_BUS_ID
. "$(dirname "$0")/common.sh"
record=0
[[ ${RECORD:-} != 1 ]] || record=1
smallest=0
case "${1:-}" in
  --record) record=1; shift ;;
  --smallest) smallest=1; record=0; shift ;;
esac
visible=${CUDA_VISIBLE_DEVICES-0}
gpu=${visible%%,*}
card=$(nvidia-smi -i "$gpu" --query-gpu=name --format=csv,noheader 2>/dev/null) || card=""
card=${card// /-}
[[ -n $gpu && -n $card ]] || { echo "against.sh: no card"; exit 3; }
kept="$HERE/fixtures/one-request/$card.tsv"
reference=""
if (( smallest && $# >= 1 )); then kept=$1; shift; fi
if (( smallest && $# == 1 )); then reference=$1; shift; fi
(( $# == 0 )) || { echo "usage: against.sh [--record | --smallest [BASELINE [MAIN_CHECKOUT]]]"; exit 2; }
loss=${LOSS:-3}
[[ $loss =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "LOSS must be a nonnegative percentage"; exit 2; }
# The launcher keeps the start-up cache of one build only: a warm-up removes those of other
# builds from the jvm folder of the cache directory, which it finds as follows. So that each
# build is warmed up once, not before every sample, the cache a warm-up leaves is copied aside
# and put back before a timed run of its build. Nothing else in that directory is touched: kept
# trials and kernels stay shared by both builds, as they are when each sample is warmed up.
jvm="${SCALLAMA_CACHE_DIR-${XDG_CACHE_HOME:-${HOME:+$HOME/.cache}}/scallama}/jvm"
# Puts the start-up cache of BUILD back where the other build's warm-up removed or replaced it,
# and notes where, so that the end leaves the folder as the last warm-up left it.
restore() {
  local build=$1 name
  name=$(cat "$work/aot.$build.name") || return 1
  cmp -s "$work/aot.$build" "$jvm/$name" && return 0
  cp "$work/aot.$build" "$jvm/$name.part.$$" && mv "$jvm/$name.part.$$" "$jvm/$name" || return 1
  printf '%s\t%s\n' "$build" "$jvm/$name" >> "$work/restored"
}
# Removes the caches put back that are not the last warm-up's.
unrestore() {
  [[ -s $work/restored ]] || return 0
  local last build path
  last=$(cat "$work/aot.last" 2>/dev/null) || last=""
  while IFS=$'\t' read -r build path; do
    [[ $build == "$last" ]] || rm -f "$path"
  done < "$work/restored"
}
work=$(mktemp -d "$(realpath "$SCRATCH")/against.XXXXXXXX")
pending=""
trap 'unrestore; rm -rf "$work"; if [[ -n $pending ]]; then rm -f "$pending"; fi' EXIT
rates="$HERE/rates.awk"
tokens=1500
defaults=(qwen3:0.6b llama3.2:1b gemma3:4b qwen3:14b gemma4:12b granite4.2:8b mistral:7b gemma2:9b)
# Decide a merge: four models of a size people run, two older (2023 and 2024) and two recent,
# of four families, installed on every card that runs the merge check (owner, 5 and
# 14 December 2026).
deciding=(mistral:7b gemma2:9b granite4.2:8b gemma4:12b)
# Too small to time. The same build measured against itself differed by 28.6% at one request
# on a rented RTX 4090. It has to run; its rates are printed and never decide (owner,
# 14 December 2026).
tiny=qwen3:0.6b
# Whether MODEL is in the list of installed models that was written to $work/installed.
has() {
  python3 -c 'import json, sys; sys.exit(sys.argv[2] not in {row["name"] for row in json.load(open(sys.argv[1]))})' \
    "$work/installed" "$1"
}
if [[ -n $reference ]]; then
  # Help is available before loading weights. A broken build is a failure of the check.
  build=()
  [[ ! -f $reference/build.sbt ]] || build=(--rebuild)
  help=$(cd "$reference" && bin/scallama "${build[@]}" bench --help) || exit 1
  if [[ $help != *"--tokens "* || $help != *"--requests "* || $help != *"--runs "* ||
        $help != *"Report fields: model weight bytes, individual runs, low, high, spread and median."* ]]; then
    echo "unavailable: main lacks the five-sample bench report"; exit 3
  fi
  (cd "$reference" && bin/scallama list --json) > "$work/installed" || exit 1
  for model in "${deciding[@]}"; do
    if ! has "$model"; then
      echo "unavailable: $model is not installed on $card, and it decides the merge check"; exit 3
    fi
  done
fi
touch "$work/current" "$work/rows"
if [[ -s $kept ]]; then
  awk -v mode=fixture -f "$rates" "$kept" > "$work/current"
elif (( record )); then
  echo "against.sh: recording a first baseline for $card"
elif [[ -z $reference ]]; then
  echo "against.sh: no figures kept for $card; run against.sh --record"; exit 3
fi
selected=()
if [[ -n $reference ]]; then
  selected=("${deciding[@]}")
elif (( smallest )); then
  mapfile -t selected < <(awk -F '\t' -v t="$tiny" '$1 != t' "$work/current" | sort -t $'\t' -nk7,7 | head -1 | cut -f1)
elif [[ -n ${MODELS:-} ]]; then
  read -ra models <<< "$MODELS"
  for model in "${models[@]}"; do
    if (( ! record )) && awk -F '\t' -v m="$model" '
        $1==m {if (FILENAME==ARGV[1]) kept=1; else current=1}
        END {exit !(kept && !current)}' "$kept" "$work/current"; then continue; fi
    selected+=("$model")
  done
elif (( record )) && [[ -s $kept ]]; then
  # What is kept, and the models that decide a merge where they are installed: a merge
  # compares each of them with its kept figure too.
  (cd "$ROOT" && bin/scallama list --json) > "$work/installed" || exit 1
  mapfile -t selected < <(cut -f1 "$kept"; for model in "${deciding[@]}"; do
    if ! cut -f1 "$kept" | grep -qxF "$model" && has "$model"; then echo "$model"; fi; done)
elif (( record )); then
  selected=("${defaults[@]}")
else
  mapfile -t selected < <(cut -f1 "$work/current")
fi
(( ${#selected[@]} )) || { echo "against.sh: no current baseline for $card"; exit 3; }

# The warm-up of one build, which also builds the candidate before its first model. In a merge
# comparison it copies the build's start-up cache, the one .aot file the warm-up left, aside
# as BUILD.
warm() (
  local checkout=$1 model=$2 build=$3
  cd "$checkout" || exit 1
  local rebuild=()
  [[ $checkout == "$reference" || ! -f build.sbt || $model != "${selected[0]}" ]] || rebuild=(--rebuild)
  if ! SCALLAMA_AOT=warm bin/scallama "${rebuild[@]}" bench --backend cuda --model "$model" --requests 1 > "$work/bench" 2>&1; then
    tail -5 "$work/bench"; echo "$model: the warm-up bench did not run"; exit 1
  fi
  [[ -n $reference ]] || exit 0
  local caches=()
  mapfile -t caches < <(find "$jvm" -maxdepth 1 -name '*.aot' -type f 2>/dev/null)
  if (( ${#caches[@]} != 1 )); then
    echo "$model: after the warm-up of $build, $jvm holds ${#caches[@]} start-up caches, not one"; exit 1
  fi
  cp "${caches[0]}" "$work/aot.$build" && basename "${caches[0]}" > "$work/aot.$build.name" || exit 1
  printf '%s\n' "$build" > "$work/aot.last"
)
# One sample: a process with one timed run at each width of WIDTHS, on a card cooled first, into OUT.
timed() (
  local checkout=$1 model=$2 out=$3 widths=$4
  cd "$checkout" || exit 1
  cool "$gpu" || exit 1
  # What the card did during the sample is kept beside it: a heat or power limit inside a
  # sample is then read from the report, not guessed.
  card_watch "${out/sample./card.}" "$gpu" & local watch=$! result=0
  SCALLAMA_AOT=use SCALLAMA_LOOKUP=0 bin/scallama bench --backend cuda --model "$model" --parallel 4 --tokens "$tokens" --requests "$widths" --runs 1 > "$out" 2>&1 || result=$?
  kill "$watch" 2>/dev/null; wait "$watch" 2>/dev/null || true
  if (( result )); then tail -5 "$out"; echo "$model: bench failed"; exit 1; fi
)
# The row of MODEL in ROW, from five samples, each its own process, at WIDTHS (all three if not
# given). Alone (a recording or the
# release check), one warm-up and five samples of this build: what is kept is of the kind it is
# compared with. With a reference, main's row in MAIN too: the builds take turns (main,
# candidate, candidate, main, ...), so that neither median comes from the earlier places: one
# after the other, the second build lost about 2% against itself on the RTX A4000 (5 December
# 2026). Each build is warmed up once, before the first sample; its start-up cache is put back
# before each of its samples.
measure() (
  local model=$1 row=$2 main=${3:-} widths=${4:-1,2,4}
  rm -f "$work"/sample.* "$work"/card.*
  if [[ -z $reference ]]; then
    warm "$ROOT" "$model" candidate || exit 1
    for i in 1 2 3 4 5; do timed "$ROOT" "$model" "$work/sample.candidate.$i" "$widths" || exit 1; done
  else
    warm "$reference" "$model" main && warm "$ROOT" "$model" candidate || exit 1
    for i in 1 2 3 4 5; do
      order=("$reference" "$ROOT")
      (( i % 2 )) || order=("$ROOT" "$reference")
      for checkout in "${order[@]}"; do
        build=candidate; [[ $checkout != "$reference" ]] || build=main
        restore "$build" && timed "$checkout" "$model" "$work/sample.$build.$i" "$widths" || exit 1
      done
    done
    awk -v mode=bench -v widths="$widths" -v tokens="$tokens" -v model="$model" -v commit=main -v day="$(date +%F)" -f "$rates" "$work"/sample.main.* > "$main" || exit 1
  fi
  # A different calibration can look like a regression. Keep the rates
  # and their verdict, and show the affected runs before their logs go.
  awk -v model="$model" -f "$HERE/plans.awk" "$work"/sample.* || exit 1
  for build in main candidate; do
    compgen -G "$work/card.$build.*" > /dev/null || continue
    echo "$model, the card during the samples of $build: $(card_seen "$work"/card."$build".*)"
  done
  awk -v mode=bench -v widths="$widths" -v tokens="$tokens" -v model="$model" -v commit="$revision" -v day="$(date +%F)" -f "$rates" "$work"/sample.candidate.* > "$row"
)
# Prints ROW against BEFORE, named LABEL, and counts the verdict, except for the model that
# is too small to time.
compare() {
  local before=$1 label=$2 row=$3 result=0 comparison=release
  if [[ -n $reference ]]; then comparison=merge; fi
  awk -v mode=compare -v comparison="$comparison" -v before="$before" -v label="$label" -v loss="$loss" \
    -f "$rates" "$row" || result=$?
  if [[ $model == "$tiny" ]]; then
    # Only its rates are excused. Other weights under its name are still an error.
    if [[ -n $before && $(cut -f7 <<< "$before") != $(cut -f7 "$row") ]]; then status=1; return 0; fi
    echo "$tiny ran. It is too small to time: its rates do not decide."
    return 0
  fi
  case $result in
    0) ;;
    4) [[ $status != 0 ]] || status=4 ;;
    *) status=1 ;;
  esac
}
revision=${COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo export)}
status=0
for model in "${selected[@]}"; do
  previous=$(awk -F '\t' -v m="$model" '$1==m' "$work/current")
  if (( record )); then previous=""
  elif [[ -z $previous && -z $reference ]]; then echo "$model: nothing kept for $card in $kept"; status=1; continue; fi
  if [[ -z $reference ]]; then
    measure "$model" "$work/row" || { status=1; continue; }
    compare "$previous" kept "$work/row"
    cat "$work/row" >> "$work/rows"
    continue
  fi
  echo "Measuring main ($reference) and the candidate ($revision) in turn on $card"
  measure "$model" "$work/row" "$work/main" || exit 1
  if [[ -n $previous ]]; then compare "$previous" kept "$work/row"
  else echo "$model: no current figure kept for $card, compared with main only (against.sh --record keeps one)"; fi
  compare "$(cat "$work/main")" main "$work/row"
done
# In a merge the smallest model has to answer on the candidate, where it is installed.
if [[ -n $reference ]] && has "$tiny"; then
  if (cd "$ROOT" && SCALLAMA_AOT=warm bin/scallama bench --backend cuda --model "$tiny" --requests 1) > "$work/bench" 2>&1; then
    echo "$tiny runs on the candidate (not timed)"
  else
    tail -5 "$work/bench"; echo "$tiny: the bench did not run on the candidate"; status=1
  fi
fi
if [[ $record == 1 && $status == 0 ]]; then
  mkdir -p "$(dirname "$kept")"
  pending=$(mktemp "$kept.XXXXXXXX")
  inputs=("$work/rows")
  [[ ! -f $kept ]] || inputs+=("$kept")
  awk -F '\t' 'NR==FNR {seen[$1]=1; print; next} !($1 in seen)' "${inputs[@]}" > "$pending"
  mv "$pending" "$kept"
  echo "kept in $kept"
fi
exit "$status"
