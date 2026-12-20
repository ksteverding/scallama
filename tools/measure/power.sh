#!/bin/bash
# power.sh MODEL [PARALLEL [CONTEXT]] ... : `bench` with up to PARALLEL requests together
# (8) in a context of CONTEXT (512), and what the card did meanwhile: what it drew, its
# clock, and for how long its power limit throttled the clock. Several models are given as
# MODEL:PARALLEL:CONTEXT each.
#
# That is the first question about a new card (docs/tuning.md, "What a new device needs"):
# one that is throttled by its limit at work lowers its clock for what draws more, and a burst
# at load then ranks the shapes of a kernel differently from work; one that is not does as
# the burst says.
#
# The samples that had "SW power cap" among the clock's reasons say it, as the engine reads
# it (cuda/PowerLimit.scala); the driver's count of time throttled is printed beside them where
# it has one, since on a Tesla T4 it stood still and elsewhere it moved late.
. "$(dirname "$0")/common.sh"
query() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null | head -1; }
throttled() { query clocks_event_reasons_counters.sw_power_cap | tr -dc '0-9'; }
flag=clocks_throttle_reasons.sw_power_cap
[ $# -gt 1 ] && [[ "$2" != *:* ]] && set -- "$1:${2:-8}:${3:-512}"
for spec in "$@"; do
  IFS=: read -r name tag par ctx <<<"$spec"
  # A model's name has a colon of its own: qwen3:14b:8:512, or qwen3:14b alone.
  if [ -z "$par" ]; then m=$name${tag:+:$tag}; par=8; ctx=512; else m=$name:$tag; fi
  out="$SCRATCH/power_$(echo "$m" | tr ':.' '__').txt"
  cool || exit 1
  before=$(throttled)
  while :; do query "power.draw.instant,clocks.gr,utilization.gpu,$flag"; sleep 0.25; done > "$SCRATCH/power.samples" &
  sampler=$!
  began=$(date +%s)
  status=0
  SCALLAMA_AOT=0 bin/scallama bench --model "$m" --parallel "$par" --context "${ctx:-512}" > "$out" 2>&1 || status=$?
  took=$(( $(date +%s) - began ))
  kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
  if (( status )); then tail -5 "$out" >&2; exit "$status"; fi
  after=$(throttled)
  awk -F', ' -v m="$m" -v took="$took" -v ms="$([ -n "$before" ] && [ -n "$after" ] && echo $(( (after - before) / 1000 )))" '
    NR == 1 { first = $0 }
    $3 > 80 { n++; p += $1; if ($1 > most) most = $1; if (low == "" || $2 < low) low = $2; if ($2 > high) high = $2; if ($4 == "Active") capped++ }
    END {
      if (!NR) { print m ": nvidia-smi gave no sample (does this driver know power.draw.instant?)"; exit 1 }
      if (!n) { print m ": no busy sample among " NR "; the first reads: " first; exit 1 }
      printf "%s: busy in %d samples of %d s; drew %.0f W on average, %.0f W at most; clock %d to %d MHz; ", m, n, took, p / n, most, low, high
      printf "throttled by its power limit (\"SW power cap\" among the clock'\''s reasons) in %d of the samples", capped
      if (ms != "") printf "; %d ms by the driver'\''s count, which can stand still or lag\n", ms
      else printf "\n"
    }' "$SCRATCH/power.samples" || exit 1
  echo "  $(figures < "$out")"
done
echo "the limit is $(query enforced.power.limit) W; the whole output of each bench is in $SCRATCH"
