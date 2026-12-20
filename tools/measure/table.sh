#!/bin/bash
# table.sh [MODEL:CONTEXT ...] : `bench` with up to 32 requests together, the rows of the
# table of concurrent requests in docs/performance.md (qwen3:0.6b with a context of 2,048
# and qwen3:14b with 512 if nothing is named). The whole output of each is kept in the
# scratch directory: it begins with what the engine chose on this device.
#
# SETTINGS as in together.sh.
. "$(dirname "$0")/common.sh"
for pair in ${@:-qwen3:0.6b:2048 qwen3:14b:512}; do
  m=${pair%:*}; ctx=${pair##*:}
  for setting in ${SETTINGS:-auto}; do
    cool || exit 1
    out="$SCRATCH/bench_$(echo "$m" | tr ':.' '__')_$(echo "$setting" | tr '=' '_').txt"
    ( [ "$setting" = auto ] || export "$setting"; SCALLAMA_AOT=0 bin/scallama bench --model "$m" --parallel "${PARALLEL:-32}" --context "$ctx" > "$out" 2>&1 ) || { status=$?; tail -5 "$out" >&2; exit "$status"; }
    echo "$m $setting: $(figures < "$out")"
  done
done
