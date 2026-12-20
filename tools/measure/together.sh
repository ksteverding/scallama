#!/bin/bash
# together.sh MODEL CONTEXT TOKENS N... : N requests at once against a server of this
# engine, for every N given, the card cooled before each run.
#
# SETTINGS names environments to compare, one run each: "auto" changes nothing, anything
# else is VARIABLE=value for the server, e.g.
#   SETTINGS="auto SCALLAMA_ROW_TILES=9" together.sh qwen3:14b 512 200 4 8
# (That is how a preset is tested where the measurement at load misleads: the same number
# of requests at work, forced each way.)
. "$(dirname "$0")/common.sh"
m=$1; ctx=$2; tokens=$3; shift 3
port=${PORT:-18181}
for n in "$@"; do
  for setting in ${SETTINGS:-auto}; do
    cool || exit 1
    ( [ "$setting" = auto ] || export "$setting"; SCALLAMA_AOT=0 bin/scallama serve --model "$m" --context "$ctx" --parallel "$n" --port "$port" > "$SCRATCH/together.log" 2>&1 & )
    wait_ready "$port" "${START_TIMEOUT:-180}"
    python3 "$HERE/together.py" "$port" "$n" 40 >/dev/null 2>&1
    grep '^Dense two-request check:' "$SCRATCH/together.log" || true
    echo "$m $setting: $(python3 "$HERE/together.py" "$port" "$n" "$tokens")"
    stop_engines
  done
done
