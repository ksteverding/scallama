#!/bin/bash
# profile.sh MODEL PARALLEL CONTEXT COMMAND... : a server with every launch timed
# (SCALLAMA_PROFILE), COMMAND run against it on port 18181, and the time by kernel.
#   profile.sh qwen3:14b 8 512 python3 tools/measure/together.py 18181 8 100
# SERVE_ARGS adds options to the server, e.g. SERVE_ARGS="--kv-cache q8".
# Timed launches wait for each other, so the times are of the kernels, not of a pass: a
# launch that takes 7 µs here has mostly waited.
. "$(dirname "$0")/common.sh"
m=$1; par=$2; ctx=$3; shift 3
( SCALLAMA_PROFILE=1 bin/scallama serve --model "$m" --context "$ctx" --parallel "$par" --port 18181 ${SERVE_ARGS:-} > "$SCRATCH/profile.log" 2>&1 & )
wait_ready 18181
"$@"
stop_engines; sleep 2
grep -E "calls" "$SCRATCH/profile.log" | head -"${TOP:-22}"
