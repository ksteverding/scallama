#!/bin/bash
# shortfall.sh [MODEL:CONTEXT ...] : how far the engine's own choice is behind the best
# alternative that can be forced, at work, on the card at hand (qwen3:0.6b in a context of
# 2,048 and qwen3:14b in 512 if nothing is named).
#
# For every number of requests in REQUESTS (1 2 4 8 16 32) a server is started once with
# the engine's choice ("auto") and once with every override that bears on so many
# requests, the card cooled before each, and TOKENS (200) are generated for each request
# after a short warming. The overrides: the card taken as throttled by its power limit and
# as not; for up to eight requests the tiles of a few rows from two rows on and never, and
# one and two warps on a weight row; from nine on every way to multiply a batch; and
# every way to compute attention. Name others in SETTINGS_FEW, SETTINGS_MANY, SETTINGS_ALL.
#
# Drafting is on as the model comes with it. DRAFTING=off starts every server with
# --assistant off, so a model that brings a draft decoder answers alone and the comparison is
# not made with speculation on one side.
#
# The last lines are the table: per number of requests the engine's choice, the best of
# the others and which it was, and the shortfall. One of the two settings of the power limit
# is the engine's own choice run a second time, so the difference between that and
# "auto" is what a run scatters by, and a shortfall of that size is none. Every figure is
# kept in the scratch directory (shortfall_MODEL.txt).
. "$(dirname "$0")/common.sh"
port=${PORT:-18182}; tokens=${TOKENS:-200}
all=${SETTINGS_ALL:-SCALLAMA_POWER_LIMIT=throttled SCALLAMA_POWER_LIMIT=free SCALLAMA_ATTENTION=rows SCALLAMA_ATTENTION=products SCALLAMA_ATTENTION=kernel}
few=${SETTINGS_FEW:-SCALLAMA_ROW_TILES=2 SCALLAMA_ROW_TILES=9 SCALLAMA_ROW_WARPS=1 SCALLAMA_ROW_WARPS=2}
many=${SETTINGS_MANY:-SCALLAMA_PRODUCTS=rows SCALLAMA_PRODUCTS=tiles SCALLAMA_PRODUCTS=larger-tiles SCALLAMA_PRODUCTS=half-tiles SCALLAMA_PRODUCTS=float16}
assistant_off=""
if [ "${DRAFTING:-on}" = off ]; then assistant_off="--assistant off"; fi
for pair in ${@:-qwen3:0.6b:2048 qwen3:14b:512}; do
  m=${pair%:*}; ctx=${pair##*:}
  out="$SCRATCH/shortfall_$(echo "$m" | tr ':.' '__').txt"; : > "$out"
  for n in ${REQUESTS:-1 2 4 8 16 32}; do
    if [ "$n" -le 8 ]; then settings="auto $all $few"; else settings="auto $all $many"; fi
    for setting in $settings; do
      cool || exit 1
      ( [ "$setting" = auto ] || export "$setting"; SCALLAMA_AOT=0 bin/scallama serve --model "$m" --context "$ctx" --parallel "$n" --port "$port" $assistant_off > "$SCRATCH/shortfall.log" 2>&1 & )
      wait_ready "$port"
      python3 "$HERE/together.py" "$port" "$n" 40 >/dev/null 2>&1
      made=$(python3 "$HERE/together.py" "$port" "$n" "$tokens" 2>/dev/null | sed 's/.*: \([0-9.]*\) tokens.*/\1/')
      stop_engines
      echo "$n ${setting#SCALLAMA_} ${made:-failed}" | tee -a "$out"
    done
  done
  echo "$m (context $ctx), tokens/s in total: requests, the engine's choice, the best of the others, the shortfall"
  awk '$3 != "failed" { if ($2 == "auto") own[$1] = $3; else if ($3 > best[$1]) { best[$1] = $3; by[$1] = $2 }; if (!($1 in seen)) { seen[$1]; order[++k] = $1 } }
       END { for (i = 1; i <= k; i++) { n = order[i]; r = (best[n] - own[n]) / best[n] * 100; printf "| %s | %s | %s (%s) | %.1f%% |\n", n, own[n], best[n], by[n], (r > 0 ? r : 0) } }' "$out"
  grep failed "$out" | sed 's/^/  did not run: /'
done
