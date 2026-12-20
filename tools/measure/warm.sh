#!/bin/bash
# warm.sh MODEL CONTEXT N... : N requests at once against a server of this engine, for
# every N given, on a card that is warm from work.
#
# together.sh cools the card before each run and measures a few seconds; a card that has
# worked for minutes is at its target temperature and slowed for heat as well as for its
# power limit, and ranks the choices differently (on the A4000 by up to a quarter with
# three requests, docs/performance.md "Tried at work"). This is how what `scallama tune`
# chose is held against the alternatives as a user has them in sustained work: nothing is
# cooled, each fresh server is warmed with WARM tokens a request and then measured with 200,
# and the card's temperature when the 200 began and when they ended is printed with every
# figure. The first figures, taken while the card is still heating, are high for that.
#
# SETTINGS names environments to compare in turn ("auto" changes nothing, anything else is
# VARIABLE=value for the server), ROUNDS how often the whole turn is made (2), WARM the
# tokens a request is warmed with (700), in requests of 700 at most so that they fit in a
# context of 1,024: a small model makes 700 in a few seconds, which does not warm a card.
# TIMES (1) measures that often in the same server and prints the median with every
# figure: on qwen3:0.6b 200 tokens take under a second, and one figure in four or five
# drops by 10 to 20% for a reason of the host, which a single figure cannot tell from a
# difference of the settings. E.g.
#   SETTINGS="auto SCALLAMA_POWER_LIMIT=throttled SCALLAMA_POWER_LIMIT=free" warm.sh qwen3:14b 1024 3 2 4 8
. "$(dirname "$0")/common.sh"
m=$1; ctx=$2; shift 2
port=${PORT:-18183}
temperature() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | head -1; }
for n in "$@"; do
  for round in $(seq 1 "${ROUNDS:-2}"); do
    for setting in ${SETTINGS:-auto}; do
      ( [ "$setting" = auto ] || export "$setting"; SCALLAMA_AOT=0 bin/scallama serve --model "$m" --context "$ctx" --parallel "$n" --port "$port" > "$SCRATCH/warm.log" 2>&1 & )
      wait_ready "$port"
      for ((left = ${WARM:-700}; left > 0; left -= 700)); do
        python3 "$HERE/together.py" "$port" "$n" $((left < 700 ? left : 700)) >/dev/null 2>&1
      done
      began=$(temperature)
      if [ "${TIMES:-1}" -le 1 ]; then figure=$(python3 "$HERE/together.py" "$port" "$n" 200)
      else
        each=$(for _ in $(seq 1 "$TIMES"); do python3 "$HERE/together.py" "$port" "$n" 200 | awk '{print $3}'; done)
        figure="$n together: median $(sort -n <<<"$each" | awk '{a[NR] = $1} END {print a[int((NR + 1) / 2)]}') of $(tr '\n' ' ' <<<"$each")tokens/s total"
      fi
      echo "$m $setting, round $round: $figure, $began to $(temperature) °C"
      stop_engines
    done
  done
done
