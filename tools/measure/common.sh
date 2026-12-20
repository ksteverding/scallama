# Sourced by the scripts beside it: where the repository and a scratch directory are, and
# what every measurement does before and after a run.
#
# stop_engines ends only the engines this checkout started: a Java process whose main class is
# scallama.Main and whose working directory is this checkout or a directory below it. A server
# of another session or of another checkout is left running, even when its arguments contain
# "scallama".
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERE="$ROOT/tools/measure"
SCRATCH="${SCALLAMA_SCRATCH:-${TMPDIR:-/tmp}/scallama-measure}"
mkdir -p "$SCRATCH"
cd "$ROOT" || exit 1

# Waits until the card is at COOL_TO degrees or below (60 if not set), ten minutes at most.
# At work a card slows with heat and with its power limit, so runs that are compared begin
# from the same temperature.
cool() {
  local t device=()
  [[ $# == 0 ]] || device=(-i "$1")
  for _ in $(seq 1 120); do
    t=$(nvidia-smi "${device[@]}" --query-gpu=temperature.gpu --format=csv,noheader | head -1)
    [ "$t" -le "${COOL_TO:-60}" ] && return 0
    sleep 5
  done
  echo "card did not cool to ${COOL_TO:-60} degrees" >&2
  return 1
}

# Samples the card every two seconds into FILE until killed: clock, degrees, watts drawn and
# allowed, and the driver's reasons for a lower clock.
card_watch() {
  local file=$1 device=(); shift
  [[ $# == 0 ]] || device=(-i "$1")
  exec nvidia-smi "${device[@]}" --query-gpu=clocks.gr,temperature.gpu,power.draw,power.limit,clocks_throttle_reasons.active \
    --format=csv,noheader,nounits -l 2 > "$file" 2>/dev/null
}

# One line on what card_watch saw in FILES: the hottest and the most watts, and why the clock
# was lowered (the driver's bits: 0x4 a power cap, 0x20 and 0x40 heat).
card_seen() {
  awk -F ', *' '
    function digit(c) { return index("0123456789abcdef", tolower(c)) - 1 }
    function bit(d, b) { return int(d / b) % 2 }
    NF >= 5 { if ($2+0 > hot) hot=$2+0; if ($3+0 > watts) watts=$3+0; limit=$4+0
              low=digit(substr($5, length($5), 1)); high=digit(substr($5, length($5) - 1, 1))
              if (bit(low, 4)) cap++; if (bit(high, 2) || bit(high, 4)) heat++; if (bit(low, 8) || bit(high, 8)) brake++; n++ }
    END { if (!n) { print "not read"; exit }
          why=(cap ? sprintf(", power cap in %d of %d readings", cap, n) : "") (heat ? sprintf(", heat in %d of %d", heat, n) : "") \
              (brake ? sprintf(", hardware slowdown in %d of %d", brake, n) : "")
          printf "up to %d degrees, %.0f W of %.0f W%s\n", hot, watts, limit, why == "" ? ", clock not lowered" : why }' "$@"
}

# Megabytes of memory that are available.
available() { awk '/MemAvailable/ {printf "%d", $2/1024}' /proc/meminfo; }

# Waits until a server answers /health on PORT, for TRIES seconds (180 if not given).
# A start that never answers is not a measurement: continuing would time a server that
# is not there. The engines this checkout started are stopped and the script ends.
wait_ready() {
  local port=$1 tries=${2:-180}
  for _ in $(seq 1 "$tries"); do
    curl -sf "http://127.0.0.1:$port/health" >/dev/null && return 0
    sleep 1
  done
  echo "server on port $port did not answer /health" >&2
  stop_engines
  exit 1
}

# Stops the engines this checkout started, by process: a `pkill -f PATTERN` also matches the
# shell that calls it, and an argument with "scallama" in it can belong to another session's
# server. A process counts only when its main class is scallama.Main and its working directory
# is this checkout, which the scripts here give the servers they start; nothing else is stopped.
stop_engines() {
  local root
  root="$(readlink -f "$ROOT")"
  for p in $(pgrep -u "$EUID" -x java); do
    case "$(readlink -f "/proc/$p/cwd" 2>/dev/null)" in
      "$root" | "$root"/*) ;;
      *) continue ;;
    esac
    tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | grep -qx 'scallama.Main' || continue
    kill "$p"
  done
  sleep 2
}

# Stops the process group GROUP (a command started with setsid, whose pid is the group's):
# TERM, up to ten seconds to end, then KILL. What it started, it takes with it, and nothing
# of other scripts or sessions.
stop_group() {
  kill -TERM -- "-$1" 2>/dev/null || return 0
  for _ in $(seq 1 10); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 1; done
  kill -KILL -- "-$1" 2>/dev/null; true
}

# An engine's compute context must be gone. A desktop's own programs (a terminal, a file
# manager) are compute clients of the card too on some drivers and stay: only what is
# named like an engine counts. Also check used memory because a container's process list
# can hide an engine. Allow the desktop its idle footprint.
wait_card_idle() {
  local deadline=$((SECONDS + ${DENSE_IDLE_TIMEOUT:-30})) clients used
  while true; do
    clients=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader -i 0) || { echo "Cannot verify GPU compute processes" >&2; return 1; }
    clients=$(grep -Ei 'java|ollama|llama|scallama' <<<"$clients" || true)
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) || { echo "Cannot verify GPU memory" >&2; return 1; }
    if [[ -z ${clients//[[:space:]]/} ]] && awk -v max="${DENSE_IDLE_MIB:-1024}" '
      NF != 1 || $1 !~ /^[0-9]+$/ || $1 > max {bad=1} END {exit (!NR || bad)}' <<<"$used"; then
      echo "GPU idle, used MiB: ${used//$'\n'/, }"
      return 0
    fi
    if (( SECONDS >= deadline )); then
      echo "GPU still occupied: compute processes [$clients], used MiB [$used], idle ceiling ${DENSE_IDLE_MIB:-1024} MiB" >&2
      return 1
    fi
    sleep 1
  done
}

# Builds the jar that bin/scallama runs. Tests replace that jar, and nothing here notices a
# change of the sources by itself: build before measuring, and neither build nor test while
# a measurement runs.
# A tree that does not compile ends the script: what ran after it would be the old code.
rebuild() {
  # `version` opens no model: a host without one model still builds.
  if ! bin/scallama --rebuild version >/dev/null 2>&1; then
    echo "rebuild: the build failed, see target/build.log" >&2
    exit 1
  fi
  if grep -q '^\[error\]' target/build.log 2>/dev/null; then echo "rebuild: the build failed, see target/build.log" >&2; exit 1; fi
}

# The figures of a `bench` on one line.
figures() { grep -E "run 3:|requests:" | sed 's/ tokens\/s in total//; s/ tokens\/s//; s/  */ /g' | tr '\n' ';'; }
