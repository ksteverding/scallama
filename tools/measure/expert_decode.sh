#!/usr/bin/env bash
# expert_decode.sh [MODEL [TOKENS]] on an idle card. REQUESTS sets the length of both series.
set -euo pipefail
source "$(dirname "$0")/common.sh"
model=${1:-qwen3:235b}
tokens=${2:-${TOKENS:-300}}
context=${CONTEXT:-8192}
port=${OLLAMA_PORT:-11434}
fresh=${REQUESTS:-2}
restart=${REQUESTS:-1}
[[ $fresh =~ ^[1-9][0-9]*$ ]] || { echo "Need a positive integer REQUESTS" >&2; exit 2; }
[[ $tokens =~ ^[1-9][0-9]*$ && $context =~ ^[1-9][0-9]*$ && $tokens -lt $context ]] ||
  { echo "Need positive TOKENS smaller than CONTEXT" >&2; exit 2; }
result=$(mktemp -d "$SCRATCH/expert-decode.XXXXXXXX")
echo "Model $model, context $context, $tokens tokens, temperature 0, logs and isolated caches in $result"
ollama=false
if curl -fsS --max-time 5 "http://localhost:$port/api/version" >/dev/null 2>&1; then
  # Other live models affect placement. Leave active workloads under the caller's control.
  curl -fsS "http://localhost:$port/api/ps" | python3 -c '
import json, sys
models = json.load(sys.stdin)["models"]
if models: sys.exit("Unload Ollama models before measuring: " + ", ".join(m["name"] for m in models))'
  ollama=true
fi
rebuild "$model"
pid=
stop() {
  if [[ -n $pid ]]; then
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" || [[ $? == 143 ]]
    pid=
  fi
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run() {
  local way=$1 phase=$2 log="$result/$1-$2.log" base
  local -a policy=(-u SCALLAMA_EXPERTS)
  if [[ $way == upload ]]; then policy=(SCALLAMA_EXPERTS=upload); fi
  cool
  env "${policy[@]}" SCALLAMA_AOT=0 SCALLAMA_CACHE_DIR="$result/$way" \
    bin/scallama serve --model "$model" --context "$context" --parallel 1 --port 0 >"$log" 2>&1 &
  pid=$!
  # The URL is printed after load. A health probe or request must belong to this process.
  local until=$((SECONDS + ${START_TIMEOUT:-1800}))
  until base=$(sed -n 's/^serving .* at \(http:.*\)\/v1$/\1/p' "$log") && [[ -n $base ]]; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= until )); then tail -20 "$log" >&2; exit 1; fi
    sleep 1
  done
  if [[ $way == auto ]]; then
    grep -E '^experts: .* of .* on the card' "$log" || { echo "Expected partial expert placement. See $log" >&2; exit 1; }
  fi
  local requests=$fresh
  if [[ $phase == restart ]]; then requests=$restart; fi
  python3 - "$base" "$way" "$phase" "$HERE/prompts/short.txt" "$tokens" "$result" "$requests" <<'PY'
import json, pathlib, sys, urllib.request
base, way, phase, prompt, limit, directory, requests = sys.argv[1:]
text = pathlib.Path(prompt).read_text()
previous = {}
for i in range(1, int(requests) + 1):
    label = phase if i == 1 else ("second" if phase == "fresh" and i == 2 else f"{phase}-{i}")
    body = {"prompt": text, "temperature": 0, "max_tokens": int(limit)}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as response:
        reply = json.load(response)
    with urllib.request.urlopen(base + "/stats", timeout=30) as response:
        stats = json.load(response)
    pathlib.Path(directory, f"{way}-{label}.json").write_text(json.dumps({"completion": reply, "stats": stats}))
    count, timing = reply["usage"]["completion_tokens"], reply["timings"]
    if count != int(limit):
        sys.exit(f"{way} {label} ended after {count}/{limit} tokens; choose a shorter common length")
    uses = stats.get("expert_cache") or {}
    def delta(key):
        return int(uses.get(key, 0) - previous.get(key, 0))
    decode = delta("decode_uses")
    hits = (f", decode resident {delta('decode_resident_uses')}/{decode}, admitted {delta('admitted')}, "
            f"CPU uses {delta('cpu_uses')}, promotions {delta('promoted_bytes')} B") if decode else ""
    previous = uses
    print(f"{way:6} {label:7} {count} tokens, {timing['tokens_per_second']:.1f} tokens/s, prompt {timing['prompt_ms']:.0f} ms{hits}", flush=True)
PY
  stop
}

for way in upload auto; do run "$way" fresh; done
for way in upload auto; do run "$way" restart; done
if $ollama; then
  cool
  python3 "$HERE/ollama.py" expert "$model" "$HERE/prompts/short.txt" "$tokens" "$port" "$context" | tee "$result/ollama.log"
else
  echo "Ollama unavailable on port $port"
fi
