#!/bin/bash
# readme.sh : the engine's figures of the tables in the README and at the head of
# docs/performance.md, with the working tree as built: generation after a short and after a
# long prompt, two runs each, and the two rows of concurrent requests.
#
# `bench` goes first because it records the JVM's cache, which a user has. Ollama's side is
# ollama.py, run the same day with this engine's models unloaded.
set -e
. "$(dirname "$0")/common.sh"
gen() { bin/scallama generate --model "$1" --prompt "$(cat "$2")" --max-tokens "${3:-400}" --temp 0 2>&1 >/dev/null | grep -o '[0-9]* tokens (.*tokens/s' | sed 's/ (0 cached)//'; }
bench() {
  local output
  output=$(bin/scallama bench --model "$1" --parallel 32 --context "$2" 2>&1) || {
    status=$?; printf '%s\n' "$output" >&2; return "$status"
  }
  grep -E "run [123]:|requests:" <<< "$output" | sed 's/  */ /g'
}
short="$HERE/prompts/short.txt"; long="$HERE/prompts/long.txt"
cool; echo "== bench qwen3:0.6b"; bench qwen3:0.6b 2048
for m in ${SHORT_MODELS:-qwen3:0.6b llama3.2:1b gemma3:4b qwen3:14b gemma4:12b granite4.2:8b}; do cool; echo "short $m: $(gen "$m" "$short"); $(gen "$m" "$short")"; done
for m in ${LONG_MODELS:-qwen3:0.6b qwen3:14b gemma4:12b}; do cool; echo "after a long prompt $m: $(gen "$m" "$long"); $(gen "$m" "$long")"; done
cool; echo "== bench qwen3:14b, context 512"; bench qwen3:14b 512
nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader
