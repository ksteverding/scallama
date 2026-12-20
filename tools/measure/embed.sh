#!/usr/bin/env bash
# embed.sh: one table of warm-model, end-to-end embedding rates for both engines.
# Ollama must be listening locally with all four tags installed. One connection per cell.
# Warm-up/timed counts for 1, 16 and 128 sentences are 256/40, 5/12 and 2/3.
# Each short singleton length gets all 256 warm-ups so timing starts after route trials.
# EMBED_WARMUP and EMBED_RUNS can raise those minima. stdout is the finished table.
# --diagnose runs warm single sentences and the 5,792-row Mixedbread workload twice,
# first with request step timings, then with synchronous per-pass CUDA profiles.
# --attention compares the engine's choice with each forced attention route and block size.
set -euo pipefail
. "$(dirname "$0")/common.sh"
case ${1:-} in
  "") modes=(scallama ollama) ;;
  --diagnose) modes=(steps profile) ;;
  --attention) modes=(auto portable grouped grouped-{1,2,4,8}) ;;
  *) echo "usage: ${0##*/} [--diagnose|--attention]" >&2; exit 2 ;;
esac
python3 "$HERE/embed_bench.py" check-host "${OLLAMA_HOST:-http://localhost:11434}"
out=$(mktemp -d "$SCRATCH/embed.XXXXXXXX")
models=(all-minilm mxbai-embed-large bge-m3 nomic-embed-text)
pid=
ollama_model=
unload() {
  local active
  active=$(ollama ps) || return 1
  while read -r name; do
    [[ -z $name ]] || ollama stop "$name" >&2 || return 1
  done < <(awk 'NR > 1 {print $1}' <<<"$active")
}
stop_server() {
  if [[ -n $pid ]]; then
    stop_group "$pid"
    wait "$pid" 2>/dev/null || true
    pid=
  fi
}
cleanup() {
  stop_server
  if [[ -n $ollama_model ]]; then ollama stop "$ollama_model" >&2; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
stop_engines >&2
unload
wait_card_idle >&2
rebuild all-minilm
measured_uuid=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv -i 0 >&2
ollama --version >&2
echo "Logs, warm-up samples and timed requests are in $out" >&2
for model in "${models[@]}"; do
  for mode in "${modes[@]}"; do
    wait_card_idle >&2
    if [[ $mode != ollama ]]; then
      engine=scallama
      options=()
      log="$out/$model.log"
      if [[ ${1:-} == --attention ]]; then
        way=$mode
        [[ $way != auto ]] || way=
        options=("SCALLAMA_ENCODER_ATTENTION=$way" SCALLAMA_ENCODER_TIMING=0 SCALLAMA_PROFILE=0)
        log="$out/$model-$mode.log"
      elif [[ $mode != scallama ]]; then
        log="$out/$model-$mode.log"
        if [[ $mode == profile ]]; then options=(SCALLAMA_PROFILE=1 SCALLAMA_ENCODER_TIMING=0)
        else options=(SCALLAMA_PROFILE=0 SCALLAMA_ENCODER_TIMING=1); fi
      fi
      : >"$log"
      setsid env CUDA_VISIBLE_DEVICES="$measured_uuid" "${options[@]}" bin/scallama serve --model "$model" --context 512 --port 0 >>"$log" 2>&1 &
      pid=$!
      url=
      for ((i=0; i<600; i++)); do
        kill -0 "$pid" 2>/dev/null || break
        url=$(sed -nE 's|^serving .* at (http://[^ ]+)/v1$|\1|p' "$log" | tail -1)
        [[ -z $url ]] || break
        sleep 1
      done
      [[ -n $url ]] || { tail -20 "$log" >&2; exit 1; }
    else
      engine=ollama
      ollama_model="$model"
      url=${OLLAMA_HOST:-http://localhost:11434}
      [[ $url == *://* ]] || url="http://$url"
    fi
    if [[ $mode == steps || $mode == profile ]]; then
      timings=()
      if [[ $mode == steps ]]; then timings=(--step-log "$log"); fi
      python3 "$HERE/embed_bench.py" diagnose "$model" "$url" "$out/$model-$mode.json" "${timings[@]}"
    else
      python3 "$HERE/embed_bench.py" measure "$engine" "$model" "$url" "$out/$mode-$model.json"
    fi
    stop_server
    if [[ $engine == ollama ]]; then ollama stop "$ollama_model" >&2; ollama_model=; fi
    wait_card_idle >&2
  done
done
if [[ ${1:-} == --diagnose ]]; then
  echo "Request timings and per-pass CUDA profiles: $out"
elif [[ ${1:-} == --attention ]]; then
  python3 "$HERE/embed_bench.py" attention "$out" "${modes[@]}"
else
  python3 "$HERE/embed_bench.py" table "$out"
fi
