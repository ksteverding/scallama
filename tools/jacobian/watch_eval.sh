#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF' >&2
usage: tools/jacobian/watch_eval.sh MODEL LENS_GGUF [OUT_JSON] [--backend auto|cuda|cpu]

Runs the watch-word calibration, Chinese-word matrix check, first-trial verification,
and Step 3 directional probe measurement in one command.

  MODEL      model name in the local store (e.g. qwen3.5:4b) or path to a GGUF file
  LENS_GGUF  converted Jacobian or J++ lens GGUF file (from tools/jacobian/convert.py)
  OUT_JSON   output path for structured JSON results (default: target/watch-eval.json)
  --backend  auto (default), cuda or cpu
EOF
  exit 2
}

if [[ $# -eq 0 ]] || [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  usage
fi

backend="auto"
positional=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      [[ $# -ge 2 ]] || usage
      backend="$2"
      shift 2
      ;;
    --backend=*)
      backend="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      positional+=("$1")
      shift
      ;;
  esac
done

[[ ${#positional[@]} -ge 2 && ${#positional[@]} -le 3 ]] || usage
model="${positional[0]}"
lens="${positional[1]}"
out="${positional[2]:-target/watch-eval.json}"

case "$backend" in
  auto|cuda|cpu) ;;
  *) echo "error: --backend must be auto, cuda or cpu (got '$backend')" >&2; exit 2 ;;
esac

if [[ ! -f "$lens" ]]; then
  echo "error: lens file not found: $lens" >&2
  exit 2
fi

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

exec sbt -J-Xmx6g -batch "Test/runMain scallama.model.WatchWordExperiment $backend $model $lens $out"
