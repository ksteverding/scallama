#!/usr/bin/env bash
# Compare only the short singleton product planner. An optional second argument selects
# a supported attention override; portable is available on every CUDA target.
set -euo pipefail
source "$(dirname "$0")/common.sh"
model=${1:-all-minilm}
attention=${2:-portable}
study=${3:-latency}
case $study in latency|counts) ;; *) echo "usage: $0 MODEL ATTENTION [latency|counts]" >&2; exit 2 ;; esac
base=${SCALLAMA_SCRATCH:-"$ROOT/target/encoder-routes/routes-${model//:/-}-$attention-${SCALLAMA_ENCODER_COSTS:-round6}-$study"}
mkdir -p "$base"
out=$(mktemp -d "$base/run.XXXXXXXX")
echo "Samples and server logs: $out"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
nvidia-smi -i 0 --query-gpu=name,uuid,memory.total,compute_cap,driver_version --format=csv >"$out/device.csv"
unset SCALLAMA_PRODUCTS SCALLAMA_PROFILE SCALLAMA_ENCODER_TIMING
if [[ $attention == auto ]]; then unset SCALLAMA_ENCODER_ATTENTION
else export SCALLAMA_ENCODER_ATTENTION=$attention; fi
export SCALLAMA_AOT=0 SCALLAMA_ENCODER_COSTS="${SCALLAMA_ENCODER_COSTS:-round6}"
wait_card_idle
rebuild "$model"
pid=
stop_server() {
  if [[ -n $pid ]]; then
    stop_group "$pid"
    wait "$pid" || true
    pid=
  fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# The untimed seed process prevents a fresh cache on the first measured leg from
# changing calibration, pinning or compilation conditions for the comparison.
modes=(calibrated calibrated passes passes calibrated)
if [[ $study == counts ]]; then
  modes=(calibrated passes)
  export SCALLAMA_ENCODER_TIMING=1
fi
for i in "${!modes[@]}"; do
  mode=${modes[i]}
  wait_card_idle
  cool
  prefix="$out/$i-$mode"
  nvidia-smi -i 0 --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv >"$prefix.start-device"
  setsid env SCALLAMA_ENCODER_PLAN="$mode" bin/scallama serve --backend cuda --model "$model" \
    --context 512 --port 0 >"$prefix.log" 2>&1 &
  pid=$!
  url=
  for ((attempt=0; attempt<600; attempt++)); do
    kill -0 "$pid" || break
    url=$(sed -nE 's|^serving .* at (http://[^ ]+)/v1$|\1|p' "$prefix.log" | tail -1)
    [[ -z $url ]] || break
    sleep 1
  done
  [[ -n $url ]] || { tail -30 "$prefix.log" >&2; exit 1; }
  calibration=$(grep '^encoder calibration costs=' "$prefix.log" | tail -1 || true)
  [[ -n $calibration ]] || { echo "No completed encoder calibration in $prefix.log" >&2; exit 1; }
  if [[ $i == 0 ]]; then basis=$calibration
  elif [[ $calibration != "$basis" ]]; then
    echo "Calibration or pinning changed: $basis -> $calibration" >&2
    exit 1
  fi
  PYTHONPATH="$HERE" python3 - "$model" "$url" "$prefix" "$i" "$study" <<'PY'
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from time import monotonic
import embed_bench as b
model, url, prefix, index, study = sys.argv[1:]
args = SimpleNamespace(engine="scallama", model=model)
with b.connection(url) as request:
    def one(i):
        return b.embed(args, request, b.inputs("short", 1, i))
    warm = []
    start = monotonic()
    settle = 0 if study == "counts" else float(os.getenv("EMBED_SETTLE_SECONDS", "120"))
    while len(warm) < 500 or monotonic() - start < settle:
        warm.append(one(len(warm)))
    if not b.card(args, request):
        raise SystemExit("encoder did not stay on CUDA")
    if study == "counts":
        log = Path(prefix + ".log")
        for count in (1, 16, 128):
            texts = b.inputs("short", count, 1)
            b.embed(args, request, texts)
            offset = log.stat().st_size
            b.embed(args, request, texts)
            with log.open("rb") as stream:
                stream.seek(offset)
                Path(f"{prefix}-x{count}.txt").write_bytes(stream.read())
        if not b.card(args, request):
            raise SystemExit("encoder fell back during launch counts")
        sys.exit(0)
    log = Path(prefix + ".log")
    offset = log.stat().st_size
    samples = [one(i) for i in range(500)]
    with log.open("rb") as stream:
        stream.seek(offset)
        if b"encoder complete passes:" in stream.read():
            raise SystemExit("a route settled during the timed samples; raise EMBED_SETTLE_SECONDS")
    if not b.card(args, request):
        raise SystemExit("encoder fell back during measurement")
    Path(prefix + ".json").write_text(json.dumps(dict(warmup=warm, samples=samples)))
    print(f"{prefix}: {'seed' if index == '0' else 'timed'}, median {b.latency(samples):.3f} ms, "
          f"halves {b.latency(samples[:250]):.3f}/{b.latency(samples[250:]):.3f} ms", flush=True)
PY
  nvidia-smi -i 0 --query-gpu=temperature.gpu,power.draw,clocks.sm --format=csv >"$prefix.device"
  stop_server
done
if [[ $study == latency ]]; then
  PYTHONPATH="$HERE" python3 - "$out" <<'PY' | tee "$out/comparison.txt"
import json, sys
from pathlib import Path
from embed_bench import latency

def median_ms(leg):
    return latency(json.loads((Path(sys.argv[1]) / f"{leg}.json").read_text())["samples"])

for calibrated, passes in (("1-calibrated", "2-passes"), ("4-calibrated", "3-passes")):
    old, new = median_ms(calibrated), median_ms(passes)
    print(f"{calibrated} / {passes}: {old:.3f} / {new:.3f} ms, change {new-old:+.3f} ms ({100*(new/old-1):+.1f}%)")
PY
fi
