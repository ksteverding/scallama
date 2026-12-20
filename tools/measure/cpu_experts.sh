#!/usr/bin/env bash
# Each timed cell runs in a fresh JVM. Prepared weights are written once for this sweep.
set -euo pipefail
usage='cpu_experts.sh [--avx2|--native] [--file|--anonymous] [--float|--q8|--q8-32|--packed|--packed32|--packed-read|--ggml|--read] MODEL [THREADS...]'
case $(uname -m) in
  x86_64|amd64) isas=(avx2 native) ;;
  *) isas=(native) ;;
esac
mapping=--file
products=(--float --q8 --q8-32 --packed --packed32 --read --packed-read)
if [[ -n ${SCALLAMA_GGML_CPU:-} ]]; then products+=(--ggml); fi
while [[ ${1:-} == --* ]]; do
  case $1 in
    --avx2|--native) isas=("${1#--}") ;;
    --file|--anonymous) mapping=$1 ;;
    --float|--q8|--q8-32|--packed|--packed32|--packed-read|--ggml|--read) products=("$1") ;;
    --help) echo "$usage"; exit ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
  shift
done
if (( $# == 0 )); then echo "$usage" >&2; exit 2; fi
model=$1
if [[ -f $model ]]; then model=$(realpath -- "$model"); fi
shift
counts=("$@")
if (( ${#counts[@]} == 0 )); then counts=(1 2 4 8 12); fi
for count in "${counts[@]}"; do
  [[ $count =~ ^[1-9][0-9]*$ ]] || { echo "invalid worker count $count" >&2; exit 2; }
done
library=${SCALLAMA_GGML_CPU:-}
if [[ -n $library ]]; then library=$(realpath -e -- "$library"); fi
native_library=${SCALLAMA_GGML_CPU_NATIVE:-$library}
if [[ -n $native_library ]]; then native_library=$(realpath -e -- "$native_library"); fi
if [[ ${products[*]} == *--ggml* && -z $library ]]; then
  echo 'set SCALLAMA_GGML_CPU to an installed CPU benchmark library' >&2; exit 2
fi
if [[ -z $library ]]; then echo 'ggml yardstick skipped (SCALLAMA_GGML_CPU unset)'; fi
cd "$(dirname "$0")/../.."
sbt --server -Dsbt.server.autostart=false -batch cpuExpertClasspath
classpath=$(cat target/cpu-expert-classpath)
jvm=(java --add-modules=jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx6g -XX:+UseParallelGC -cp "$classpath")
bench=scallama.cpu.CpuExpertBench
scratch=$(mktemp -d "${TMPDIR:-/tmp}/scallama-cpu-experts.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
if [[ ${products[*]} == *--packed* && $mapping == --file ]]; then
  export SCALLAMA_BENCH_PACKED="$scratch/weights"
  touch "$SCALLAMA_BENCH_PACKED"
  prepare_flags=()
  if [[ ${isas[0]} == avx2 ]]; then prepare_flags=(-XX:UseAVX=2); fi
  "${jvm[@]}" "${prepare_flags[@]}" "$bench" --file --prepare "$model"
fi
printf '%-8s %-14s %7s %4s %12s %12s\n' ISA product workers run cold_GB/s hot_GB/s > "$scratch/rates"
for isa in "${isas[@]}"; do
  flags=()
  export SCALLAMA_GGML_CPU=$native_library
  if [[ $isa == avx2 ]]; then flags=(-XX:UseAVX=2); export SCALLAMA_GGML_CPU=$library; fi
  echo "row profile isa=$isa"
  "${jvm[@]}" "${flags[@]}" scallama.cpu.ExpertRowProfile --rows "$model" "${products[@]}"
  for n in "${counts[@]}"; do
    runs=1
    if (( n == 8 )); then runs=3; fi
    for ((rep=1; rep<=runs; rep++)); do
      for product in "${products[@]}"; do
        echo "isa=$isa product=${product#--} workers=$n run=$rep library=${SCALLAMA_GGML_CPU:-unset}"
        "${jvm[@]}" "${flags[@]}" "$bench" "$mapping" "$product" "$model" "$n" | tee "$scratch/cell"
        awk -v isa="$isa" -v product="${product#--}" -v n="$n" -v run="$rep" '
          $2 == n && $3 == "cold" { cold = $5 }
          $2 == n && $3 == "hot" && cold != "" {
            printf "%-8s %-14s %7d %4d %12s %12s\n", isa, product, n, run, cold, $5
          }
        ' "$scratch/cell" >> "$scratch/rates"
      done
    done
  done
done
cat "$scratch/rates"
