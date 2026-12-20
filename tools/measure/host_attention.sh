#!/usr/bin/env bash
# Run under tools/agent/measure.sh for exclusive use of the measurement host.
set -euo pipefail
cd "$(dirname "$0")/../.."
module=(--add-modules=jdk.incubator.vector)
if [[ ${1:-} == --counted ]]; then
  module=()
  shift
fi
sbt --server -Dsbt.server.autostart=false -batch cpuExpertClasspath
exec java "${module[@]}" --enable-native-access=ALL-UNNAMED -Xmx4g -XX:+UseParallelGC \
  -cp "$(cat target/cpu-expert-classpath)" scallama.backend.HostAttentionBench "$@"
