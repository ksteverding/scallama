#!/bin/bash
# suite.sh SUITE : runs one test suite (scallama.BackendSuite, scallama.cuda.RowSharingSuite, ...)
# and says how it went and how little memory was available meanwhile.
#
# One suite at a time: the larger ones load models, and on a host with little memory two
# heavy things at once have taken the machine down. It does not start with less than
# MIN_FREE_MB available (16000) and stops the suite below STOP_BELOW_MB (8000). Its exit
# status is the suite's (not zero where a test failed or the suite was stopped).
if [ -z "${1:-}" ]; then
  echo "usage: ${0##*/} SUITE" >&2
  exit 2
fi
. "$(dirname "$0")/common.sh"
before=$(available); low=$before
if [ "$before" -lt "${MIN_FREE_MB:-16000}" ]; then echo "$1: only $before MB available, not starting"; exit 1; fi
# sbt runs here in this process, not as a client of a build server another command may have
# left (which would fork the test JVM outside this script), and in a process group of its
# own: stopped from outside (a timeout) or for memory, the script takes the build tool and the
# test's engine with it, and only those.
pid=
trap '[ -n "$pid" ] && stop_group "$pid"; exit 1' TERM INT
setsid sbt --server -Dsbt.server.autostart=false -batch "testOnly $1" > "$SCRATCH/suite.log" 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  a=$(available); [ "$a" -lt "$low" ] && low=$a
  if [ "$a" -lt "${STOP_BELOW_MB:-8000}" ]; then echo "$1: available memory fell to $a MB, stopping"; stop_group "$pid"; stopped=1; break; fi
  sleep 1
done
wait $pid 2>/dev/null; status=$?
grep -E '==> X|Passed:|Failed:|^\[error\]' "$SCRATCH/suite.log" | head -8
echo "$1: memory available before $before MB, lowest $low MB, after $(available) MB; GPU $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader | head -1); the log is $SCRATCH/suite.log"
# The script ends as the suite did: a failed or stopped suite is not a zero.
[ -z "${stopped:-}" ] && exit "$status" || exit 1
