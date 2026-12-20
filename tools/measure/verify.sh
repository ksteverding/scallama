#!/usr/bin/env bash
# Is the output right on this card for this model? Writes a verdict as JSON.
#   tools/measure/verify.sh MODEL [OUT.json]
# Needs only the repository, a built jar, the model and python3 (standard library). See verify.py.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -ge 1 ] || { echo "usage: $0 MODEL [OUT.json]" >&2; exit 2; }
exec python3 -I "$HERE/verify.py" "$@"
