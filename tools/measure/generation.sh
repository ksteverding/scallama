#!/bin/bash
# generation.sh ROUNDS MODEL... : one request, greedy and sampled, with the committed code
# (old) and with the working tree (new) in turn: tokens a second and a checksum of the text.
#
# The working tree is set aside with `git stash -u` for the old runs, so nothing may edit
# or read the sources meanwhile. A fresh process each time, without the JVM's cache
# (`generate` does not record one): a tenth below what a user sees on a small model, the
# same for both sides. The text of old and new differs whenever kernel sources changed
# (what is measured at load is measured anew); whether a change alters the output is shown
# by one build with the change switched on and off.
. "$(dirname "$0")/common.sh"
rounds=$1; shift
prompt="$(cat "${PROMPT_FILE:-$HERE/prompts/short.txt}")"
# A run that fails has no checksum and no rate to show: it ends the script with what it said.
one() {
  local sum rate
  sum=$(set -o pipefail; bin/scallama generate --model "$1" --prompt "$prompt" --max-tokens "${TOKENS:-400}" "${@:2}" 2>"$SCRATCH/generation.err" | md5sum | cut -c1-8) &&
    rate=$(grep -o '[0-9]* tokens, [0-9.]* tokens/s' "$SCRATCH/generation.err") ||
    { echo "generation: $1 ${*:2} failed:" >&2; tail -5 "$SCRATCH/generation.err" >&2; return 1; }
  echo "$sum $rate"
}
twice() { local first second; first=$(one "$@") && second=$(one "$@") || exit 1; echo "$first; $second"; }
measure() {
  label=$1; shift
  rebuild
  for m in "$@"; do
    cool || exit 1; line=$(twice "$m" --temp 0) || exit 1; echo "$label $m greedy: $line"
    cool || exit 1; line=$(twice "$m" --seed 3) || exit 1; echo "$label $m sampled: $line"
  done
}
# What was set aside comes back however the script ends: a failed build, a failed run, Ctrl-C.
restore() { git stash pop -q && echo "generation: stopped early, the working tree is back as it was" >&2; }
trap 'exit 130' INT TERM
for round in $(seq 1 "$rounds"); do
  # Only what this run set aside is taken back: an older stash is not this script's.
  stashes=$(git stash list | wc -l)
  git stash -u -q
  if [ "$(git stash list | wc -l)" -gt "$stashes" ]; then trap restore EXIT; measure "old $round" "$@"; trap - EXIT; git stash pop -q
  else echo "nothing to set aside: the working tree is the committed code"; fi
  measure "new $round" "$@"
done
echo "$(git status --short | wc -l) files changed in the working tree, as before"
