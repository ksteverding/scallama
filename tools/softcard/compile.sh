#!/bin/bash
# compile.sh SOURCE OUT [-D… --include-path=…]: a kernel source as a shared library for the processor.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); source=$1; out=$2; shift 2
options=(); for o in "$@"; do case $o in
  -D*) options+=("$o") ;;
  --gpu-architecture=*) options+=("-D__CUDA_ARCH__=${o##*_}0") ;;
esac; done
machine=(); [ "$(uname -m)" = x86_64 ] && machine=(-mavx2 -mfma -mf16c)
common=(-std=c++20 -w -I "$here/include" "${machine[@]}")
# What a real card refuses, or answers in another way than a processor does.
checks=(-fsanitize=alignment,bounds,shift-exponent,integer-divide-by-zero -fno-sanitize-recover=all)
# Two compilations of one source have arrays of their own, of other sizes: -fno-gnu-unique keeps the loader from making them one.
work=$(mktemp -d "${out%/*}/work-XXXXXX"); trap 'rm -rf "$work"' EXIT
g++ -E -x c++ "${common[@]}" "${options[@]}" -include "$here/include/device.h" "$source" -o "$work/plain.ii"
python3 -I "$here/translate.py" < "$work/plain.ii" > "$work/kernel.ii"
cat "$here/module.cpp" >> "$work/kernel.ii"
# The card's compiler makes one function of everything, and fuses a product with a subtraction in the caller.
inlined=(-finline-limit=100000 --param=max-inline-insns-single=100000 --param=max-inline-insns-auto=100000 --param=inline-unit-growth=1000 --param=large-function-growth=10000)
g++ "${common[@]}" "${checks[@]}" "${inlined[@]}" -O2 -ffp-contract=off -fno-math-errno -fno-strict-aliasing -fno-gnu-unique -fPIC -shared -x c++-cpp-output "$work/kernel.ii" -o "$work/kernel.so"
mv "$work/kernel.so" "$out"
