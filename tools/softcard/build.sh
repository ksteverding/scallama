#!/bin/bash
# build.sh DIR: puts the software card into DIR. With CUDA_HOME=DIR scallama finds it like a toolkit.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); to=$1; mkdir -p "$to/lib64" "$to/include"; to=$(cd "$to" && pwd)
machine=(); [ "$(uname -m)" = x86_64 ] && machine=(-mavx2 -mfma -mf16c -fcf-protection=none)
g++ -std=c++20 -O2 -Wall -Wno-misleading-indentation "${machine[@]}" -U_FORTIFY_SOURCE -fno-stack-protector -fPIC -shared "$here/driver.cpp" -o "$to/lib64/libcuda.so.1" -ldl
for name in libnvrtc.so libcublas.so libnvidia-ml.so.1; do ln -sf libcuda.so.1 "$to/lib64/$name"; done
cp "$here/include/cuda_fp16.h" "$to/include/"
echo "$here" > "$to/lib64/softcard-home"
g++ -std=c++20 -O1 "$here/check.cpp" -o "$to/check" -ldl
"$to/check" "$to/lib64/libcuda.so.1" 2> "$to/check.log" || { cat "$to/check.log"; exit 1; }
rm -f "$to/lib64/used" # from here on it says that a test has run a kernel
