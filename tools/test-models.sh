#!/bin/bash
# test-models.sh: fetches the two small models that the hosted tests use, 0.9 GB, to where the tests look for them.
# Each file is named by its digest and checked against it; one that is there already is left alone.
#   qwen3:0.6b (Apache 2.0)           -> the store of Ollama: $OLLAMA_MODELS, or ~/.ollama/models
#   SmolVLM-256M-Instruct (Apache 2.0) -> ~/.cache/scallama/models
set -euo pipefail
store=${OLLAMA_MODELS:-$HOME/.ollama/models} files=${XDG_CACHE_HOME:-$HOME/.cache}/scallama/models

fetch() { # DIGEST FILE URL
  if [ -e "$2" ]; then return; fi
  mkdir -p "$(dirname "$2")"
  curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 -o "$2.part" "$3"
  echo "$1  $2.part" | sha256sum -c - > /dev/null
  mv "$2.part" "$2"
}

qwen=7f4030143c1c477224c5434f8272c662a8b042079a0a584f0a27a1684fe2e1fa
fetch "$qwen" "$store/blobs/sha256-$qwen" "https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:$qwen"
manifest=$store/manifests/registry.ollama.ai/library/qwen3/0.6b
if [ ! -e "$manifest" ]; then
  mkdir -p "$(dirname "$manifest")"
  printf '{"schemaVersion": 2, "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:%s", "size": %s}]}\n' \
    "$qwen" "$(stat -c %s "$store/blobs/sha256-$qwen")" > "$manifest"
fi

smol=https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/b9e4379657e1450d04d02eec8e345667265b0a00
fetch 2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65 "$files/SmolVLM-256M-Instruct-Q8_0.gguf" "$smol/SmolVLM-256M-Instruct-Q8_0.gguf"
fetch 0802360aca1748f112ea510b8ff277c65b1361c8ef30ed89b83c9c7a60d08e96 "$files/mmproj-SmolVLM-256M-Instruct-f16.gguf" "$smol/mmproj-SmolVLM-256M-Instruct-f16.gguf"
