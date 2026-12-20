#!/usr/bin/env bash
# Installs scallama for the user who runs it, without administrator rights: the unpacked
# release this script lies in is copied to $PREFIX/share/scallama/VERSION, and a command
# `scallama` is linked into $PREFIX/bin. In a clone of the repository it first builds that
# release with sbt (which needs Java). Then it checks Java, nvidia-smi, a CUDA header and
# PATH. The engine checks CUDA libraries and GPU targets when it starts.
#
#   ./install.sh               install, or replace an installed version
#   ./install.sh --uninstall   remove the command, every installed version and what was kept
#   PREFIX=DIR ./install.sh    install under DIR instead of ~/.local
set -euo pipefail

script="$(readlink -f -- "$0")"
here="$(dirname "$script")"
say() { printf '%s\n' "$*"; }
if (( $# > 0 )) && ! [[ $# == 1 && "$1" == "--uninstall" ]]; then
  sed -n '2,10p' "$script" | sed 's/^# \{0,1\}//'
  exit 2
fi
prefix="${PREFIX:-}"
# Only the installer writes this marker, in the version directory it stages.
if [[ -z "$prefix" && "${here%/*}" == */share/scallama && -f "$here/.scallama-installed" ]]; then
  prefix="$(cd "$here/../../.." && pwd)"
elif [[ -z "$prefix" && "${1:-}" == "--uninstall" && "$here" == */share/scallama/* ]]; then
  say "install.sh: cannot identify an installed copy at $here. Set PREFIX to the installation to remove." >&2
  exit 1
elif [[ -z "$prefix" ]]; then
  # HOME is not assumed: set -u would end the script with its name and no way out.
  if [[ -z "${HOME:-}" ]]; then
    say "install.sh: HOME is not set: set PREFIX to the directory to install in" >&2
    exit 1
  fi
  prefix="$HOME/.local"
fi
# A relative PREFIX would make a link that points nowhere.
[[ "$prefix" == /* ]] || prefix="$PWD/$prefix"
share="$prefix/share/scallama"
command="$prefix/bin/scallama"
# The cache: SCALLAMA_CACHE_DIR names it (empty: keep nothing), else XDG_CACHE_HOME, else
# ~/.cache. Where neither of the last two exists, the variable to set is said.
if [[ -n "${SCALLAMA_CACHE_DIR+set}" ]]; then
  kept="$SCALLAMA_CACHE_DIR"
elif [[ -n "${XDG_CACHE_HOME:-}" ]]; then
  kept="$XDG_CACHE_HOME/scallama"
elif [[ -n "${HOME:-}" ]]; then
  kept="$HOME/.cache/scallama"
else
  say "install.sh: XDG_CACHE_HOME and HOME are both unset: set XDG_CACHE_HOME to where scallama keeps its cache" >&2
  exit 1
fi

if [[ "${1:-}" == "--uninstall" ]]; then
  # Only a link of ours is removed: a command of the same name that is something else stays.
  if [[ -L "$command" && "$(readlink -m -- "$command")" == "$(readlink -m -- "$share")"/* ]]; then rm -f "$command"; fi
  rm -rf "$share"
  # What it kept goes with it where that is its own folder; a folder the user named
  # (SCALLAMA_CACHE_DIR) may hold other things and is left.
  if [[ -n "${SCALLAMA_CACHE_DIR+set}" ]]; then
    say "scallama is removed from $prefix.${kept:+ What it kept is in $kept, which you named: remove it yourself.}"
  else
    rm -rf "$kept"
    say "scallama is removed from $prefix, with what it kept in $kept."
  fi
  exit 0
fi

if [[ ! -x "$here/bin/scallama" || ! -d "$here/lib" ]]; then
  if [[ ! -f "$here/build.sbt" || ! -x "$here/bin/scallama" ]]; then
    say "install.sh: this is neither an unpacked release (bin/scallama and lib/ beside it) nor a clone of the repository (build.sbt beside it)." >&2
    exit 1
  fi
  # A clone: build the release, then install from what was built.
  java="${JAVA_HOME:+$JAVA_HOME/bin/}java"
  major=0
  if command -v "$java" >/dev/null; then
    major="$("$java" -version 2>&1 | sed -nE '1s/.*version "(1\.)?([0-9]+).*/\2/p')"
  fi
  if ! command -v sbt >/dev/null || (( ${major:-0} < 22 )); then
    say "install.sh: this is a clone of the repository, and installing from it builds scallama with sbt." >&2
    command -v sbt >/dev/null || say "  missing: sbt (https://www.scala-sbt.org/download/)" >&2
    (( ${major:-0} >= 22 )) || say "  missing: Java 22 or newer, a JDK for building (for example from https://adoptium.net, or set JAVA_HOME to it)" >&2
    say "Install what is missing and run ./install.sh again." >&2
    exit 1
  fi
  say "This is a clone of the repository: building scallama with sbt first, then installing it."
  say "The first build downloads the Scala compiler and takes a few minutes; later ones are quick."
  (cd "$here" && sbt -batch dist)
  built="$(ls -d "$here"/target/dist/scallama-*/ | head -1)"
  say ""
  exec "${built}install.sh"
fi

# The version is the name of the jar: scallama_3-VERSION.jar. A missing jar or a jar whose
# name gives no version is a damaged release: nothing is removed for it.
jars=("$here"/lib/scallama_3-*.jar)
if [[ ! -f "${jars[0]}" ]]; then
  say "install.sh: no scallama_3-VERSION.jar in $here/lib: this release is damaged, so nothing was installed" >&2
  exit 1
fi
jar="$(basename "${jars[0]}")"
version="${jar#scallama_3-}"; version="${version%.jar}"
if [[ -z "$version" || "$version" == */* || "$version" == "." || "$version" == ".." ]]; then
  say "install.sh: '$jar' does not name a version: this release is damaged, so nothing was installed" >&2
  exit 1
fi
target="$share/$version"

# A removal is of a version directory inside the installation directory: never of the
# installation directory itself, and never of an empty name.
inside_share() { [[ -n "$1" && "$1" != "$share" && "$1" == "$share/"* ]]; }
if ! inside_share "$target" || ! inside_share "$target.part"; then
  say "install.sh: refusing to remove '$target' or '$target.part': not a version directory inside $share" >&2
  exit 1
fi

# A file of that name that is not a link of ours is somebody else's program: it is left.
if [[ -e "$command" || -L "$command" ]] && ! [[ -L "$command" && "$(readlink "$command")" == "$share"/* ]]; then
  say "install.sh: $command exists and is not scallama's: move it away, or install elsewhere with PREFIX=DIR" >&2
  exit 1
fi
mkdir -p "$share" "$prefix/bin"
rm -rf "$target.part"
mkdir -p "$target.part"
touch "$target.part/.scallama-installed"
cp -R "$here/bin" "$here/lib" "$target.part/"
for file in LICENSE NOTICE README.md install.sh docs; do
  [[ -e "$here/$file" ]] && cp -R "$here/$file" "$target.part/"
done
rm -rf "$target"
mv "$target.part" "$target"
ln -sfn "$target/bin/scallama" "$command"
say "scallama $version is installed in $target"
say "the command is $command"

# What the engine needs. Nothing here stops the installation: the CPU backend needs Java alone.
missing=0
need() { say "  missing: $1"; say "           $2"; missing=1; }
have() { say "  found:   $1"; }

say ""
say "Checking Java, GPU and CUDA headers:"
java="${JAVA_HOME:+$JAVA_HOME/bin/}java"
if command -v "$java" >/dev/null; then
  major="$("$java" -version 2>&1 | sed -nE '1s/.*version "(1\.)?([0-9]+).*/\2/p')"
  if (( ${major:-0} >= 22 )); then have "Java $major"
  else need "Java 22 or newer (found ${major:-an unknown version})" "install a JDK or JRE 25, for example from https://adoptium.net, or set JAVA_HOME"; fi
else
  need "Java" "install a JDK or JRE 25, for example from https://adoptium.net, or set JAVA_HOME"
fi

if command -v nvidia-smi >/dev/null && gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)" && [[ -n "$gpu" ]]; then
  have "GPU: $gpu"
  header=""
  for dir in ${CUDA_HOME:+"$CUDA_HOME/include"} ${CUDA_PATH:+"$CUDA_PATH/include"} /usr/local/cuda/include /opt/cuda/include /usr/include /usr/include/cuda; do
    if [[ -f "$dir/cuda_fp16.h" ]]; then header="$dir"; break; fi
  done
  if [[ -n "$header" ]]; then have "CUDA toolkit headers in $header"
  else need "the CUDA toolkit (12 or 13: its header cuda_fp16.h was not found)" "install it from https://developer.nvidia.com/cuda-downloads, or set CUDA_HOME to where it is"; fi
else
  need "an NVIDIA GPU with its driver (nvidia-smi shows none)" "install the NVIDIA driver; without a GPU, add --backend cpu to a model command (slow)"
fi

say ""
case ":$PATH:" in
  *":$prefix/bin:"*) ;;
  *) say "$prefix/bin is not on your PATH. Add this line to ~/.bashrc or ~/.profile and open a new terminal:"
     say "  export PATH=\"$prefix/bin:\$PATH\""
     say "" ;;
esac
if (( missing )); then
  say "Install what is missing, then try:"
else
  say "Try it:"
fi
say "  scallama pull llama3.2:1b"
say "  scallama run llama3.2:1b \"Why is the sky blue?\""
say "You can also run a GGUF file by its path or use a model already in a local Ollama store."
say "To remove scallama:"
say "  $target/install.sh --uninstall"
