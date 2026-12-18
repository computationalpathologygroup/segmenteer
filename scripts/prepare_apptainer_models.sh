#!/usr/bin/env bash
# One-time export of already downloaded assets from the SIF to persistent storage.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="$(realpath -e -- "${1:?Supply path to prepared SIF}")"
dest="$(realpath -m -- "${2:-$ROOT/container-models}")"
parent="$(dirname "$dest")"
name="$(basename "$dest")"
command -v apptainer >/dev/null || { echo 'Apptainer is required.' >&2; exit 2; }
[[ -f "$image" ]] || { echo 'Expected a local SIF file.' >&2; exit 2; }
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo 'Destination already exists; use the existing matching cache or a new path.' >&2; exit 2; }
case "$parent" in *:*|*,*|*$'\n'*) echo 'Bind paths cannot contain comma, colon or newline.' >&2; exit 2;; esac
mkdir -p "$parent"
exec apptainer exec --cleanenv --no-mount home,cwd --pwd /app --bind "$parent:/mnt/model-export:rw" "$image" /bin/bash /app/scripts/container_entrypoint.sh export-models "/mnt/model-export/$name"
