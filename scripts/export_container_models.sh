#!/usr/bin/env bash
# Export prepared assets to a new cache directory; mount at /weights to preserve absolute references.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="${SEGMENTEER_MODELS_DIR:-/weights}"
dest="${1:?Supply an absent destination in a mounted writable parent directory}"
[[ $# == 1 && -f "$source_dir/installation-report.json" ]] || { echo 'Missing prepared model tree or invalid arguments.' >&2; exit 2; }
parent="$(cd "$(dirname "$dest")" && pwd -P)"
dest="$parent/$(basename "$dest")"
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo "Destination already exists: $dest" >&2; exit 2; }
case "$dest/" in "$source_dir/"*) echo 'Cannot export inside the source model tree.' >&2; exit 2;; esac
stage="$(mktemp -d "$parent/.segmenteer-models.XXXXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
cp -a --no-preserve=ownership "$source_dir/." "$stage/"
# Grant the export owner access to build-generated manifests and locks.
chmod -R u+rwX "$stage"
# GNU mv -T prevents nesting in an existing destination; concurrent exports are unsupported.
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo 'Destination appeared during export.' >&2; exit 2; }
mv -T -n -- "$stage" "$dest"
[[ ! -e "$stage" ]] || { echo 'Destination appeared during export.' >&2; exit 2; }
printf 'Prepared model cache exported to %s\n' "$dest"
