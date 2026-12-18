#!/usr/bin/env bash
# Prepare dependencies and model assets without inference.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ -x "$ROOT/.bootstrap/bin/uv" ]]; then export PATH="$ROOT/.bootstrap/bin:$PATH"; fi
if ! command -v uv >/dev/null 2>&1; then
    if ! command -v curl >/dev/null 2>&1; then echo 'curl is required to bootstrap uv.' >&2; exit 2; fi
    mkdir -p "$ROOT/.bootstrap/bin"
    stage="$(mktemp)"
    trap 'rm -f "$stage"' EXIT
    curl --fail --show-error --silent --location --proto '=https' --proto-redir '=https' https://astral.sh/uv/0.10.0/install.sh -o "$stage"
    UV_UNMANAGED_INSTALL="$ROOT/.bootstrap/bin" sh "$stage"
    export PATH="$ROOT/.bootstrap/bin:$PATH"
fi
command -v git >/dev/null || { echo 'Git is a required system prerequisite.' >&2; exit 2; }
export UV_PYTHON_INSTALL_DIR="$ROOT/.python"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
export UV_MANAGED_PYTHON=1
# Bootstrap interpreter is isolated from the application and its lock.
uv python install 3.12
exec uv run --no-project --python 3.12 -- python "$ROOT/scripts/prepare_install.py" "$@"
