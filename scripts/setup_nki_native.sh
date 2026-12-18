#!/usr/bin/env bash
# Use the official NKI runtime and dependency pins without changing the shared uv.lock.
# Usage: bash scripts/setup_nki_native.sh /path/to/verified/dcis-biomarkers
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM="$(cd "${1:?Supply the trusted NKI-AI/dcis-biomarkers checkout}" && pwd)"
[[ -f "$UPSTREAM/aifocore/segmentation.py" && -f "$UPSTREAM/requirements.txt" ]]
ENV_DIR="${NKI_NATIVE_ENV:-$ROOT/.venv-nki-native}"
uv venv --python 3.12 "$ENV_DIR"
# The upstream requirements intentionally differ from the main Segmenteer lock.
uv pip install --python "$ENV_DIR/bin/python" -r "$UPSTREAM/requirements.txt" geojson rasterio affine pyyaml requests openslide-python psutil==7.2.2
if [[ "$(uname -s)" == Linux ]]; then
    uv pip install --python "$ENV_DIR/bin/python" nvidia-ml-py==13.610.43
fi
uv pip install --python "$ENV_DIR/bin/python" --no-deps -e "$UPSTREAM"
uv pip check --python "$ENV_DIR/bin/python"
# Segmenteer is used from source, not installed with conflicting dependency metadata.
(cd "$ROOT" && "$ENV_DIR/bin/python" -c 'from aifocore.model_loader import ModelPackage; from aifocore.segmentation import ProcessImage; from segmenteer.cli.registry import get_class; print(get_class("nki-all-stains-native"))')
printf 'Run from %s: %s/bin/python -m segmenteer.cli inference nki-all-stains-native --image slide.svs\n' "$ROOT" "$ENV_DIR"
