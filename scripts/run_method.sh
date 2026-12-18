#!/usr/bin/env bash
# Execute one method and cohort in a prepared interpreter.
# Usage: bash scripts/run_method.sh METHOD DATASET OUTPUT_DIR [inference options]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
method="${1:?Supply method name}"
dataset="${2:?Supply dataset CSV or directory}"
output="${3:?Supply persistent output directory}"
shift 3
# Dispatch container jobs before selecting a host interpreter.
if [[ -n "${SEGMENTEER_CONTAINER_IMAGE:-}" ]]; then
    exec bash "$ROOT/scripts/run_apptainer_method.sh" "$method" "$dataset" "$output" "$@"
fi
# Preserve relative caller paths and prioritize the selected source tree.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
# Python 3.12+: do not let an unrelated caller directory shadow this project.
export PYTHONSAFEPATH=1
export SEGMENTEER_MODELS_DIR="${SEGMENTEER_MODELS_DIR:-$ROOT/models}"
# Prepare dependencies separately from inference.
export SEGMENTEER_OFFLINE="${SEGMENTEER_OFFLINE:-1}"
if [[ "$SEGMENTEER_OFFLINE" == 1 ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi

# Use prepared interpreters, including the mandatory NKI environment.
# Retain configured external runtimes for TissueQC and GrandQC.
case "$method" in
    entropy-masker-native)
        if [[ -n "${ENTROPYMASKER_NATIVE_PYTHON:-}" ]]; then
            python="$ENTROPYMASKER_NATIVE_PYTHON"
        elif [[ -x "$ROOT/.venv-entropy-native/bin/python" ]]; then
            python="$ROOT/.venv-entropy-native/bin/python"
        elif [[ -f "$SEGMENTEER_MODELS_DIR/installation-report.json" ]]; then
            printf '%s\n' 'EntropyMasker requires its prepared NumPy 1.x runtime. Run uv run --no-sync segmenteer prepare entropy-masker-native.' >&2
            exit 2
        else
            python="${SEGMENTEER_PYTHON:-$ROOT/.venv/bin/python}"
        fi ;;
    nki-all-stains-native)
        python="${NKI_NATIVE_PYTHON:-$ROOT/.venv-nki-native/bin/python}" ;;
    tissueqc-native)
        if [[ -n "${TISSUEQC_NATIVE_PYTHON:-}" ]]; then
            python="$TISSUEQC_NATIVE_PYTHON"
        elif [[ -x "$ROOT/.venv-tissueqc-native/bin/python" ]]; then
            python="$ROOT/.venv-tissueqc-native/bin/python"
        elif [[ -n "${TISSUEQC_TRIDENT_ROOT:-}" ]]; then
            python="${SEGMENTEER_PYTHON:-$ROOT/.venv/bin/python}"
        else
            printf '%s\n' 'TissueQC runtime missing: prepare .venv-tissueqc-native or provide a compatible TRIDENT checkout.' >&2
            exit 2
        fi
        if [[ -n "${TISSUEQC_TRIDENT_ROOT:-}" ]]; then
            export PYTHONPATH="$TISSUEQC_TRIDENT_ROOT:$PYTHONPATH"
        fi ;;
    grandqc-native)
        if [[ -n "${GRANDQC_NATIVE_PYTHON:-}" ]]; then
            python="$GRANDQC_NATIVE_PYTHON"
        elif [[ -x "$ROOT/.venv-grandqc-native/bin/python" ]]; then
            python="$ROOT/.venv-grandqc-native/bin/python"
        elif [[ -f "$SEGMENTEER_MODELS_DIR/installation-report.json" ]]; then
            printf '%s\n' 'GrandQC isolated runtime missing: run uv run --no-sync segmenteer prepare grandqc-native on a network-enabled host.' >&2
            exit 2
        else
            python="${SEGMENTEER_PYTHON:-$ROOT/.venv/bin/python}"
        fi ;;
    *) python="${SEGMENTEER_PYTHON:-$ROOT/.venv/bin/python}" ;;
esac
if [[ ! -x "$python" ]]; then
    printf 'Missing prepared interpreter: %s\n' "$python" >&2
    exit 2
fi
# Reject reporting options during inference; run evaluation separately.
for arg in "$@"; do
    case "$arg" in
        --dataset|--dataset=*|--image|--image=*|--output-dir|--output-dir=*|--format|--format=*|--output-format|--output-format=*|--workers|--workers=*|--warmup-slides|--warmup-slides=*|--report)
            printf 'Unsupported launcher override: %s\n' "$arg" >&2; exit 2 ;;
    esac
done
# Replace the shell with inference so signals reach the deferred termination handler.
exec "$python" -m segmenteer.cli inference "$method" --dataset "$dataset" \
    --output-dir "$output" --format mask --workers 1 "$@"
