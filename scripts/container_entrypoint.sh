#!/usr/bin/env bash
# Container command dispatcher.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Validate the cache manifest when required by the image.
if [[ -f "$ROOT/.container-model-manifest.sha256" && "${1:-report}" != export-models ]]; then
    [[ "${SEGMENTEER_MODELS_DIR:-/weights}" == "/weights" ]] || { echo 'Container model cache must be mounted at /weights.' >&2; exit 2; }
    sha256sum --status -c "$ROOT/.container-model-manifest.sha256" || { echo 'Model cache is missing or does not match the image. Export the image models first.' >&2; exit 2; }
    export HOME="/weights/.home"
fi
if [[ -f "$ROOT/.container-runtime" ]]; then
    [[ "${SEGMENTEER_MODELS_DIR:-/weights}" == "/weights" ]] || { echo 'Container model cache must be mounted at /weights.' >&2; exit 2; }
fi
case "${1:-report}" in
  report)
    if [[ $# -gt 1 ]]; then exec "$ROOT/.venv/bin/python" -m segmenteer.cli "$@"; fi
    exec cat "${SEGMENTEER_MODELS_DIR:-/weights}/installation-report.json" ;;
  segmenteer)
    shift
    exec "$ROOT/.venv/bin/python" -m segmenteer.cli "$@" ;;
  inference)
    exec "$ROOT/.venv/bin/python" -m segmenteer.cli "$@" ;;
  run)
    shift
    exec bash "$ROOT/scripts/run_method.sh" "$@" ;;
  prepare|evaluate|report-results)
    command="$1"; shift
    [[ "$command" != report-results ]] || command=report
    exec "$ROOT/.venv/bin/python" -m segmenteer.cli "$command" "$@" ;;
  doctor)
    shift
    exec bash "$ROOT/scripts/check_container_runtime.sh" "$@" ;;
  export-models)
    shift
    exec bash "$ROOT/scripts/export_container_models.sh" "$@" ;;
  shell)
    shift
    exec bash "$@" ;;
  *) printf '%s\n' 'Commands: report | segmenteer [CLI options] | inference METHOD [options] | run METHOD DATASET OUTPUT [options] | evaluate [options] | report-results [options] | doctor [--gpu] | export-models DESTINATION | shell' >&2; exit 2 ;;
esac
