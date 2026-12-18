#!/usr/bin/env bash
# Scope CUDA libraries to the selected interpreter: ONNX requires CUDA 13, while Torch/TF may bundle CUDA 11–13.
container_runtime_libs() {
    local method="$1" python="$2" envdir path joined=''
    envdir="$(dirname "$(dirname "$python")")"
    case "$method" in
        cx-tissue-seg|cx-tissue-seg-native|trident-cpg)
            # Use isolated CUDA 13 + cuDNN only for ONNX; other methods use their own environment.
            for path in /opt/segmenteer-ort-cuda13/lib; do
                [[ ! -d "$path" ]] || joined="${joined:+$joined:}$path"
            done ;;
        *)
            for path in "$envdir"/lib/python*/site-packages/nvidia/*/lib; do
                [[ ! -d "$path" ]] || joined="${joined:+$joined:}$path"
            done ;;
    esac
    if [[ -n "$joined" ]]; then export LD_LIBRARY_PATH="$joined${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
}
