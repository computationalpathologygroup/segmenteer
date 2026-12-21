#!/usr/bin/env bash
# Validate runtime imports and device discovery before inference.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:---imports-only}"
[[ "$mode" == --imports-only || "$mode" == --gpu ]] || { echo 'Use --imports-only or --gpu.' >&2; exit 2; }
export PYTHONPATH="$ROOT" PYTHONSAFEPATH=1 SEGMENTEER_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$ROOT/scripts/container_runtime_libs.sh"
base='import segmenteer, geojson, rasterio, openslide, numpy, scipy, skimage, psutil'
check() (
    method="$1"; python="$2"; code="$3"
    container_runtime_libs "$method" "$python"
    "$python" -c "$base; $code"
)
main="$ROOT/.venv/bin/python"
check hest-native "$main" 'import torch, torchvision, cv2; print("Main imports OK")'
check nki-all-stains-native "$ROOT/.venv-nki-native/bin/python" 'import torch, torchvision, aifocore; print("NKI imports OK")'
check tissueqc-native "$ROOT/.venv-tissueqc-native/bin/python" 'from trident.segmentation_models.load import TissueQCSegmenter; print("TissueQC imports OK")'
check grandqc-native "$ROOT/.venv-grandqc-native/bin/python" 'import torch, torchvision, segmentation_models_pytorch; print("GrandQC imports OK")'
check entropy-masker-native "$ROOT/.venv-entropy-native/bin/python" 'import cv2; assert numpy.__version__.startswith("1."); print("EntropyMasker imports OK")'
check bigpicture-native "$main" 'import tensorflow; print("TensorFlow imports OK")'
check cx-tissue-seg-native "$main" 'import onnxruntime; print("ONNX Runtime providers:", onnxruntime.get_available_providers())'
# Check CUDA provider linking in the final image; host driver libraries are supplied at runtime.
provider="$(find "$ROOT/.venv/lib" -name libonnxruntime_providers_cuda.so -print -quit)"
if [[ -n "$provider" ]]; then
    (
        container_runtime_libs cx-tissue-seg-native "$main"
        ldd_output="$(ldd "$provider")"
        printf '%s\n' "$ldd_output"
        missing="$(printf '%s\n' "$ldd_output" | awk '/not found/ && $1 !~ /^lib(cuda|nvidia-ml)\.so(\.|$)/ {print}')"
        [[ -z "$missing" ]] || { printf 'Missing CUDA provider libraries:\n%s\n' "$missing" >&2; exit 1; }
    )
fi
if [[ "$mode" == --gpu ]]; then
    command -v nvidia-smi >/dev/null && nvidia-smi
    for spec in "hest-native:$main" "nki-all-stains-native:$ROOT/.venv-nki-native/bin/python" "tissueqc-native:$ROOT/.venv-tissueqc-native/bin/python" "grandqc-native:$ROOT/.venv-grandqc-native/bin/python"; do
        check "${spec%%:*}" "${spec#*:}" 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; x=torch.ones(8,device="cuda"); assert (x+1).sum().item()==16; torch.cuda.synchronize(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "CUDA tensor execution OK")'
    done
    check bigpicture-native "$main" 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "TensorFlow GPU unavailable"; print(tf.config.list_physical_devices("GPU"))'
    check cx-tissue-seg-native "$main" 'import onnxruntime as ort; assert "CUDAExecutionProvider" in ort.get_available_providers(), "ONNX CUDA provider unavailable"; print("ONNX CUDA provider registered (execution not tested)")'
fi
printf '%s\n' 'Container preflight complete; no actual model inference was performed.'
