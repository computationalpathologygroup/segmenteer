#!/bin/bash
#SBATCH --qos=high
#SBATCH --job-name=twi-inf
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --nodelist=dlc-espeon
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --output=%x-%j.out
#SBATCH --container-mounts=/data/pathology/projects:/happiny/projects,/data/pathology/archives:/happiny/archives,/data/pa_cpgarchive/projects/tissue-segmentation/data:/pa_cpgarchive/projects/tissue-segmentation/data
#SBATCH --container-image="dockerdex.umcn.nl:5005#polejowska/segmenteer:latest"
#SBATCH --no-container-mount-home
#SBATCH --no-container-entrypoint
#SBATCH --container-workdir=/app

set -euo pipefail

# Use expandable segments with the native CUDA allocator.
export SEGMENTEER_MAX_DECODE_PIXELS=500000000
unset PYTORCH_NO_CUDA_NVML
export PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:True

# TwI public-datasets (validation)
DATASET_PUBLIC=/happiny/projects/projects/tissue-segmentation/segmenteer/segmenteer-fixes-updates/slurm/datasets/benchmark-dataset.csv
OUTPUT_PUBLIC=/happiny/projects/basictooling/twi-public-datasets

# TwI radboudumc-dataset (test)
DATASET_RADBOUDUMC=/happiny/projects/projects/tissue-segmentation/segmenteer/segmenteer-fixes-updates/slurm/datasets/cpg-dataset-all.csv
OUTPUT_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset

/app/.venv/bin/python - <<'PYTHON'
import torch

print("PyTorch:", torch.__version__)
print("PyTorch location:", torch.__file__)
print("Git revision:", torch.version.git_version)
print("CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))
print("Free/total memory:", torch.cuda.mem_get_info())
print("Allocator:", torch.cuda.get_allocator_backend())
PYTHON

# Uncomment the configurations to execute. Each command runs in a separate process.

# ======================================================================
# TwI public-datasets (validation)
# ======================================================================

# Deep-learning methods (native where available)
segmenteer inference slidesegmenter-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 8 --device cuda --format mask --benchmark --workers 1
# segmenteer inference atlaspatch-sam2-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference hest-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference hest-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 10 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference grandqc-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1 --device cuda --format mask --benchmark --workers 1
# segmenteer inference tissueqc-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference bigpicture-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference icgi-nnunetv2-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --device cuda --format mask --benchmark --workers 1
# segmenteer inference icgi-resenc-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --device cuda --format mask --benchmark --workers 1
# segmenteer inference nki-all-stains-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --set auto_download=false --device cuda --format mask --benchmark --workers 1
# segmenteer inference pathprofiler-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference cx-tissue-seg-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference fastsam --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --device cuda --format mask --benchmark --workers 1

# Native and reference classical methods
# segmenteer inference double-pass-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --device cpu --format mask --benchmark --workers 1
# segmenteer inference entropy-masker-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cpu --format mask --benchmark --workers 1
# segmenteer inference fesi-rakhlin-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --device cpu --format mask --benchmark --workers 1
# segmenteer inference histomicstk-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cpu --format mask --benchmark --workers 1
# segmenteer inference hsv-virchow --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cpu --format mask --benchmark --workers 1

# Conventional baselines
# segmenteer inference background-subtractor --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference canny-foreground --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 2.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold-v2 --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold-v2 --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference li --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference li --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference morphological --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --set disk_size=3 --format mask --benchmark --workers 1
# segmenteer inference otsu --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference otsu --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference watershed --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --set min_distance_um=200 --set merge_regions=true --format mask --benchmark --workers 1
# segmenteer inference watershed --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --set min_distance_um=200 --set merge_regions=true --format mask --benchmark --workers 1
# segmenteer inference yen --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference yen --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 0.5 --format mask --benchmark --workers 1

# Optional hole-preserving variants (different configurations)
# segmenteer inference tissueqc-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false
# segmenteer inference hest-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false
# segmenteer inference hest-native --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --target-magnification 10 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false

# Additional baseline configurations
# segmenteer inference fesi-basic --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 20 --format mask --benchmark --workers 1
# segmenteer inference fesi-basic --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference fesi --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 20 --format mask --benchmark --workers 1
# segmenteer inference fesi --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference entropy-masker --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference entropy-masker --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --mpp 5 --format mask --benchmark --workers 1
# segmenteer inference trident-pathprofiler --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-hest --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-grandqc --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-rtlucassen --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-rtlucassen-v2 --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-cpg --dataset "$DATASET_PUBLIC" --output-dir "$OUTPUT_PUBLIC" --checkpoint /weights/cpg/cpg.onnx --device cuda --format mask --benchmark --workers 1

# ======================================================================
# TwI radboudumc-dataset (test)
# ======================================================================

# Deep-learning methods (native where available)
segmenteer inference slidesegmenter-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 8 --device cuda --format mask --benchmark --workers 1
# segmenteer inference atlaspatch-sam2-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference hest-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference hest-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 10 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference grandqc-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1 --device cuda --format mask --benchmark --workers 1
# segmenteer inference tissueqc-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=true
# segmenteer inference bigpicture-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference icgi-nnunetv2-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --device cuda --format mask --benchmark --workers 1
# segmenteer inference icgi-resenc-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --device cuda --format mask --benchmark --workers 1
# segmenteer inference nki-all-stains-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --set auto_download=false --device cuda --format mask --benchmark --workers 1
# segmenteer inference pathprofiler-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference cx-tissue-seg-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.25 --device cuda --format mask --benchmark --workers 1
# segmenteer inference fastsam --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --device cuda --format mask --benchmark --workers 1

# Native and reference classical methods
# segmenteer inference double-pass-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --device cpu --format mask --benchmark --workers 1
# segmenteer inference entropy-masker-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cpu --format mask --benchmark --workers 1
# segmenteer inference fesi-rakhlin-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --device cpu --format mask --benchmark --workers 1
# segmenteer inference histomicstk-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cpu --format mask --benchmark --workers 1
# segmenteer inference hsv-virchow --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cpu --format mask --benchmark --workers 1

# Conventional baselines
# segmenteer inference background-subtractor --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference canny-foreground --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 2.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold-v2 --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference hsv-threshold-v2 --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference li --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference li --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference morphological --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --set disk_size=3 --format mask --benchmark --workers 1
# segmenteer inference otsu --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference otsu --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1
# segmenteer inference watershed --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --set min_distance_um=200 --set merge_regions=true --format mask --benchmark --workers 1
# segmenteer inference watershed --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --set min_distance_um=200 --set merge_regions=true --format mask --benchmark --workers 1
# segmenteer inference yen --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 1.0 --format mask --benchmark --workers 1
# segmenteer inference yen --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 0.5 --format mask --benchmark --workers 1

# Optional hole-preserving variants (different configurations)
# segmenteer inference tissueqc-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false
# segmenteer inference hest-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 5 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false
# segmenteer inference hest-native --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --target-magnification 10 --device cuda --format mask --benchmark --workers 1 --set holes_are_tissue=false

# Additional baseline configurations
# segmenteer inference fesi-basic --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 20 --format mask --benchmark --workers 1
# segmenteer inference fesi-basic --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference fesi --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 20 --format mask --benchmark --workers 1
# segmenteer inference fesi --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference entropy-masker --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 10 --format mask --benchmark --workers 1
# segmenteer inference entropy-masker --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --mpp 5 --format mask --benchmark --workers 1
# segmenteer inference trident-pathprofiler --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-hest --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-grandqc --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-rtlucassen --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-rtlucassen-v2 --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --device cuda --format mask --benchmark --workers 1
# segmenteer inference trident-cpg --dataset "$DATASET_RADBOUDUMC" --output-dir "$OUTPUT_RADBOUDUMC" --checkpoint /weights/cpg/cpg.onnx --device cuda --format mask --benchmark --workers 1
