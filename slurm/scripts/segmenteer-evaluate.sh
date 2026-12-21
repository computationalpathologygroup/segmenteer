#!/bin/bash
#SBATCH --qos=low
#SBATCH --job-name=twi-eval
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --requeue
#SBATCH --output=%x-%j.out
#SBATCH --container-mounts=/data/pathology/projects:/happiny/projects,/data/pathology/archives:/happiny/archives,/data/pa_cpgarchive/projects/tissue-segmentation/data:/pa_cpgarchive/projects/tissue-segmentation/data
#SBATCH --container-image="dockerdex.umcn.nl:5005#polejowska/segmenteer:latest"
#SBATCH --no-container-mount-home
#SBATCH --no-container-entrypoint
#SBATCH --container-workdir=/app

set -euo pipefail

unset WSI_NATIVE_MPP
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# TwI public-datasets (validation)
DATASET_PUBLIC=/happiny/projects/projects/tissue-segmentation/segmenteer/segmenteer-fixes-updates/slurm/datasets/benchmark-dataset.csv
PREDICTIONS_PUBLIC=/happiny/projects/basictooling/twi-public-datasets/predictions
GROUND_TRUTH_PUBLIC=/pa_cpgarchive/projects/tissue-segmentation/data/benchmark/xmls
EVALUATION_PUBLIC=/happiny/projects/basictooling/twi-public-datasets/evaluation

# TwI radboudumc-dataset (test)
DATASET_RADBOUDUMC=/happiny/projects/projects/tissue-segmentation/segmenteer/segmenteer-fixes-updates/slurm/datasets/cpg-dataset-all.csv
PREDICTIONS_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset/predictions
GROUND_TRUTH_RADBOUDUMC=/pa_cpgarchive/projects/tissue-segmentation/data/datateam_crowdsource/xmls
EVALUATION_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset/evaluation

# Evaluate directly against authoritative ASAP XML annotations.
# Comment out either command to run only one dataset.
segmenteer evaluate "$PREDICTIONS_PUBLIC" "$GROUND_TRUTH_PUBLIC" --dataset "$DATASET_PUBLIC" --output-dir "$EVALUATION_PUBLIC" --mpp 5 --nsd-tolerance-um 100 --workers 4 --memory-mb 49152

segmenteer evaluate "$PREDICTIONS_RADBOUDUMC" "$GROUND_TRUTH_RADBOUDUMC" --dataset "$DATASET_RADBOUDUMC" --output-dir "$EVALUATION_RADBOUDUMC" --mpp 5 --nsd-tolerance-um 100 --workers 4 --memory-mb 49152
