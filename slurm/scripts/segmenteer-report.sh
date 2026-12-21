#!/bin/bash
#SBATCH --qos=low
#SBATCH --job-name=twi-report
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --requeue
#SBATCH --output=%x-%j.out
#SBATCH --container-mounts=/data/pathology/projects:/happiny/projects,/data/pathology/archives:/happiny/archives,/data/pa_cpgarchive/projects/tissue-segmentation/data:/pa_cpgarchive/projects/tissue-segmentation/data
#SBATCH --container-image="dockerdex.umcn.nl:5005#polejowska/segmenteer:latest"
#SBATCH --no-container-mount-home
#SBATCH --no-container-entrypoint
#SBATCH --container-workdir=/app

set -euo pipefail

export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# TwI public-datasets (validation)
COMPUTE_PUBLIC=/happiny/projects/basictooling/twi-public-datasets/compute_measurements
EVALUATION_PUBLIC=/happiny/projects/basictooling/twi-public-datasets/evaluation
METADATA_PUBLIC=/happiny/projects/basictooling/TwI-benchmark/Tissue_with_Issues_dataset_overview.xlsx
REPORT_PUBLIC=/happiny/projects/basictooling/twi-public-datasets/reports

# TwI radboudumc-dataset (test)
COMPUTE_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset/compute_measurements
EVALUATION_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset/evaluation
METADATA_RADBOUDUMC=/happiny/projects/basictooling/TwI-Radboudumc/datateam_crowdsource_data_overview.xlsx
REPORT_RADBOUDUMC=/happiny/projects/basictooling/twi-radboudumc-dataset/reports

# Comment out either command to report only one dataset.
# If multiple evaluation protocols exist, use the exact eval-* directory.
segmenteer report "$EVALUATION_PUBLIC" "$METADATA_PUBLIC" --compute-measurements "$COMPUTE_PUBLIC" --output-dir "$REPORT_PUBLIC" --mode manuscript --min-coverage 0.95

segmenteer report "$EVALUATION_RADBOUDUMC" "$METADATA_RADBOUDUMC" --compute-measurements "$COMPUTE_RADBOUDUMC" --output-dir "$REPORT_RADBOUDUMC" --mode manuscript --min-coverage 0.95
