#!/usr/bin/env bash
# Execute a prepared SIF job using SEGMENTEER_CONTAINER_IMAGE.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
method="${1:?Supply method name}"
dataset="${2:?Supply dataset CSV or directory}"
output="${3:?Supply persistent output directory}"
shift 3
command -v apptainer >/dev/null || { echo 'Apptainer is required for container jobs.' >&2; exit 2; }
image="$(realpath -e -- "${SEGMENTEER_CONTAINER_IMAGE:?Set path to prepared SIF}")"
models="$(realpath -e -- "${SEGMENTEER_CONTAINER_MODELS:-$ROOT/container-models}")"
[[ -f "$image" && -r "$image" ]] || { echo 'Prepared SIF must be a readable local file.' >&2; exit 2; }
[[ -d "$models" && -r "$models" && -f "$models/installation-report.json" ]] || { echo 'Prepare a readable persistent model cache first.' >&2; exit 2; }
dataset="$(realpath -e -- "$dataset")"
output="$(realpath -m -- "$output")"
if [[ "$output" == "$models" || "$output" == "$models/"* ]]; then
    echo 'Results must not overwrite model storage.' >&2; exit 2
fi
# Preserve host paths for CSV references and resume fingerprints.
[[ -d "$dataset" ]] && input_root="$dataset" || input_root="$(dirname "$dataset")"
args=(exec --cleanenv --no-mount home,cwd --pwd /app)
# --bind uses comma/colon separators; reject ambiguous paths rather than split.
bind_path() {
    local src="$1" dst="$2" mode="$3"
    case "$src$dst" in *:*|*,*|*$'\n'*) echo 'Bind paths cannot contain comma, colon or newline.' >&2; exit 2;; esac
    # Prevent a host mount from hiding the baked code, runtimes or model cache.
    if [[ "$dst" == / || "$dst" == /app || "$dst" == /app/* || ( "$dst" == /weights && "$src" != "$models" ) || "$dst" == /weights/* ]]; then
        echo "Refusing to shadow the container application: $dst" >&2; exit 2
    fi
    args+=(--bind "$src:$dst:$mode")
}
[[ "$input_root" != /weights && "$output" != /weights ]] || { echo 'Input/output must not use the internal model path.' >&2; exit 2; }
# An optional data root can include the CSV; avoid redundant nested mounts.
if [[ -n "${SEGMENTEER_CONTAINER_DATA_ROOT:-}" ]]; then
    data_root="$(realpath -e -- "$SEGMENTEER_CONTAINER_DATA_ROOT")"
    [[ -d "$data_root" && "$data_root" != /weights ]] || { echo 'Invalid container data root.' >&2; exit 2; }
    bind_path "$data_root" "$data_root" ro
    if [[ "$input_root" != "$data_root" && "$input_root" != "$data_root/"* ]]; then bind_path "$input_root" "$input_root" ro; fi
else
    bind_path "$input_root" "$input_root" ro
fi
mkdir -p "$output"
bind_path "$output" "$output" rw
bind_path "$models" /weights ro
# Use the last explicit --device option, matching CLI precedence.
device=""
previous=""
for arg in "$@"; do
    if [[ "$previous" == --device ]]; then device="$arg"; fi
    case "$arg" in --device=*) device="${arg#--device=}";; esac
    previous="$arg"
done
case "$device" in cuda|cuda:*) args+=(--nv);; esac
# Forward Slurm and device variables through APPTAINERENV_ under --cleanenv.
for key in SLURM_JOB_ID SLURM_NTASKS SLURM_JOB_NUM_NODES SLURM_CPUS_PER_TASK SLURM_TMPDIR CUDA_VISIBLE_DEVICES NVIDIA_VISIBLE_DEVICES; do
    if [[ -v "$key" ]]; then export "APPTAINERENV_$key=${!key}"; else unset "APPTAINERENV_$key"; fi
done
export APPTAINERENV_SEGMENTEER_SQLITE_SCRATCH=
export APPTAINERENV_SEGMENTEER_CONTAINER_IMAGE='' APPTAINERENV_SEGMENTEER_MODELS_DIR=/weights
export APPTAINERENV_HOME=/weights/.home
export APPTAINERENV_SEGMENTEER_OFFLINE=1 APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_TRANSFORMERS_OFFLINE=1
exec apptainer "${args[@]}" "$image" /bin/bash /app/scripts/container_entrypoint.sh run "$method" "$dataset" "$output" "$@"
