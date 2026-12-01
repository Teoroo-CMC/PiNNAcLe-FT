#!/bin/bash
# Inside a single-node, single-GPU Slurm batch job:
#   bash /path/to/PiNNAcLe-FT/arrhenius/with-mps.sh COMMAND [ARG...]
# Uses the allocation's task count and cores/task; see README.md beside this file.
set -euo pipefail
umask 077
fail() { echo "with-mps: $*" >&2; exit 2; }
(( $# > 0 )) || fail 'Pass a command to launch with srun.'
: "${SLURM_JOB_ID:?Run inside a Slurm batch allocation}"
: "${SLURM_JOB_GPUS:?Expected one allocated GPU}"
[[ ${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-}} == 1 ]] || fail 'Exactly one node is required.'
[[ ${SLURM_NTASKS:-} =~ ^[1-9][0-9]*$ ]] || fail 'Set --ntasks in the allocation.'
[[ ${SLURM_CPUS_PER_TASK:-} =~ ^[1-9][0-9]*$ ]] || fail 'Set --cpus-per-task in the allocation.'
[[ $SLURM_JOB_GPUS =~ ^[0-9]+$ || $SLURM_JOB_GPUS == GPU-* ]] || fail 'Exactly one GPU is required.'
GPU_UUID=$(nvidia-smi --id="$SLURM_JOB_GPUS" --query-gpu=uuid --format=csv,noheader)
[[ $GPU_UUID == GPU-* && $GPU_UUID != *$'\n'* && $GPU_UUID != *,* ]] || fail 'Could not resolve one allocated GPU UUID.'

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$script_dir/disable-tf32.sh"
# Unique per invocation, node-local, and private to this user.
mps_root=$(mktemp -d "/tmp/pinnacle-mps-${SLURM_JOB_ID}.XXXXXX")
export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
export APPTAINERENV_CUDA_MPS_PIPE_DIRECTORY="$CUDA_MPS_PIPE_DIRECTORY"
export APPTAINERENV_CUDA_MPS_LOG_DIRECTORY="$CUDA_MPS_LOG_DIRECTORY"
export SINGULARITYENV_CUDA_MPS_PIPE_DIRECTORY="$CUDA_MPS_PIPE_DIRECTORY"
export SINGULARITYENV_CUDA_MPS_LOG_DIRECTORY="$CUDA_MPS_LOG_DIRECTORY"
export APPTAINER_BINDPATH="${APPTAINER_BINDPATH:+$APPTAINER_BINDPATH,}$mps_root:$mps_root"
export SINGULARITY_BINDPATH="${SINGULARITY_BINDPATH:+$SINGULARITY_BINDPATH,}$mps_root:$mps_root"

step_pid=''
mps_started=0
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n $step_pid ]]; then
        kill "$step_pid" 2>/dev/null || true
        wait "$step_pid" 2>/dev/null || true
    fi
    if (( mps_started )); then
        echo quit | nvidia-cuda-mps-control >/dev/null 2>&1 || true
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
CUDA_VISIBLE_DEVICES="$GPU_UUID" nvidia-cuda-mps-control -d
mps_started=1
echo "with-mps: GPU=$GPU_UUID; logs=$CUDA_MPS_LOG_DIRECTORY; pipe=$CUDA_MPS_PIPE_DIRECTORY" >&2
# MPS remaps the device. Do not reintroduce a numeric Slurm mask in containers.
srun --ntasks="$SLURM_NTASKS" --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --cpu-bind=cores --gpu-bind=none --kill-on-bad-exit=1 \
    env -u CUDA_VISIBLE_DEVICES -u APPTAINERENV_CUDA_VISIBLE_DEVICES \
        -u SINGULARITYENV_CUDA_VISIBLE_DEVICES "$@" &
step_pid=$!
status=0
wait "$step_pid" || status=$?
step_pid=''
exit "$status"
