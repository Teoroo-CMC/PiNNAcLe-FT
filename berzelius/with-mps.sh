#!/bin/bash
# Adapt Berzelius's cgroup-remapped GPU indices, then reuse the upstream helper.
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside a Slurm batch allocation}"
: "${SLURM_JOB_GPUS:?Expected one allocated GPU}"
[[ $SLURM_JOB_GPUS =~ ^[0-9]+$ || $SLURM_JOB_GPUS == GPU-* ]] || {
 echo 'Berzelius MPS requires exactly one allocated GPU' >&2; exit 2;
}
# Berzelius restricts NVML to the allocated device; its local index may be 0
# even when SLURM_JOB_GPUS is a different physical index. Never guess among GPUs.
visible=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[[ $visible == GPU-* && $visible != *$'\n'* && $visible != *,* ]] || {
 echo 'Expected exactly one visible GPU UUID in this allocation' >&2; exit 2;
}
echo "berzelius-mps: Slurm GPU=$SLURM_JOB_GPUS; visible UUID=$visible" >&2
export SLURM_JOB_GPUS=$visible
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/../arrhenius/with-mps.sh" "$@"
