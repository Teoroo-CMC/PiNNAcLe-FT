#!/bin/bash
set -euo pipefail
source "${LUMI_ENV_FILE:?}"
module use /appl/local/csc/modulefiles
module load "${LUMI_CP2K_MODULE:-cp2k/2026.1}"
cores=${SLURM_CPUS_PER_TASK:?Run inside a CPU Slurm allocation}
threads=${LUMI_CP2K_THREADS:-1}
if (( threads < 1 || cores % threads != 0 )); then
  echo 'CPU allocation must be divisible by LUMI_CP2K_THREADS' >&2; exit 2
fi
export OMP_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_STACKSIZE=512M
ulimit -s unlimited
# Override the batch allocation's one-task layout for this MPI job step.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
exec srun --exact --nodes=1 --ntasks=$((cores / threads)) --cpus-per-task="$threads" --cpu-bind=cores cp2k.psmp "$@"
