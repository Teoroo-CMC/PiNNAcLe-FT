#!/bin/bash
# CP2K labelling: the profile loads cp2k/2026.1 from /appl/local/csc/modulefiles.
# Use absolute basis/potential file paths in the CP2K template and retain its
# coordinate, cell, force and stress printing for TIPS.
# Set LUMI_CP2K_THREADS=2 in your environment file for 32 MPI ranks x 2 threads
# with the default 64-core allocation. --lumi_cp2k_cores 16 reserves 16 cores
# and 32 GB instead. Retune for the system and its memory requirements.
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
