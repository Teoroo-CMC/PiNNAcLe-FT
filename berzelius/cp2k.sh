#!/bin/bash
# One-node CP2K with the MPI implementation inside the tested image.
# Use /opt/cp2k/data for image data, or set BERZELIUS_CP2K_DATA and use
# /cp2k-data in the template. The latter keeps dispersion filenames short.
set -euo pipefail
source "${BERZELIUS_ENV_FILE:?}"
cores=${SLURM_CPUS_PER_TASK:?Run inside a Slurm allocation}
threads=${BERZELIUS_CP2K_TASK_THREADS:-${BERZELIUS_CP2K_THREADS:-2}}
[[ $threads =~ ^[1-9][0-9]*$ ]] && (( cores % threads == 0 )) || {
 echo 'CP2K threads must divide the allocated cores' >&2; exit 2;
}
[[ ${SLURM_JOB_NUM_NODES:-1} == 1 ]] || { echo 'This launcher supports one node' >&2; exit 2; }
export OMP_NUM_THREADS=$threads OMP_STACKSIZE=512M
ulimit -s unlimited
if [[ ${BERZELIUS_CP2K_TASK_MPS:-0} == 1 ]]; then
 [[ ${BERZELIUS_CP2K_MODE:-cpu} == gpu ]] || { echo 'MPS requires GPU CP2K' >&2; exit 2; }
 exec bash "$BERZELIUS_REPO/berzelius/with-mps.sh" /usr/bin/python3 "$BERZELIUS_REPO/berzelius/cp2k_launch.py" "$cores" "$threads" "$@"
fi
exec srun --exact --nodes=1 --ntasks=1 --cpus-per-task="$cores" --cpu-bind=cores  /usr/bin/python3 "$BERZELIUS_REPO/berzelius/cp2k_launch.py" "$cores" "$threads" "$@"
