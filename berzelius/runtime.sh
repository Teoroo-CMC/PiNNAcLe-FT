#!/bin/bash
# Explicit CUDA containers; Nextflow's automatic container layer stays disabled.
set -euo pipefail
source "${BERZELIUS_ENV_FILE:?Source the Berzelius environment file first}"
engine=${BERZELIUS_ENGINE:-pinn}
threads=${BERZELIUS_TASK_THREADS:-${BERZELIUS_THREADS:-4}}
case "$engine" in
 pinn) image=$BERZELIUS_PINN_IMAGE; venv=$BERZELIUS_PINN_ENV; overlay=${BERZELIUS_PINN_PYTHONPATH:-} ;;
 mace) image=$BERZELIUS_MACE_IMAGE; venv=$BERZELIUS_MACE_ENV; overlay=${BERZELIUS_MACE_PYTHONPATH:-} ;;
 *) echo "Unknown engine: $engine" >&2; exit 2 ;;
esac
binds=(--bind "/proj/$BERZELIUS_ACCOUNT:/proj/$BERZELIUS_ACCOUNT")
extra=()
if [[ ${BERZELIUS_REQUIRE_GPU:-0} == 1 ]]; then
 extra+=(--nv)
 if [[ -n ${CUDA_MPS_PIPE_DIRECTORY:-} ]]; then
  # with-mps.sh selects the allocated GPU and remaps it for its clients.
  [[ -d $CUDA_MPS_PIPE_DIRECTORY ]] || { echo 'Missing MPS pipe directory' >&2; exit 2; }
  unset CUDA_VISIBLE_DEVICES APPTAINERENV_CUDA_VISIBLE_DEVICES SINGULARITYENV_CUDA_VISIBLE_DEVICES
 else
  [[ -n ${CUDA_VISIBLE_DEVICES:-} ]] || { echo 'No Slurm CUDA device assignment' >&2; exit 2; }
  export APPTAINERENV_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
 fi
else
 export APPTAINERENV_CUDA_VISIBLE_DEVICES=
fi
export APPTAINERENV_BERZELIUS_ENGINE=$engine
export APPTAINERENV_BERZELIUS_REQUIRE_GPU=${BERZELIUS_REQUIRE_GPU:-0}
export APPTAINERENV_PYTHONPATH="$BERZELIUS_REPO/bin:$overlay"
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_PYTHONUNBUFFERED=1
export APPTAINERENV_OMP_NUM_THREADS=$threads
export APPTAINERENV_TF_NUM_INTRAOP_THREADS=$threads
export APPTAINERENV_TF_NUM_INTEROP_THREADS=1 APPTAINERENV_TF_FORCE_GPU_ALLOW_GROWTH=true
export APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1
export APPTAINERENV_NVIDIA_TF32_OVERRIDE=0
export APPTAINERENV_MPLCONFIGDIR="$BERZELIUS_ROOT/cache/matplotlib-${SLURM_JOB_ID:-setup}"
export APPTAINERENV_XDG_CACHE_HOME="$BERZELIUS_ROOT/cache/runtime-${SLURM_JOB_ID:-setup}"
exec /usr/bin/python3 "$BERZELIUS_REPO/berzelius/bind_python.py" "$threads" apptainer exec --cleanenv --no-home "${extra[@]}" "${binds[@]}" "$image" "$venv/bin/python" "$BERZELIUS_REPO/berzelius/python_entry.py" "$@"
