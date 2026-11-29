#!/bin/bash
# Use the image names in environment.example.sh without --nv or --rocm.
# They bundle ROCm libraries; injecting host libraries with --rocm caused a
# glibc mismatch during validation. PyTorch calls its ROCm device "cuda".
# Reuse an existing Python environment inside its matching LUMI ROCm image.
set -euo pipefail
source "${LUMI_ENV_FILE:?Source your LUMI environment file first}"
engine=${LUMI_ENGINE:-pinn}
# Bind the project directory explicitly: /scratch itself is a site symlink.
project_scratch=/scratch/${LUMI_ACCOUNT:?}
binds=(--bind "$project_scratch:$project_scratch")
canonical_scratch=$(realpath "$project_scratch")
if [[ $canonical_scratch != "$project_scratch" ]]; then
  binds+=(--bind "$canonical_scratch:$canonical_scratch")
fi
if [[ -d /project/$LUMI_ACCOUNT ]]; then
  binds+=(--bind "/project/$LUMI_ACCOUNT:/project/$LUMI_ACCOUNT")
fi
case "$engine" in
  pinn)
    image=$LUMI_PINN_IMAGE; venv=$LUMI_PINN_ENV
    if [[ -n ${LUMI_PINN_SQUASHFS:-} ]]; then
      binds+=(--bind "$LUMI_PINN_SQUASHFS:$venv:image-src=/")
    fi ;;
  mace) image=$LUMI_MACE_IMAGE; venv=$LUMI_MACE_ENV ;;
  *) echo "Unknown LUMI_ENGINE: $engine" >&2; exit 2 ;;
esac
export SINGULARITYENV_PYTHONPATH="$LUMI_REPO/bin:${LUMI_PYTHONPATH:-}"
export SINGULARITYENV_PYTHONNOUSERSITE=1 SINGULARITYENV_PYTHONUNBUFFERED=1
export SINGULARITYENV_OMP_NUM_THREADS=${LUMI_THREADS:-4}
export SINGULARITYENV_TF_NUM_INTRAOP_THREADS=${LUMI_THREADS:-4}
export SINGULARITYENV_TF_NUM_INTEROP_THREADS=1
export SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH=true
export SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1
export SINGULARITYENV_MPLCONFIGDIR="$LUMI_ROOT/cache/matplotlib-${SLURM_JOB_ID:-setup}"
export SINGULARITYENV_XDG_CACHE_HOME="$LUMI_ROOT/cache/runtime-${SLURM_JOB_ID:-setup}"
# Slurm assigns the visible GCD. Never replace its mask with a hard-coded index.
if [[ -n ${ROCR_VISIBLE_DEVICES:-} ]]; then
  export SINGULARITYENV_ROCR_VISIBLE_DEVICES="$ROCR_VISIBLE_DEVICES"
fi
unset SINGULARITYENV_HIP_VISIBLE_DEVICES SINGULARITYENV_CUDA_VISIBLE_DEVICES
exec singularity exec --cleanenv --no-home "${binds[@]}" "$image" "$venv/bin/python" "$@"
