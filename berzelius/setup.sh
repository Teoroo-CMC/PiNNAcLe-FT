#!/bin/bash
# Run each kind in a CPU compute allocation, after editing/sourcing environment.
# Example: srun -A "$BERZELIUS_ACCOUNT" -p berzelius-cpu -N1 -n1 -c8 \
#   --mem=32G -t 01:00:00 bash "$BERZELIUS_REPO/berzelius/setup.sh" pinn
# Kinds: pinn, mace, cp2k-cpu, cp2k-gpu. Images/envs stay in project storage.
set -euo pipefail
source "${BERZELIUS_ENV_FILE:?}"
kind=${1:?pinn, mace, cp2k-cpu or cp2k-gpu}
case "$kind" in
 pinn) image=$BERZELIUS_PINN_IMAGE; uri=docker://tensorflow/tensorflow:2.15.0-gpu; target=$BERZELIUS_PINN_ENV ;;
 mace) image=$BERZELIUS_MACE_IMAGE; uri=docker://pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime; target=$BERZELIUS_MACE_ENV ;;
 cp2k-cpu) image=$BERZELIUS_CP2K_CPU_IMAGE; uri=docker://cp2k/cp2k:2025.1_mpich_generic_psmp ;;
 cp2k-gpu) image=$BERZELIUS_CP2K_GPU_IMAGE; uri=docker://cp2k/cp2k:2025.1_mpich_generic_cuda_P100_psmp ;;
 *) echo 'Unknown environment kind' >&2; exit 2 ;;
esac
if [[ -n ${target:-} && -e $target ]]; then echo "Environment already exists: $target" >&2; exit 2; fi
mkdir -p "$(dirname "$image")" "$BERZELIUS_ROOT"/{env,cache,tmp}
export APPTAINER_TMPDIR=${TMPDIR:-$BERZELIUS_ROOT/tmp}
export APPTAINER_MKSQUASHFS_PROCS=${SLURM_CPUS_PER_TASK:-4}
if [[ ! -f $image ]]; then apptainer pull "$image" "$uri"; fi
printf '%s\n' "$uri" > "$image.source"
sha256sum "$image" > "$image.sha256"
if [[ $kind == cp2k-* ]]; then exit 0; fi
export APPTAINERENV_PIP_CACHE_DIR=$BERZELIUS_ROOT/cache/pip
project=/proj/$BERZELIUS_ACCOUNT
apptainer exec --cleanenv --bind "$project:$project" "$image" \
 bash "$BERZELIUS_REPO/berzelius/install-python.sh" "$kind" "$target" "$BERZELIUS_REPO"
