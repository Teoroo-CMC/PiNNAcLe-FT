# Copy to a project directory, edit paths, then source it from Bash before Nextflow.
# Keep runtime paths in /scratch/$LUMI_ACCOUNT or /project/$LUMI_ACCOUNT.
export LUMI_ENV_FILE="$(realpath "${BASH_SOURCE[0]}")"
export LUMI_ACCOUNT=project_XXXXXXXXX
export LUMI_ROOT=/scratch/$LUMI_ACCOUNT/$USER/pinnacle
export LUMI_REPO=$LUMI_ROOT/PiNNAcLe-FT
export LUMI_PINN_IMAGE=/appl/local/containers/sif-images/lumi-tensorflow-rocm-6.2.0-python-3.10-tensorflow-2.16.1-horovod-0.28.1.sif
export LUMI_MACE_IMAGE=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
export LUMI_PINN_ENV=$LUMI_ROOT/env/pinn
export LUMI_MACE_ENV=$LUMI_ROOT/env/mace
# Optional source overlays when reusing an existing environment.
export LUMI_PYTHONPATH=
# Optional gzip SquashFS containing the PiNN environment, mounted read-only at
# LUMI_PINN_ENV. Keep that path equal to the environment's original build path.
# See https://docs.lumi-supercomputer.eu/storage/formats/FUSE/
export LUMI_PINN_SQUASHFS=
export LUMI_THREADS=4
export LUMI_CP2K_THREADS=1
export LUMI_CP2K_MODULE=cp2k/2026.1
export NXF_VER=23.10.1
export NXF_HOME=$LUMI_ROOT/cache/nextflow
export NXF_SINGULARITY_CACHEDIR=$LUMI_ROOT/cache/singularity
export SINGULARITY_CACHEDIR=$LUMI_ROOT/cache/singularity
