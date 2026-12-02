# Copy this file into project storage, edit paths, then source it from Bash.
export BERZELIUS_ENV_FILE="$(realpath "${BASH_SOURCE[0]}")"
export BERZELIUS_ACCOUNT=berzelius-YYYY-NNN
export BERZELIUS_ROOT=/proj/$BERZELIUS_ACCOUNT/users/$USER/pinnacle
export BERZELIUS_REPO=$BERZELIUS_ROOT/PiNNAcLe-FT
export BERZELIUS_PINN_IMAGE=$BERZELIUS_ROOT/images/pinn.sif
export BERZELIUS_MACE_IMAGE=$BERZELIUS_ROOT/images/mace.sif
export BERZELIUS_PINN_ENV=$BERZELIUS_ROOT/env/pinn
export BERZELIUS_MACE_ENV=$BERZELIUS_ROOT/env/mace
export BERZELIUS_PINN_PYTHONPATH=
export BERZELIUS_MACE_PYTHONPATH=
export BERZELIUS_CP2K_CPU_IMAGE=$BERZELIUS_ROOT/images/cp2k-cpu.sif
export BERZELIUS_CP2K_GPU_IMAGE=$BERZELIUS_ROOT/images/cp2k-gpu.sif
export BERZELIUS_THREADS=4
export BERZELIUS_CP2K_THREADS=16
# Optional existing directory, mounted read-only as /cp2k-data inside CP2K.
# This avoids CP2K dispersion filename length limits on deep project paths.
export BERZELIUS_CP2K_DATA=
export NXF_VER=23.10.1
export NXF_HOME=$BERZELIUS_ROOT/cache/nextflow
export APPTAINER_CACHEDIR=$BERZELIUS_ROOT/cache/apptainer
