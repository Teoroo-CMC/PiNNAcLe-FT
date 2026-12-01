#!/bin/bash
# PiNN requires Estimator, absent from TensorFlow 2.16. The base image supplies
# ROCm libraries; the project environment supplies TensorFlow-ROCm 2.15.1.
# The pinned PiNN source includes legacy optimizer compatibility and the fix
# preventing stale forces after a geometry change. TIPS is pinned and then
# overlaid with this repository's readers. MACE uses Python 3.12 from its image.
# Run INSIDE the matching image. Existing environments are intentionally refused.
set -euo pipefail
source "${LUMI_ENV_FILE:?}"
export PIP_CACHE_DIR=$LUMI_ROOT/cache/pip
export CONDA_PKGS_DIRS=$LUMI_ROOT/cache/conda
export PYTHONNOUSERSITE=1
kind=${1:?pinn or mace}
case "$kind" in
  pinn)
    target=$LUMI_PINN_ENV
    [[ ! -e $target ]] || { echo "Already exists: $target" >&2; exit 2; }
    /opt/miniconda3/bin/conda create -y --override-channels -c conda-forge -p "$target" python=3.9 pip
    "$target/bin/python" -m pip install 'tensorflow-rocm==2.15.1' \
      -f https://repo.radeon.com/rocm/manylinux/rocm-rel-6.2/ \
      'ase==3.25.0' 'click==7.1.2' 'PyYAML==6.0.2' 'numpy==1.26.4'
    "$target/bin/python" -m pip install --no-deps \
      'git+https://github.com/Teoroo-CMC/PiNN.git@733a3bb4781ee9f290a7cde268eb0a339c9ac267' \
      'git+https://github.com/yqshao-archive/tips.git@70316f35189b93d51363f432ca6d095b8e355eec'
    tips_dir=$("$target/bin/python" -c 'import tips, pathlib; print(pathlib.Path(tips.__file__).parent)')
    cp "$LUMI_REPO"/tips_modified/io/*.py "$tips_dir/io/"
    cp "$LUMI_REPO"/tips_modified/cli/*.py "$tips_dir/cli/"
    ;;
  mace)
    target=$LUMI_MACE_ENV
    [[ ! -e $target ]] || { echo "Already exists: $target" >&2; exit 2; }
    python -m venv --system-site-packages "$target"
    "$target/bin/python" -m pip install 'mace-torch==0.3.15' 'ase==3.25.0' \
      'numpy==1.26.4' 'matscipy==1.1.1' 'torchmetrics==1.4.3' 'torch==2.7.1'
    ;;
  *) echo 'Expected pinn or mace' >&2; exit 2 ;;
esac
"$target/bin/python" -m pip freeze > "$target/freeze.txt"
