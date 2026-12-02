#!/bin/bash
# Internal: executed inside the matching image by setup.sh.
set -euo pipefail
kind=${1:?}; target=${2:?}; repo=${3:?}
[[ ! -e $target ]] || { echo "Environment already exists: $target" >&2; exit 2; }
python3 -m venv --system-site-packages "$target"
if [[ $kind == mace ]]; then
 "$target/bin/python" -m pip install 'torch==2.7.1' 'mace-torch==0.3.15' \
  'ase==3.25.0' 'numpy==1.26.4' 'matscipy==1.1.1' 'torchmetrics==1.4.3'
else
 # TensorFlow 2.15 is supplied by the image; 2.16 removes Estimator.
 "$target/bin/python" -m pip install 'ase==3.25.0' 'click==7.1.2' \
  'PyYAML==6.0.2' 'numpy==1.26.4' 'mock==5.2.0' 'hatchling==1.26.3' 'packaging==24.2'
 "$target/bin/python" -m pip install --no-build-isolation --no-deps \
  'https://github.com/Teoroo-CMC/PiNN/archive/733a3bb4781ee9f290a7cde268eb0a339c9ac267.tar.gz' \
  'https://github.com/yqshao-archive/tips/archive/70316f35189b93d51363f432ca6d095b8e355eec.tar.gz'
 tips_dir=$("$target/bin/python" -c 'import tips,pathlib; print(pathlib.Path(tips.__file__).parent)')
 cp "$repo"/tips_modified/io/*.py "$tips_dir/io/"
 cp "$repo"/tips_modified/cli/*.py "$tips_dir/cli/"
fi
"$target/bin/python" -m pip freeze > "$target/freeze.txt"
