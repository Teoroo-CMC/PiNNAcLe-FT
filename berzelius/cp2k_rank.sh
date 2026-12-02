#!/bin/bash
set -euo pipefail
rank=${PMI_RANK:?Missing container MPI rank}
threads=${OMP_NUM_THREADS:?}
IFS=, read -ra cores <<< "$BERZELIUS_CPU_LIST"
start=$((rank * threads))
(( start + threads <= ${#cores[@]} )) || exit 2
mask=$(IFS=,; echo "${cores[*]:start:threads}")
binary=/opt/cp2k/exe/local/cp2k.psmp
if [[ -x /opt/cp2k/exe/local_cuda/cp2k.psmp ]]; then binary=/opt/cp2k/exe/local_cuda/cp2k.psmp; fi
exec taskset -c "$mask" "$binary" "$@"
