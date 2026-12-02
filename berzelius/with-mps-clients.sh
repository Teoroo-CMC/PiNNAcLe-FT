#!/bin/bash
# Fixed one-task allocation; distribute its physical cores between clients.
# Usage: with-mps-clients.sh CLIENTS THREADS LOG_DIRECTORY COMMAND [ARG...]
set -euo pipefail
[[ ${SLURM_NTASKS:-} == 1 ]] || { echo 'Request --ntasks=1; this helper forks the clients' >&2; exit 2; }
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/with-mps.sh" /usr/bin/python3 "$script_dir/launch-clients.py" "$@"
