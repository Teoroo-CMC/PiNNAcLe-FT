#!/bin/bash
# Source before launching Python, or run: bash disable-tf32.sh COMMAND [ARG...]
# Export container overrides as well, including for --cleanenv launches.
export NVIDIA_TF32_OVERRIDE=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_ENABLE_AUTO_MIXED_PRECISION=0
export TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE=0
export APPTAINERENV_NVIDIA_TF32_OVERRIDE=0 SINGULARITYENV_NVIDIA_TF32_OVERRIDE=0
export APPTAINERENV_TF_FORCE_GPU_ALLOW_GROWTH=true SINGULARITYENV_TF_FORCE_GPU_ALLOW_GROWTH=true
export APPTAINERENV_TF_ENABLE_AUTO_MIXED_PRECISION=0 SINGULARITYENV_TF_ENABLE_AUTO_MIXED_PRECISION=0
export APPTAINERENV_TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE=0
export SINGULARITYENV_TF_ENABLE_AUTO_MIXED_PRECISION_GRAPH_REWRITE=0

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    if (( $# == 0 )); then
        echo 'Usage: source disable-tf32.sh OR bash disable-tf32.sh COMMAND [ARG...]' >&2
        exit 2
    fi
    exec "$@"
fi
