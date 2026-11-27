#!/usr/bin/env bash
# Shared implementation for the four independent task-machine entrypoints.
set -euo pipefail
RCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:?Usage: run_task8gpu_mode.sh null|risk|ttt|reflection [run|plan|check|report]}"
shift
case "${mode}" in null|risk|ttt|reflection) ;; *) echo "Invalid mode: ${mode}" >&2; exit 2 ;; esac
export MODES="${mode}"
# Use the same RUN_TAG across the four tasks; each task still owns its own root.
export RUN_TAG="${RUN_TAG:-adversa_plan}"
if [[ ! "${RUN_TAG}" =~ ^[a-zA-Z0-9_.-]+$ ]] || [[ "${RUN_TAG}" == . || "${RUN_TAG}" == .. ]]; then
    echo "RUN_TAG must be a simple directory name" >&2
    exit 2
fi
export PARALLEL_ROOT="${PARALLEL_ROOT:-${RCP_DIR}/outputs/task8gpu_parallel_${RUN_TAG}}"
export SUITE_ROOT="${SUITE_ROOT:-${PARALLEL_ROOT}/${mode}_job}"
export EXPECT_GPUS="${EXPECT_GPUS:-8}"
# Leave headroom for large scenes. Explicit NULL_PER_GPU=4 enables 32 workers.
export NULL_PER_GPU="${NULL_PER_GPU:-2}"
export RISK_PER_GPU="${RISK_PER_GPU:-1}"
export CANARY="${CANARY:-1}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${SUITE_ROOT}/cache/torch_extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SUITE_ROOT}/cache/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${SUITE_ROOT}/cache/cuda}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SUITE_ROOT}/cache/matplotlib}"
exec bash "${RCP_DIR}/run_task8gpu_suite.sh" "${1:-run}"
