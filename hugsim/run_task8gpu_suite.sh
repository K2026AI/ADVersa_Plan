#!/usr/bin/env bash
# Mirrored development environment, 8 NVIDIA GPUs. See TASK8GPU.zh-CN.md.
set -euo pipefail
RCP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WS_ROOT="${WS_ROOT:-$(cd "${RCP_DIR}/.." && pwd)}"
export DATA_ROOT="${DATA_ROOT:-${WS_ROOT}/public}"
export HUGSIM_ROOT="${HUGSIM_ROOT:-${WS_ROOT}/third_party/HUGSIM}"
export HUGSIM_DATA_ROOT="${HUGSIM_DATA_ROOT:-${DATA_ROOT}/HugSim}"
export SIM_PYTHON="${SIM_PYTHON:-$(command -v python)}"
export WM_PYTHON="${WM_PYTHON:-$(command -v python)}"
export WAJEPA_ROOT="${WAJEPA_ROOT:-${WS_ROOT}/third_party/WA-JEPA}"
export NAVSIM_ROOT="${NAVSIM_ROOT:-${WS_ROOT}/third_party/navsim_v2}"
export VJEPA_ROOT="${VJEPA_ROOT:-${WS_ROOT}/third_party/vjepa_v2}"
export RCP_ARBWAM_ROOT="${RCP_ARBWAM_ROOT:-${WS_ROOT}/hugsim_runtime}"
if [[ -z "${WM_CHECKPOINT:-}" ]]; then
  WM_CHECKPOINT="$("${WM_PYTHON}" "${RCP_DIR}/../tools/asset_paths.py" --root "${WS_ROOT}")"
fi
export WM_CHECKPOINT
export RCP_PRETRAIN_PT="${RCP_PRETRAIN_PT:-${WM_CHECKPOINT}}"
export RCP_STAGE1_CKPT="${RCP_STAGE1_CKPT:-${WS_ROOT}/weights/cmvp.pt}"
export RCP_SKILL_BANK_PATH="${RCP_SKILL_BANK_PATH:-${WS_ROOT}/assets/crash_memory/risk_memory_r2.json}"
export ARBWAM_QWEN_PATH="${ARBWAM_QWEN_PATH:-${DATA_ROOT}/LLL_DATA/Qwen8b}"
export CRASH_ANNO_ROOT="${CRASH_ANNO_ROOT:-${WS_ROOT}/assets/crash_annotations}"
export HD_MAP_PATH="${HD_MAP_PATH:-${HUGSIM_DATA_ROOT}/nusc_map_cache}"
export HD_MAP_VERSION="${HD_MAP_VERSION:-nusc_trainval}"
export MODES="${MODES:-null reflection}"
export DATASETS="${DATASETS:-nuscenes kitti360 waymo pandaset}"
export EXPECT_GPUS="${EXPECT_GPUS:-8}"
export NULL_PER_GPU="${NULL_PER_GPU:-4}"
export RISK_PER_GPU="${RISK_PER_GPU:-1}"
export SUITE_ROOT="${SUITE_ROOT:-${WS_ROOT}/outputs/hugsim}"
export REBUILD_EXTENSIONS="${REBUILD_EXTENSIONS:-auto}"
export ILQR_MAX_ITERATIONS="${ILQR_MAX_ITERATIONS:-100}"
# 0 disables the wall-clock cutoff; convergence or iteration count ends a solve.
export ILQR_MAX_SOLVE_TIME_S="${ILQR_MAX_SOLVE_TIME_S:-0}"
export RCP_EVAL_SEED="${RCP_EVAL_SEED:-0}"
export RCP_DIT_LAYERS="${RCP_DIT_LAYERS:-16}"
export DIT_DEPLOY_ETA="${DIT_DEPLOY_ETA:-0}"
export DIT_SAMPLING_NOISE_FLOOR="${DIT_SAMPLING_NOISE_FLOOR:-0}"
export RCP_GATE_MIN_RISE="${RCP_GATE_MIN_RISE:-3.2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-rcp-task8gpu}"
export PYTHONPATH="${WS_ROOT}:${NAVSIM_ROOT}:${VJEPA_ROOT}:${PYTHONPATH:-}"
command="${1:-run}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then command=plan; fi
exec "${WM_PYTHON}" "${RCP_DIR}/task8gpu_suite.py" "${command}"
