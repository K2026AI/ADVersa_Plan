#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
profile=${1:?null or reflection}
shift
export RCP_ARBWAM_ROOT="$ADVERSA_ROOT/hugsim_runtime"
export HUGSIM_ROOT="${HUGSIM_ROOT:-$ADVERSA_ROOT/third_party/HUGSIM}"
export HUGSIM_DATA_ROOT="${HUGSIM_DATA_ROOT:-$DATA_ROOT/HugSim}"
export HUGSIM_SCENARIO_ROOT="$ADVERSA_ROOT/third_party/WA-JEPA/close_loop/configs/benchmark"
export SIM_PYTHON="${SIM_PYTHON:-$(command -v python)}"
export WM_PYTHON="${WM_PYTHON:-$(command -v python)}"
export WAJEPA_ROOT="$ADVERSA_ROOT/third_party/WA-JEPA"
export NAVSIM_ROOT="$ADVERSA_ROOT/third_party/navsim_v2"
export VJEPA_ROOT="$ADVERSA_ROOT/third_party/vjepa_v2"
export WM_CHECKPOINT="$PLANNER_CKPT" RCP_PRETRAIN_PT="$PLANNER_CKPT"
export RCP_STAGE1_CKPT="$STAGE1_CKPT" RCP_SKILL_BANK_PATH="$SKILL_BANK_PATH"
export RCP_GATE_MIN_RISE="${RCP_GATE_MIN_RISE:-3.2}"
export RCP_INJECTION_POLICY="${RCP_INJECTION_POLICY:-threshold}"
export RCP_GENERATOR_PROFILE="${RCP_GENERATOR_PROFILE:-base_greedy}"
if [[ "$profile" == reflection && -z "${RCP_TUNING_CONFIG_JSON:-}" ]]; then
  export RCP_TUNING_CONFIG_JSON="$(cat "$ADVERSA_ROOT/configs/hugsim_reflection.json")"
fi
export GSPLAT_SRC="$ADVERSA_ROOT/third_party/hugsim_extensions/HUGSIM_splat-src"
export SIMPLE_KNN_SRC="$ADVERSA_ROOT/third_party/hugsim_extensions/simple-knn-patched"
export TINYCUDANN_SRC="$ADVERSA_ROOT/third_party/hugsim_extensions/tiny-cuda-nn-master"
export PYTHONPATH="$ADVERSA_ROOT/hugsim:$ADVERSA_ROOT/third_party/trajdata:$RCP_ARBWAM_ROOT:$NAVSIM_ROOT:$VJEPA_ROOT:$ADVERSA_ROOT/third_party/nuplan"
export PARALLEL_ROOT="${PARALLEL_ROOT:-$ADVERSA_ROOT/outputs/hugsim}"
exec bash "$ADVERSA_ROOT/hugsim/run_task8gpu_mode.sh" "$profile" "${1:-run}"
