#!/usr/bin/env bash
# Task8gpu launches this script with bash; legacy HUGSIM uses zsh.
# Argument order is <cuda_id> <output_dir>; everything else arrives via env.
# Keep the body compatible with both shells: use $0, no arrays.
#
# Required env (exported by run_rcp_benchmark.sh):
#   WM_PYTHON      base python running the arbwam/navsim agent (e.g. /usr/bin/python3)
#   WM_CONFIG      agent yaml (risk_drive_jepa_dit_null_agent.yaml)
#   WM_CHECKPOINT  r27 .ckpt
#   WS_ROOT NAVSIM_ROOT VJEPA_ROOT RCP_ARBWAM_ROOT RCP_PRETRAIN_PT RCP_DIT_LAYERS ...
# Optional: WM_SAVE_VIZ (default 0), WM_DEVICE (default cuda),
#           AD_BASE_LD_LIBRARY_PATH (driver lib path captured before the sim env ran)
set -eu

CUDA_ID="${1:?cuda_id is required}"
OUTPUT="${2:?output_dir is required}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
: "${WM_PYTHON:?Set WM_PYTHON to the base agent python}"
: "${WM_CONFIG:?Set WM_CONFIG to the agent yaml}"
: "${WM_CHECKPOINT:?Set WM_CHECKPOINT to the r27 checkpoint}"
SAVE_VIZ="${WM_SAVE_VIZ:-0}"
DEVICE="${WM_DEVICE:-cuda}"

WS_ROOT="${WS_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
NAVSIM_ROOT="${NAVSIM_ROOT:-${WS_ROOT}/third_party/navsim_v2}"
VJEPA_ROOT="${VJEPA_ROOT:-${WS_ROOT}/third_party/vjepa_v2}"
RCP_ARBWAM_ROOT="${RCP_ARBWAM_ROOT:-${WS_ROOT}/hugsim_runtime}"

# Drop toolkit vars inherited from the simulator env; keep only the driver lib path.
# LD_LIBRARY_PATH outranks a wheel's DT_RUNPATH, so an inherited sim CUDA path would make
# the agent's torch load the wrong libcudart; but losing the driver path yields
# "Found no NVIDIA driver on your system". So: reset, keep driver, prepend the agent env lib.
unset CUDA_HOME CONDA_PREFIX CONDA_DEFAULT_ENV CPATH LIBRARY_PATH
BASE_LD="${AD_BASE_LD_LIBRARY_PATH:-/usr/local/nvidia/lib64}"
ENV_LIB="$(cd "$(dirname "$(dirname "${WM_PYTHON}")")" && pwd)/lib"
export LD_LIBRARY_PATH="${ENV_LIB}:${BASE_LD}"

# Agent import path (matches run_navhard_official_8gpu_eval.sh).
export PYTHONPATH="${WS_ROOT}:${NAVSIM_ROOT}:${VJEPA_ROOT}:${RCP_AGENT_PYTHONPATH:-${PYTHONPATH:-}}"
export VJEPA_ROOT RCP_ARBWAM_ROOT WS_ROOT NAVSIM_ROOT
export VJEPA_SKIP_PRETRAIN_LOAD="${VJEPA_SKIP_PRETRAIN_LOAD:-1}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${NAVSIM_ROOT}}"
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-rcp}"

export CUDA_VISIBLE_DEVICES="${CUDA_ID}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false

echo "[rcp-ad] cuda=${CUDA_ID} output=${OUTPUT}"
echo "[rcp-ad] python=${WM_PYTHON} config=${WM_CONFIG}"
echo "[rcp-ad] checkpoint=${WM_CHECKPOINT} dit_layers=${RCP_DIT_LAYERS:-16} viz=${SAVE_VIZ}"

# Light preflight: a wrong LD_LIBRARY_PATH surfaces here instead of deep inside a .to('cuda').
WM_CKPT="${WM_CHECKPOINT}" WM_CFG="${WM_CONFIG}" "${WM_PYTHON}" - <<'PY' || exit 1
import os, sys, torch
print(f"[preflight] python {sys.version.split()[0]}  torch {torch.__version__}")
print(f"[preflight] cuda available={torch.cuda.is_available()} count={torch.cuda.device_count()}")
if not torch.cuda.is_available():
    raise SystemExit("[preflight] fatal: no CUDA device (check LD_LIBRARY_PATH / driver path)")
print(f"[preflight] device {torch.cuda.get_device_name(0)}")
for label, p in (("config", os.environ["WM_CFG"]), ("checkpoint", os.environ["WM_CKPT"])):
    if not os.path.isfile(p):
        raise SystemExit(f"[preflight] fatal: {label} not found: {p}")
    print(f"[preflight] {label} {os.path.getsize(p)} B  ok")
print("[preflight] ok")
PY

# exec so python replaces this shell: launch_ad.py kills the pid it spawned; without exec the
# shell dies and python is orphaned holding GPU memory (across 436 scenarios those accumulate).
exec "${WM_PYTHON}" -u "${SCRIPT_DIR}/rcp_hugsim_client.py" \
  --output "${OUTPUT}" \
  --config "${WM_CONFIG}" \
  --checkpoint "${WM_CHECKPOINT}" \
  --device "${DEVICE}" \
  --save-viz "${SAVE_VIZ}"
