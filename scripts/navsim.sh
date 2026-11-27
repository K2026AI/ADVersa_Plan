#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
benchmark=${1:?v1, v2 or hard}
profile=${2:?null or reflection}
shift 2
if [[ "$benchmark" == v1 ]]; then
  export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$ADVERSA_ROOT/third_party/navsim_v1}"
  export VJEPA_ROOT="${VJEPA_ROOT:-$ADVERSA_ROOT/third_party/navsim_v1}"
else
  export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$ADVERSA_ROOT/third_party/navsim_v2}"
  export VJEPA_ROOT="${VJEPA_ROOT:-$ADVERSA_ROOT/third_party/vjepa_v2}"
fi
export PYTHONPATH="$ADVERSA_ROOT/tools:$ARBWAM_EVAL_SRC:$NAVSIM_DEVKIT_ROOT:$VJEPA_ROOT:$ADVERSA_ROOT/third_party/nuplan"
exec "${PYTHON:-python}" "$ADVERSA_ROOT/tools/navsim_eval.py" "$benchmark" "$profile" "$@"

