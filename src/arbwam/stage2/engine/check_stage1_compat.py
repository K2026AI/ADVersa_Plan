"""Fail fast when a Stage-1 checkpoint disagrees with the configured skill agent.

``SkillAgent`` sizes ``vis_proj`` / ``out_proj`` / its LoRA adapters from
``QWEN_PATH``'s own config, but a Stage-1 checkpoint stores the hidden size the
model was actually trained with.  Pointing the two at different backbones does
not fail on import: the mismatch only surfaces deep inside ``load_state_dict``
as a wall of per-tensor shape errors, after the full backbone has already been
constructed.  On a single-GPU box that is minutes of wasted work per attempt.

This check reads only the small projection tensors out of the checkpoint and the
model config, so it answers in about a second.

    PYTHONPATH=. python -m arbwam.stage2.engine.check_stage1_compat \\
        --stage1-ckpt arbwam_data/runs/stage1_phaseA/ckpt_e45.pt
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

# Tensors whose shape directly encodes the skill agent's hidden size.
PROBE_KEYS = (
    "skill_agent.out_proj.weight",       # (d, h)
    "skill_agent.query",                 # (1, n_skill, h)
    "skill_agent.vis_proj.0.weight",     # (h, vjepa_dim)
)


def probe_keys(state: dict) -> "dict[str, tuple[int, ...]]":
    out = {}
    for key in PROBE_KEYS:
        if key in state:
            out[key] = tuple(state[key].shape)
    return out


def checkpoint_hidden_size(state: dict) -> "int | None":
    shapes = probe_keys(state)
    if "skill_agent.out_proj.weight" in shapes:
        return int(shapes["skill_agent.out_proj.weight"][1])
    if "skill_agent.query" in shapes:
        return int(shapes["skill_agent.query"][2])
    return None


def configured_hidden_size(qwen_path: str) -> "int | None":
    config = Path(qwen_path) / "config.json"
    if not config.exists():
        return None
    payload = json.loads(config.read_text())
    text = payload.get("text_config", payload)
    value = text.get("hidden_size")
    return int(value) if value else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage1-ckpt", required=True)
    ap.add_argument("--qwen-path", default=os.environ.get("ARBWAM_QWEN_PATH", ""))
    args = ap.parse_args()

    from arbwam.models.skill_agent import QWEN_PATH
    qwen_path = args.qwen_path or str(QWEN_PATH)

    payload = torch.load(args.stage1_ckpt, map_location="cpu", weights_only=False, mmap=True)
    state = payload.get("model", payload.get("state_dict", payload))

    ckpt_h = checkpoint_hidden_size(state)
    cfg_h = configured_hidden_size(qwen_path)

    print(f"[compat] stage1 ckpt : {args.stage1_ckpt}")
    print(f"[compat] skill agent : {qwen_path}")
    print(f"[compat] shapes      : {probe_keys(state)}")
    print(f"[compat] ckpt hidden = {ckpt_h}   configured hidden = {cfg_h}")

    if ckpt_h is None:
        raise SystemExit("[compat] missing skill_agent projection; cannot verify checkpoint")
    if cfg_h is None:
        raise SystemExit(f"[compat] missing hidden_size in {qwen_path}/config.json")
    if ckpt_h != cfg_h:
        print("")
        print("[compat] MISMATCH — this checkpoint cannot load against that agent.")
        print(f"[compat]   checkpoint was trained with hidden_size={ckpt_h}")
        print(f"[compat]   configured agent has hidden_size={cfg_h}")
        print("[compat] Retrain Stage-1 against the configured backbone. "
              "Do not reuse 2B projections for the 8B pipeline.")
        raise SystemExit(1)

    print("[compat] OK — checkpoint and skill agent agree")


if __name__ == "__main__":
    main()
