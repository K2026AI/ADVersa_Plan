"""Step B — Stage-1 Risk-JEPA risk rollout on NavSim observations (PLAN §3).

Loads the frozen Stage-1 checkpoint and runs the free (non-teacher-forced)
rollout used by eval/demo_stage1.py, adapted to the NavSim short history
(ctx_len=4, dt=0.5 s — both inside the Stage-1 training distribution).

Outputs per scene:
  risk_tokens (8, 8, 256)  predicted future risk tokens (planner conditioning)
  tau_risk    (8, 3)       decoded risk trajectory, NavSim metric ego frame
  risk_curve  (16,)        risk score over ctx+future latent steps
  ignited     bool         quality gate: predicted-future risk rises over the
                           visible context (PLAN: 不点着 -> 丢弃或换卡重试)

The generator stays frozen (PLAN §4.5): everything here is under no_grad and
the outputs are exported as plain numpy — the planner can never backprop
through them.
"""

import numpy as np
import torch

from arbwam.models.risk_jepa import RiskJEPA
from arbwam.stage2.engine.navsim_adapter import (
    NAVSIM_DT, NAVSIM_HISTORY, N_CTX_STEPS, TauCalibration,
    front_cam_clip, history_actions, tau_to_metric)


def _absolutize_cfg_paths(cfg: dict) -> dict:
    """Stage-1 configs store workspace-relative paths (e.g.
    arbwam_data/backbones/...); the engine runs with cwd inside the navsim
    devkit, so rewrite them against WS_ROOT."""
    import os
    ws = os.environ.get("WS_ROOT", os.getcwd())
    w = cfg["backbone"].get("weights", "")
    if w and not os.path.isabs(w):
        cfg["backbone"]["weights"] = os.path.join(ws, w)
    return cfg


class RiskRollout:
    def __init__(self, ckpt_path: str, device: str = "cuda",
                 calib: TauCalibration = TauCalibration(),
                 ignite_margin: float = 0.05):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = _absolutize_cfg_paths(ck["cfg"])
        self.model = RiskJEPA(self.cfg).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.device = device
        self.calib = calib
        self.ignite_margin = ignite_margin
        self.img_hw = tuple(self.cfg["backbone"].get("img_size", (192, 320)))
        self.ckpt_step = ck.get("step")

    # ---------------------------------------------------------------- features
    @torch.no_grad()
    def context_features(self, agent_inputs: list) -> "tuple[torch.Tensor, list, torch.Tensor]":
        """Batch V-JEPA context tokens (also consumed by the card selector).

        Returns (feats_ctx (B, 8, N, 1024), med_steps list of float,
        actions (B, 16, 3)).
        """
        clips, meds, acts = [], [], []
        for ai in agent_inputs:
            clips.append(front_cam_clip(ai, self.img_hw))
            a, med = history_actions(ai)
            acts.append(torch.from_numpy(a))
            meds.append(med)
        frames = torch.stack(clips).to(self.device)             # (B, 3, 16, H, W)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = self.model.backbone(frames.to(torch.bfloat16))
        return feats, meds, torch.stack(acts).to(self.device)

    # ---------------------------------------------------------------- rollout
    @torch.no_grad()
    def rollout(self, feats_ctx: torch.Tensor, med_steps: list, acts: torch.Tensor,
                skill_texts: list, null_mask: "list[bool] | None" = None,
                cond_embed: "torch.Tensor | None" = None) -> list:
        """feats_ctx/acts from context_features (subsettable with the same index
        list); skill_texts per sample (card risk_evolution text; ignored where
        null_mask is True).

        cond_embed: optional (B, n_skill, d) direct conditioning from a codebook
        bank (Cond.embed). When given it bypasses the Qwen text path inside the
        SkillAgent; skill_texts may then be dummy placeholders. Text and embed
        banks are never mixed in one call (a bank's provider is homogeneous)."""
        B = feats_ctx.shape[0]
        drop = torch.tensor(null_mask or [False] * B, device=self.device)
        dt = torch.full((B,), NAVSIM_DT, device=self.device)
        ctx_len = torch.full((B,), NAVSIM_HISTORY, dtype=torch.long, device=self.device)
        free = torch.zeros(B, dtype=torch.bool, device=self.device)
        ce = cond_embed.to(self.device) if cond_embed is not None else None

        with torch.autocast("cuda", dtype=torch.bfloat16):
            z_ctx = self.model.compressor(feats_ctx)
            cond = self.model.skill_agent(feats_ctx, skill_texts, drop, cond_embed=ce)
            pred = self.model.predictor(z_ctx, acts, free, cond, dt, ctx_len)
            tau = self.model.action_decoder(pred)
            n_risk = self.model.n_risk
            r = self.model.risk_head(
                torch.cat([z_ctx[:, :, -n_risk:], pred[:, :, -n_risk:]], dim=1))

        out = []
        for i in range(B):
            curve = r[i].float().cpu().numpy()
            # gate: predicted-future risk must rise above the VISIBLE context
            ctx_r = curve[N_CTX_STEPS - NAVSIM_HISTORY:N_CTX_STEPS]
            ignited = bool(curve[N_CTX_STEPS:].max() - ctx_r.mean() > self.ignite_margin)
            out.append({
                "risk_tokens": pred[i, :, -self.model.n_risk:].float().cpu()
                                   .numpy().astype(np.float16),      # (8, 8, 256)
                "tau_risk": tau_to_metric(tau[i].float().cpu().numpy(),
                                          med_steps[i], self.calib),  # (8, 3) metric
                "tau_risk_norm": tau[i].float().cpu().numpy(),
                "risk_curve": curve,                                  # (16,)
                "ignited": ignited,
                "med_step_m": med_steps[i],
            })
        return out

