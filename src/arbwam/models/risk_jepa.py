"""Risk-JEPA: assembly of frozen backbone + compressor + condition encoder +
conditional AC-Predictor + heads, with an EMA target compressor and all Phase-A
losses (Phase-B loss hooks wired with zero default weights)."""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import build_backbone
from .compressor import TokenCompressor
from .heads import ActionDecoder, InverseDynamics, RiskHead
from .predictor import ACPredictor
from .skill_agent import SkillAgent


class RiskJEPA(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        d = m["d_model"]
        self.n_ctx, self.n_fut = m["n_ctx"], m["n_fut"]

        self.backbone = build_backbone(cfg["backbone"])
        self.compressor = TokenCompressor(
            in_dim=self.backbone.embed_dim, d=d, n_scene=m["n_scene"], n_risk=m["n_risk"],
            n_layers=m["compressor_layers"], n_heads=m["n_heads"], ffn=m["ffn"])
        self.target_compressor = copy.deepcopy(self.compressor)
        for p in self.target_compressor.parameters():
            p.requires_grad = False

        self.skill_agent = SkillAgent(
            vjepa_dim=self.backbone.embed_dim, d=d,
            n_skill_tokens=m.get("n_skill_tokens", 4),
            n_visual_keep=m.get("n_visual_keep", 64),
            max_text_len=m.get("max_text_len", 384),
            lora=cfg.get("qwen_lora"))
        self.predictor = ACPredictor(
            d=d, n_layers=m["predictor_layers"], n_heads=m["n_heads"], ffn=m["ffn"],
            n_scene=m["n_scene"], n_risk=m["n_risk"], n_ctx=self.n_ctx, n_fut=self.n_fut,
            n_cond=self.skill_agent.n_tokens)
        self.action_decoder = ActionDecoder(d=d, n_heads=m["n_heads"], n_fut=self.n_fut)
        self.idm = InverseDynamics(d=d)
        self.risk_head = RiskHead(d=d)

        self.loss_w = cfg["loss"]
        self.n_risk = m["n_risk"]
        self._neg_margin = float(cfg["loss"].get("neg_margin", 0.0))

    # ------------------------------------------------------------------ EMA
    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        for p, tp in zip(self.compressor.parameters(), self.target_compressor.parameters()):
            tp.lerp_(p, 1.0 - momentum)

    # ------------------------------------------------------------------ forward
    def forward(self, batch: dict) -> dict:
        """batch keys:
        frames        (B, 3, 32, H, W) float [0,1]  (16 ctx + 16 fut frames)
        actions       (B, 16, 3)   per latent step
        traj_target   (B, 8, 3)    normalized future ego trajectory
        phase         (B, 16)      0 normal / 1 precursor / 2 critical per latent step
        dt            (B,) float   latent-step duration in seconds
        ctx_len       (B,) long    visible context steps (2..8)
        skill_text    list[str]    skill-card condition text per sample
        mismatch      (B,) bool    wrong-group card on benign window (negative)
        cond_drop (B,) bool, teacher_forced (B,) bool
        """
        frames, actions = batch["frames"], batch["actions"]
        T = frames.shape[2]
        half = T // 2

        feats_ctx = self.backbone(frames[:, :, :half])            # (B, 8, N, C) LoRA-adapted
        z_ctx = self.compressor(feats_ctx)                        # (B, 8, 40, d)
        with torch.no_grad():
            feats_fut = self.backbone(frames[:, :, half:])
            z_tgt = F.layer_norm(self.target_compressor(feats_fut),
                                 (self.compressor.query.shape[-1],))

        # risk skill = Qwen agent reading the (already-extracted) V-JEPA context
        # tokens + candidate cause text; no pixel re-encoding
        cond = self.skill_agent(feats_ctx, batch["skill_text"], batch["cond_drop"])
        pred = self.predictor(z_ctx, actions, batch["teacher_forced"], cond,
                              batch["dt"], batch.get("ctx_len"))

        losses = {}
        losses["jepa"] = (pred - z_tgt).abs().mean()
        tau = self.action_decoder(pred)
        losses["act"] = (tau - batch["traj_target"]).abs().mean()
        losses["idm"] = F.smooth_l1_loss(self.idm(z_ctx), actions[:, : self.n_ctx - 1])

        # risk monotonicity over context+predicted risk tokens (phase-B weight, default 0)
        risk_tokens = torch.cat([z_ctx[:, :, -self.n_risk:], pred[:, :, -self.n_risk:]], dim=1)
        r_score = self.risk_head(risk_tokens)                     # (B, 16)
        losses["mono"] = self._mono_loss(r_score, batch["phase"])

        # mismatch negatives: wrong-group card injected over a benign window ->
        # predicted risk must stay flat/low; this is what lets Stage-2 read
        # "skill fits the scene" off the model's risk response
        mm = batch["mismatch"]
        if mm.any():
            losses["neg"] = F.relu(r_score[mm] - self._neg_margin).mean()
        else:
            losses["neg"] = r_score.new_zeros(())

        total = sum(self.loss_w[k] * v for k, v in losses.items())
        with torch.no_grad():
            copy_last = (z_ctx[:, -1:].expand_as(z_tgt) - z_tgt).abs().mean()
            matched = ~mm
            metrics = {
                "loss": total.detach(),
                "jepa_copy_last": copy_last,
                "pred_std": pred.float().std(),
                "tgt_std": z_tgt.float().std(),
                "risk_gap": (r_score[batch["phase"] == 2].float().mean()
                             - r_score[batch["phase"] == 0].float().mean()),
                # matched-vs-mismatch injection response on predicted-future risk
                "inject_gap": (r_score[matched, self.n_ctx:].float().mean()
                               - (r_score[mm, self.n_ctx:].float().mean()
                                  if mm.any() else r_score.new_zeros(()))),
            }
        return {"total": total, "losses": losses, "metrics": metrics,
                "tau": tau, "risk_score": r_score}

    @staticmethod
    def _mono_loss(r: torch.Tensor, phase: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
        """pairwise ranking within each sample: higher phase -> higher risk score."""
        diff_p = phase[:, :, None] - phase[:, None, :]           # (B, T, T)
        viol = F.relu(margin + r[:, :, None] - r[:, None, :])    # want r_j > r_i where p_j > p_i
        mask = (diff_p < 0).float()
        return (viol * mask).sum() / mask.sum().clamp(min=1.0)
