"""Conditional block-causal AC-Predictor.

Sequence layout (per sample):
  [ cond(4) | step0: z(40)+action(1) | ... | step7 | step8(fut): mask(40)+action-slot(1) | ... | step15 ]

Attention is block-causal over steps (a token at step i attends to cond and all
tokens at steps <= i). Future z slots are learned mask tokens; future action slots
are either the true action embedding (teacher-forced rollout conditioning) or a
learned [FREE] token (free risk evolution) — chosen per sample.

Time is encoded continuously in seconds (step index * per-sample latent-step
duration `dt`), so clips sampled at different rates share one model and Stage-2
can run on the canonical 0.5 s grid. A per-sample `ctx_len` (<= n_ctx) masks out
the earliest context steps, matching Stage-2 injection where NavSim provides only
a short observation history.
"""

import math

import torch
import torch.nn as nn

TYPE_COND, TYPE_SCENE, TYPE_RISK, TYPE_ACTION = 0, 1, 2, 3
TIME_PERIODS_S = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


class ACPredictor(nn.Module):
    def __init__(self, d: int = 256, n_layers: int = 6, n_heads: int = 8, ffn: int = 1024,
                 n_scene: int = 32, n_risk: int = 8, n_ctx: int = 8, n_fut: int = 8,
                 n_cond: int = 4, action_dim: int = 3):
        super().__init__()
        self.d, self.n_scene, self.n_risk = d, n_scene, n_risk
        self.n_ctx, self.n_fut, self.n_cond = n_ctx, n_fut, n_cond
        self.n_heads = n_heads
        self.n_z = n_scene + n_risk

        self.action_mlp = nn.Sequential(nn.Linear(action_dim, d), nn.GELU(), nn.Linear(d, d))
        self.mask_scene = nn.Parameter(torch.randn(1, 1, n_scene, d) * 0.02)
        self.mask_risk = nn.Parameter(torch.randn(1, 1, n_risk, d) * 0.02)
        self.free_action = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.type_emb = nn.Embedding(4, d)
        self.time_proj = nn.Sequential(nn.Linear(2 * len(TIME_PERIODS_S), d), nn.GELU(), nn.Linear(d, d))

        layer = nn.TransformerEncoderLayer(d, n_heads, ffn, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

        self.register_buffer("attn_mask", self._build_mask(), persistent=False)
        self.register_buffer("type_ids", self._build_type_ids(), persistent=False)
        self.register_buffer("step_ids", self._step_of_tokens(), persistent=False)
        self.register_buffer("time_freqs",
                             2 * math.pi / torch.tensor(TIME_PERIODS_S), persistent=False)

    # ---- static layout helpers -------------------------------------------------
    def _step_of_tokens(self) -> torch.Tensor:
        """step index per token; cond = -1"""
        per_step = self.n_z + 1
        steps = torch.arange(self.n_ctx + self.n_fut).repeat_interleave(per_step)
        return torch.cat([torch.full((self.n_cond,), -1), steps])

    def _build_mask(self) -> torch.Tensor:
        s = self._step_of_tokens()
        q, k = s[:, None], s[None, :]
        allowed = (k <= q) | (k == -1)  # block-causal; cond visible everywhere
        return ~allowed  # True = masked, for nn.MultiheadAttention

    def _build_type_ids(self) -> torch.Tensor:
        per_step = ([TYPE_SCENE] * self.n_scene + [TYPE_RISK] * self.n_risk + [TYPE_ACTION])
        return torch.tensor([TYPE_COND] * self.n_cond + per_step * (self.n_ctx + self.n_fut))

    # ---- forward ---------------------------------------------------------------
    def _time_encoding(self, dt: torch.Tensor) -> torch.Tensor:
        """dt: (B,) latent-step duration in seconds -> (B, S, d); cond tokens sit at t=0."""
        t_sec = self.step_ids.clamp(min=0).float()[None] * dt[:, None]     # (B, S)
        ang = t_sec[..., None] * self.time_freqs                           # (B, S, F)
        return self.time_proj(torch.cat([ang.sin(), ang.cos()], dim=-1))

    def _batch_mask(self, ctx_len: torch.Tensor) -> torch.Tensor:
        """Per-sample mask hiding the earliest (n_ctx - ctx_len) context steps as keys."""
        s = self.step_ids                                                   # (S,)
        ctx_start = (self.n_ctx - ctx_len).view(-1, 1)                      # (B, 1)
        invalid_key = (s[None] >= 0) & (s[None] < ctx_start)                # (B, S)
        mask = self.attn_mask[None] | invalid_key[:, None, :]               # (B, S, S)
        return mask.repeat_interleave(self.n_heads, dim=0)                  # (B*H, S, S)

    def forward(self, z_ctx: torch.Tensor, actions: torch.Tensor,
                teacher_forced: torch.Tensor, cond: torch.Tensor,
                dt: torch.Tensor, ctx_len: "torch.Tensor | None" = None) -> torch.Tensor:
        """
        z_ctx:          (B, n_ctx, n_z, d)   compressed context tokens
        actions:        (B, n_ctx+n_fut, action_dim)  per-step actions (future part
                        only used where teacher_forced is True)
        teacher_forced: (B,) bool — future action slots: True -> real action, False -> [FREE]
        cond:           (B, n_cond, d)
        dt:             (B,) latent-step duration in seconds
        ctx_len:        (B,) long, 1..n_ctx — visible context steps (None = all)
        returns:        (B, n_fut, n_z, d) predicted future tokens
        """
        B = z_ctx.shape[0]
        a = self.action_mlp(actions)                                   # (B, 16, d)
        a_fut = torch.where(teacher_forced.view(B, 1, 1),
                            a[:, self.n_ctx:], self.free_action.expand(B, self.n_fut, -1))

        ctx = torch.cat([z_ctx, a[:, :self.n_ctx, None, :]], dim=2)    # (B, 8, 41, d)
        fut_z = torch.cat([self.mask_scene.expand(B, self.n_fut, -1, -1),
                           self.mask_risk.expand(B, self.n_fut, -1, -1)], dim=2)
        fut = torch.cat([fut_z, a_fut[:, :, None, :]], dim=2)          # (B, 8, 41, d)

        seq = torch.cat([cond, ctx.flatten(1, 2), fut.flatten(1, 2)], dim=1)
        seq = seq + self.type_emb(self.type_ids)[None] + self._time_encoding(dt)

        mask = self.attn_mask if ctx_len is None else self._batch_mask(ctx_len)
        h = self.blocks(seq, mask=mask)
        fut_h = h[:, self.n_cond + self.n_ctx * (self.n_z + 1):]
        fut_h = fut_h.view(B, self.n_fut, self.n_z + 1, self.d)[:, :, : self.n_z]
        return self.out(fut_h)
