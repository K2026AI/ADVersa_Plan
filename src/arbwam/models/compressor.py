"""Token Compressor: pools frozen backbone patch tokens into per-time-step
scene tokens (32) + risk tokens (8) via cross-attention (Perceiver-style).

Gradient isolation: in the query self-attention, scene queries see a detached
copy of risk tokens, so risk-branch losses never shape the scene representation.
"""

import torch
import torch.nn as nn


class CompressorLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn: int):
        super().__init__()
        self.cross = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.n3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Linear(ffn, d))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, n_scene: int) -> torch.Tensor:
        x = q + self.cross(self.n1(q), kv, kv, need_weights=False)[0]
        h = self.n2(x)
        scene, risk = h[:, :n_scene], h[:, n_scene:]
        # scene queries must not receive gradient through risk tokens
        kv_scene = torch.cat([scene, risk.detach()], dim=1)
        out_scene = self.self_attn(scene, kv_scene, kv_scene, need_weights=False)[0]
        out_risk = self.self_attn(risk, h, h, need_weights=False)[0]
        x = x + torch.cat([out_scene, out_risk], dim=1)
        return x + self.ffn(self.n3(x))


class TokenCompressor(nn.Module):
    """(B, T, N_patch, C_in) -> (B, T, n_scene + n_risk, d)"""

    def __init__(self, in_dim: int = 1024, d: int = 256, n_scene: int = 32,
                 n_risk: int = 8, n_layers: int = 2, n_heads: int = 8, ffn: int = 1024):
        super().__init__()
        self.n_scene, self.n_risk = n_scene, n_risk
        self.in_proj = nn.Linear(in_dim, d)
        self.query = nn.Parameter(torch.randn(1, n_scene + n_risk, d) * 0.02)
        self.layers = nn.ModuleList(CompressorLayer(d, n_heads, ffn) for _ in range(n_layers))
        self.out_norm = nn.LayerNorm(d)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        B, T, N, _ = feats.shape
        kv = self.in_proj(feats.flatten(0, 1))          # (B*T, N, d)
        q = self.query.expand(B * T, -1, -1)
        for layer in self.layers:
            q = layer(q, kv, self.n_scene)
        return self.out_norm(q).view(B, T, -1, q.shape[-1])
