"""Output heads: risk-action trajectory decoder, inverse dynamics, risk scalar."""

import torch
import torch.nn as nn


class ActionDecoder(nn.Module):
    """Decode the future ego (risk) trajectory from predicted future tokens.

    (B, n_fut, n_z, d) -> (B, n_fut, 3) normalized ego-frame (x, y, yaw).
    """

    def __init__(self, d: int = 256, n_heads: int = 8, n_layers: int = 2, n_fut: int = 8):
        super().__init__()
        self.n_fut = n_fut
        self.query = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, n_heads, 4 * d, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.head = nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, n_fut * 3))

    def forward(self, fut_tokens: torch.Tensor) -> torch.Tensor:
        B = fut_tokens.shape[0]
        mem = fut_tokens.flatten(1, 2)                       # (B, n_fut*n_z, d)
        q = self.decoder(self.query.expand(B, -1, -1), mem)  # (B, 1, d)
        return self.head(q[:, 0]).view(B, self.n_fut, 3)


class InverseDynamics(nn.Module):
    """Predict the action between consecutive latent steps from pooled tokens."""

    def __init__(self, d: int = 256, action_dim: int = 3):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, action_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, T, n_z, d) -> (B, T-1, action_dim)"""
        pooled = z.mean(dim=2)
        return self.mlp(torch.cat([pooled[:, :-1], pooled[:, 1:]], dim=-1))


class RiskHead(nn.Module):
    """Per-step risk scalar from pooled risk tokens: (B, T, n_risk, d) -> (B, T)."""

    def __init__(self, d: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, risk_tokens: torch.Tensor) -> torch.Tensor:
        return self.mlp(risk_tokens.mean(dim=2)).squeeze(-1)
