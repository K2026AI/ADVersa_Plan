"""Small dependency-light DiT blocks used by the supervised risk planner.

The layout follows ReCogDrive's LightningDiT: timestep-conditioned adaptive
LayerNorm, alternating self/cross attention, and a zero-initialized AdaLN
modulation path for a stable diffusion warm start.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, frequency_dim: int = 256):
        super().__init__()
        self.frequency_dim = int(frequency_dim)
        self.proj = nn.Sequential(
            nn.Linear(self.frequency_dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        t = timesteps.float()
        half = self.frequency_dim // 2
        freq = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        args = t[:, None] * freq[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.shape[-1] < self.frequency_dim:
            emb = F.pad(emb, (0, self.frequency_dim - emb.shape[-1]))
        return self.proj(emb)


class DiTAttention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, bias: bool = True):
        super().__init__()
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.inner_dim = self.heads * self.head_dim
        self.to_q = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_out = nn.Linear(self.inner_dim, dim, bias=True)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        context = hidden_states if context is None else context
        b, n, _ = hidden_states.shape
        q = self.to_q(hidden_states).view(b, n, self.heads, self.head_dim)
        k = self.to_k(context).view(b, -1, self.heads, self.head_dim)
        v = self.to_v(context).view(b, -1, self.heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, n, self.inner_dim)
        return self.to_out(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        hidden_dim = int(hidden_dim or dim * 4)
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        cross_attention: bool,
        bias: bool = True,
    ):
        super().__init__()
        self.cross_attention = bool(cross_attention)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = DiTAttention(dim, heads, head_dim, bias=bias)
        self.ffn = SwiGLUFFN(dim)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale[:, None, :]) + shift[:, None, :]

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn = (
            self.adaLN_modulation(conditioning).chunk(6, dim=-1)
        )
        x = self._modulate(self.norm1(hidden_states), shift_attn, scale_attn)
        attn = self.attn(x, encoder_hidden_states if self.cross_attention else None)
        hidden_states = hidden_states + gate_attn[:, None, :] * attn
        x = self._modulate(self.norm2(hidden_states), shift_ffn, scale_ffn)
        hidden_states = hidden_states + gate_ffn[:, None, :] * self.ffn(x)
        return hidden_states


class TrajectoryDiT(nn.Module):
    """Trajectory-token DiT with ReCogDrive-style alternating attention."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 8,
        head_dim: int = 32,
        num_layers: int = 8,
        interleave_cross_attention: bool = True,
    ):
        super().__init__()
        self.dim = int(dim)
        self.timestep_encoder = TimestepEmbedding(self.dim)
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    self.dim,
                    num_heads,
                    head_dim,
                    cross_attention=(
                        not interleave_cross_attention or idx % 2 == 1
                    ),
                )
                for idx in range(int(num_layers))
            ]
        )
        self.norm_final = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-6)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(self.dim, 2 * self.dim),
        )
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        conditioning_features: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        conditioning = conditioning_features + self.timestep_encoder(timesteps)
        for block in self.blocks:
            hidden_states = block(hidden_states, conditioning, encoder_hidden_states)
        shift, scale = self.final_modulation(conditioning).chunk(2, dim=-1)
        return self.norm_final(hidden_states) * (1.0 + scale[:, None, :]) + shift[:, None, :]
