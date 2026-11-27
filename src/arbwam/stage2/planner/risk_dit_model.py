"""Risk-conditioned supervised diffusion planner.

This module keeps the existing Drive-JEPA visual/status/risk-memory path and
replaces only the direct trajectory MLP with a ReCogDrive-style trajectory DiT
and DDIM sampler.  PDMS is intentionally absent from this first-stage model;
it is an external evaluation metric and will be used by the later RL stage.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
from torch import nn

from arbwam.stage2.planner.drive_jepa_pf_compat import DriveJEPAModel
from arbwam.stage2.planner.dit_blocks import TrajectoryDiT


N_RISK_MEM = 8
D_RISK = 256


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_dim: int):
        super().__init__()
        self.action = nn.Linear(action_dim, hidden_dim)
        self.time = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim * 2, hidden_dim)
        self.act = nn.SiLU()

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        b, t, _ = actions.shape
        half = self.time.in_features // 2
        freq = torch.exp(
            -np.log(10000.0)
            * torch.arange(half, device=actions.device, dtype=actions.dtype)
            / max(half - 1, 1)
        )
        args = timesteps.float()[:, None] * freq[None]
        time = torch.cat([args.sin(), args.cos()], dim=-1)
        if time.shape[-1] < self.time.in_features:
            time = torch.nn.functional.pad(time, (0, self.time.in_features - time.shape[-1]))
        time = self.time(time).to(dtype=actions.dtype)[:, None, :].expand(-1, t, -1)
        return torch.nn.functional.silu(self.out(torch.cat([self.action(actions), time], dim=-1)))


class RiskDriveJEPADiTModel(DriveJEPAModel):
    """Drive-JEPA scene encoder followed by a risk-conditioned trajectory DiT."""

    is_diffusion_planner = True

    def __init__(
        self,
        *args,
        num_modes: int = 1,
        dit_dim: int = 256,
        dit_heads: int = 8,
        dit_head_dim: int = 32,
        dit_layers: int = 8,
        diffusion_train_timesteps: int = 100,
        num_inference_steps: int = 5,
        use_scene_residual: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # The parent owns the legacy direct-regression head. It is not part of
        # the diffusion graph and must not remain trainable: DDP would otherwise
        # see parameters that are unused on every forward pass.
        del self._trajectory_head
        if self._keyval_embedding.embedding_dim != D_RISK:
            raise ValueError("risk DiT expects tf_d_model=256 to match risk tokens")
        if int(num_modes) < 1:
            raise ValueError("num_modes must be >= 1")
        self.num_modes = int(num_modes)
        self.action_horizon = int(self._query_embedding.num_embeddings)
        self.dit_dim = int(dit_dim)
        self.diffusion_train_timesteps = int(diffusion_train_timesteps)
        self.num_inference_steps = int(num_inference_steps)
        if self.dit_dim != D_RISK:
            raise ValueError("first risk DiT implementation requires dit_dim=256")

        self.risk_proj = nn.Linear(D_RISK, D_RISK)
        self.risk_pos = nn.Embedding(N_RISK_MEM, D_RISK)
        self.null_risk = nn.Parameter(torch.zeros(1, N_RISK_MEM, D_RISK))
        nn.init.zeros_(self.risk_proj.weight)
        nn.init.zeros_(self.risk_proj.bias)
        nn.init.zeros_(self.risk_pos.weight)

        self.dit = TrajectoryDiT(
            dim=self.dit_dim,
            num_heads=dit_heads,
            head_dim=dit_head_dim,
            num_layers=dit_layers,
            interleave_cross_attention=True,
        )
        self.action_encoder = ActionEncoder(3, self.dit_dim)
        self.action_position = nn.Parameter(
            torch.zeros(1, self.action_horizon, self.dit_dim)
        )
        nn.init.normal_(self.action_position, mean=0.0, std=0.02)
        self.context_projection = nn.Linear(2 * D_RISK, self.dit_dim)
        self.action_decoder = nn.Sequential(
            nn.LayerNorm(self.dit_dim),
            nn.Linear(self.dit_dim, self.dit_dim),
            nn.SiLU(),
            nn.Linear(self.dit_dim, 3),
        )

        # Residual connection: pool backbone features (B,128,256) -> (B,8,256)
        # and add to scene_tokens so backbone scene information is preserved
        # even if the transformer loses it.
        self.use_scene_residual = bool(use_scene_residual)
        if self.use_scene_residual:
            self.scene_residual_queries = nn.Parameter(
                torch.randn(1, self.action_horizon, D_RISK) * 0.02
            )
            self.scene_residual_attn = nn.MultiheadAttention(
                D_RISK, num_heads=8, batch_first=True
            )
            self.scene_residual_norm = nn.LayerNorm(D_RISK)

        betas = self._cosine_beta_schedule(self.diffusion_train_timesteps)
        alphas = 1.0 - betas
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, dim=0))

    @staticmethod
    def _cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
        ac = torch.cos(((x / timesteps) + s) / (1.0 + s) * np.pi * 0.5) ** 2
        ac = ac / ac[0]
        return (1.0 - ac[1:] / ac[:-1]).clamp(0.0001, 0.999).float()

    @staticmethod
    def norm_trajectory(trajectory: torch.Tensor) -> torch.Tensor:
        x = 2.0 * (trajectory[..., 0:1] + 1.57) / 66.74 - 1.0
        y = 2.0 * (trajectory[..., 1:2] + 19.68) / 42.0 - 1.0
        heading = 2.0 * (trajectory[..., 2:3] + 1.67) / 3.53 - 1.0
        return torch.cat([x, y, heading], dim=-1)

    @staticmethod
    def denorm_trajectory(trajectory: torch.Tensor) -> torch.Tensor:
        x = (trajectory[..., 0:1] + 1.0) / 2.0 * 66.74 - 1.57
        y = (trajectory[..., 1:2] + 1.0) / 2.0 * 42.0 - 19.68
        heading = (trajectory[..., 2:3] + 1.0) / 2.0 * 3.53 - 1.67
        return torch.cat([x, y, heading], dim=-1)

    def _risk_memory(self, batch_size, risk_tokens, has_risk, risk_scale, device, dtype):
        null = (self.null_risk + self.risk_pos.weight[None]).expand(batch_size, -1, -1)
        if risk_tokens is None:
            return null.to(dtype)
        pooled = risk_tokens.detach().to(dtype).mean(dim=2)
        mem = self.risk_proj(pooled) + self.risk_pos.weight[None]
        if hasattr(self, "test_time_adapter"):
            mem = mem + self.test_time_adapter(mem)
        if risk_scale is not None:
            scale = torch.as_tensor(risk_scale, device=device, dtype=dtype)
            if scale.ndim == 0:
                scale = scale.expand(batch_size)
            mem = null.to(dtype) + scale.view(batch_size, 1, 1) * (mem - null.to(dtype))
        if has_risk is None:
            return mem
        return torch.where(has_risk.view(batch_size, 1, 1).bool(), mem, null.to(dtype))

    def install_test_time_adapter(self, bottleneck=32):
        """Runtime-only residual; old training checkpoints remain compatible.

        Null conditioning bypasses this module entirely. TTT can therefore
        change risk-conditioned final plans without changing the null policy.
        """
        if not hasattr(self, "test_time_adapter"):
            self.requires_grad_(False)
            adapter = nn.Sequential(
                nn.LayerNorm(D_RISK), nn.Linear(D_RISK, int(bottleneck)),
                nn.SiLU(), nn.Linear(int(bottleneck), D_RISK),
            ).to(device=self.risk_proj.weight.device, dtype=self.risk_proj.weight.dtype)
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            self.test_time_adapter = adapter
        self.test_time_adapter.requires_grad_(True)
        return self.test_time_adapter

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the frozen V-JEPA feature extractor deterministic when the
        # diffusion head enters train mode.
        if mode and self.freeze_encoder:
            self.image_encoder.eval()
        return self

    def encode_context(
        self,
        camera_feature: torch.Tensor,
        status_feature: torch.Tensor,
        risk_tokens: Optional[torch.Tensor] = None,
        has_risk: Optional[torch.Tensor] = None,
        risk_scale: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = camera_feature.shape[0]
        height, width = camera_feature.shape[-2:]
        nframes = camera_feature.shape[2]
        if nframes != self._history_frames:
            raise ValueError(
                f"model was built for {self._history_frames} history frames, "
                f"but received {nframes}"
            )
        from einops import rearrange

        camera_feature = rearrange(camera_feature, "B C S H W -> (B S) C H W")
        camera_feature = self.transform(camera_feature)
        camera_feature = rearrange(camera_feature, "(B S) C H W -> B C S H W", S=nframes)
        if self.freeze_encoder:
            with torch.no_grad():
                img_feat = self.image_encoder(camera_feature)
        else:
            img_feat = self.image_encoder(camera_feature)
        patch_h, patch_w = height // 16, width // 16
        temporal = max(nframes // 2, 1)
        img_feat = rearrange(
            img_feat, "B (T H W) D -> B T H W D",
            T=temporal, H=patch_h, W=patch_w,
        )
        if self.temporal_pool_mode == "mean":
            img_feat = rearrange(img_feat.mean(dim=1), "B H W D -> B D H W")
            img_feat = self.avg_pool(img_feat).flatten(-2, -1).permute(0, 2, 1)
        else:
            img_feat = rearrange(img_feat, "B T H W D -> (B T) D H W")
            img_feat = self.avg_pool(img_feat)
            img_feat = rearrange(
                img_feat, "(B T) D H W -> B (T H W) D",
                B=batch_size, T=temporal,
            )
        img_feat = self.image_fc(img_feat.clone())

        status_encoding = self._status_encoding(status_feature)
        visual_memory = torch.cat([img_feat, status_encoding[:, None]], dim=1)
        visual_memory = visual_memory + self._keyval_embedding.weight[None]
        risk_memory = self._risk_memory(
            batch_size,
            risk_tokens,
            has_risk,
            risk_scale,
            visual_memory.device,
            visual_memory.dtype,
        )
        memory = torch.cat([visual_memory, risk_memory], dim=1)
        query = self._query_embedding.weight[None].repeat(batch_size, 1, 1)
        scene_tokens = self._transformer(src=memory, tgt=query)

        # Residual connection: pool backbone features (B,128,256) -> (B,8,256)
        # and add to scene_tokens so backbone scene information is preserved.
        if self.use_scene_residual:
            residual = self.scene_residual_attn(
                self.scene_residual_queries.expand(batch_size, -1, -1), img_feat, img_feat
            )[0]
            scene_tokens = scene_tokens + self.scene_residual_norm(residual)

        conditioning = self.context_projection(
            torch.cat([scene_tokens.mean(dim=1), risk_memory.mean(dim=1)], dim=-1)
        )
        return torch.cat([memory, scene_tokens], dim=1), conditioning

    def denoise(
        self,
        noisy_actions: torch.Tensor,
        timesteps: torch.Tensor,
        context: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> torch.Tensor:
        action_features = self.action_encoder(noisy_actions, timesteps)
        action_features = action_features + self.action_position[:, : action_features.shape[1]]
        hidden = self.dit(action_features, context, conditioning, timesteps)
        return self.action_decoder(hidden)

    def training_loss(
        self,
        camera_feature,
        status_feature,
        target_trajectory,
        risk_tokens=None,
        has_risk=None,
        risk_scale=None,
    ) -> dict[str, torch.Tensor]:
        context, conditioning = self.encode_context(
            camera_feature, status_feature, risk_tokens, has_risk, risk_scale
        )
        target = self.norm_trajectory(target_trajectory).clamp(-1.0, 1.0)
        batch_size = target.shape[0]
        timesteps = torch.randint(
            0, self.diffusion_train_timesteps, (batch_size,), device=target.device
        )
        noise = torch.randn_like(target)
        alpha = self.alphas_cumprod[timesteps].to(dtype=target.dtype)
        alpha = alpha[:, None, None]
        noisy = alpha.sqrt() * target + (1.0 - alpha).sqrt() * noise
        pred_noise = self.denoise(noisy, timesteps, context, conditioning)
        pred_x0 = (noisy - (1.0 - alpha).sqrt() * pred_noise) / alpha.sqrt().clamp(min=1e-5)
        return {
            "noise_loss_per_sample": (pred_noise - noise).pow(2).mean(dim=(1, 2)),
            "pred_noise": pred_noise,
            "pred_x0": pred_x0.clamp(-1.0, 1.0),
            "target_norm": target,
            "timesteps": timesteps,
        }

    def _ddim_schedule(self, device: torch.device) -> torch.Tensor:
        step_size = max(self.diffusion_train_timesteps // self.num_inference_steps, 1)
        return torch.arange(
            0, self.diffusion_train_timesteps, step_size, device=device
        )[: self.num_inference_steps].flip(0)

    def _ddim_transition(
        self,
        actions: torch.Tensor,
        pred_noise: torch.Tensor,
        t: torch.Tensor,
        next_t: torch.Tensor | None,
        eta: float,
        min_std: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the DDIM transition mean and std for one reverse step."""
        dtype = actions.dtype
        alpha_t = self.alphas_cumprod[t].to(dtype=dtype)[:, None, None]
        x0 = ((actions - (1.0 - alpha_t).sqrt() * pred_noise) /
              alpha_t.sqrt().clamp(min=1e-5)).clamp(-1.0, 1.0)
        if next_t is None:
            return x0, actions.new_full(actions.shape, float(min_std))
        alpha_next = self.alphas_cumprod[next_t].to(dtype=dtype)[:, None, None]
        ratio = ((1.0 - alpha_next) / (1.0 - alpha_t).clamp(min=1e-6) *
                 (1.0 - alpha_t / alpha_next).clamp(min=0.0)).clamp(min=0.0)
        sigma = float(eta) * ratio.sqrt()
        eps = ((actions - alpha_t.sqrt() * x0) /
               (1.0 - alpha_t).sqrt().clamp(min=1e-5))
        direction = (1.0 - alpha_next - sigma.square()).clamp(min=0.0).sqrt() * eps
        mean = alpha_next.sqrt() * x0 + direction
        return mean, sigma.expand_as(actions).clamp(min=float(min_std))

    @torch.no_grad()
    def sample_chain(
        self,
        camera_feature: torch.Tensor,
        status_feature: torch.Tensor,
        risk_tokens: Optional[torch.Tensor] = None,
        has_risk: Optional[torch.Tensor] = None,
        risk_scale: Optional[torch.Tensor] = None,
        eta: float = 1.0,
        min_sampling_std: float = 0.04,
        seed: Optional[int] = None,
        row_seeds: Optional[list[Optional[int]]] = None,
        deterministic_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a stochastic DDIM chain for diffusion policy optimization.

        The returned chain is detached intentionally.  Policy gradients are
        obtained by replaying its transitions through :meth:`get_logprobs`.
        Chain values are normalized; the second return value is denormalized.
        """
        context, conditioning = self.encode_context(
            camera_feature, status_feature, risk_tokens, has_risk, risk_scale
        )
        batch_size = camera_feature.shape[0]
        device = camera_feature.device
        dtype = next(self.parameters()).dtype
        if row_seeds is not None and len(row_seeds) != batch_size:
            raise ValueError(
                f"row_seeds has {len(row_seeds)} entries, expected {batch_size}"
            )
        if deterministic_mask is not None:
            deterministic_mask = torch.as_tensor(
                deterministic_mask, device=device, dtype=torch.bool
            ).reshape(-1)
            if deterministic_mask.numel() != batch_size:
                raise ValueError(
                    f"deterministic_mask has {deterministic_mask.numel()} entries, "
                    f"expected {batch_size}"
                )
        generator = None
        if seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))

        row_generators = None
        if row_seeds is not None:
            row_generators = []
            for row_seed in row_seeds:
                if row_seed is None:
                    row_generators.append(None)
                    continue
                row_generator = torch.Generator(device=device)
                row_generator.manual_seed(int(row_seed))
                row_generators.append(row_generator)

        def randn(shape):
            if row_generators is None:
                return torch.randn(shape, device=device, dtype=dtype, generator=generator)
            rows = []
            for index, row_generator in enumerate(row_generators):
                rows.append(torch.randn(
                    (1, *shape[1:]), device=device, dtype=dtype,
                    generator=row_generator,
                ))
            return torch.cat(rows, dim=0)

        actions = torch.randn(
            (batch_size, self.action_horizon, 3), device=device, dtype=dtype,
            generator=generator,
        ) if row_generators is None else randn(
            (batch_size, self.action_horizon, 3)
        )
        timesteps = self._ddim_schedule(device)
        chain = [actions.detach().clone()]
        for index, t_value in enumerate(timesteps):
            t = torch.full((batch_size,), int(t_value.item()), device=device, dtype=torch.long)
            pred_noise = self.denoise(actions, t, context, conditioning)
            next_t = None if index == len(timesteps) - 1 else timesteps[index + 1].expand(batch_size)
            mean, std = self._ddim_transition(
                actions, pred_noise, t, next_t, eta,
                0.0 if next_t is None else min_sampling_std,
            )
            if deterministic_mask is not None:
                # Match sample_trajectories(deterministic=True) exactly for
                # selected rows, while retaining stochastic exploration rows.
                det_mean, det_std = self._ddim_transition(
                    actions, pred_noise, t, next_t, 0.0,
                    0.0,
                )
                mask = deterministic_mask[:, None, None]
                mean = torch.where(mask, det_mean, mean)
                std = torch.where(mask, det_std, std)
            if next_t is None:
                actions = mean
            else:
                noise = randn(actions.shape)
                actions = mean + std * noise
            chain.append(actions.detach().clone())
        chain_tensor = torch.stack(chain, dim=1)
        return chain_tensor, self.denorm_trajectory(actions).detach()

    def get_logprobs(
        self,
        camera_feature: torch.Tensor,
        status_feature: torch.Tensor,
        chains: torch.Tensor,
        risk_tokens: Optional[torch.Tensor] = None,
        has_risk: Optional[torch.Tensor] = None,
        risk_scale: Optional[torch.Tensor] = None,
        eta: float = 1.0,
        min_logprob_std: float = 0.1,
        deterministic_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Replay a detached DDIM chain and return per-transition log-probs."""
        context, conditioning = self.encode_context(
            camera_feature, status_feature, risk_tokens, has_risk, risk_scale
        )
        batch_size, chain_len, _, _ = chains.shape
        if deterministic_mask is not None:
            deterministic_mask = torch.as_tensor(
                deterministic_mask, device=chains.device, dtype=torch.bool
            ).reshape(-1)
            if deterministic_mask.numel() != batch_size:
                raise ValueError(
                    f"deterministic_mask has {deterministic_mask.numel()} entries, "
                    f"expected {batch_size}"
                )
        timesteps = self._ddim_schedule(chains.device)
        if chain_len != len(timesteps) + 1:
            raise ValueError(f"chain has {chain_len} states, expected {len(timesteps) + 1}")
        log_probs = []
        for index, t_value in enumerate(timesteps):
            t = torch.full((batch_size,), int(t_value.item()), device=chains.device, dtype=torch.long)
            x_t = chains[:, index]
            pred_noise = self.denoise(x_t, t, context, conditioning)
            next_t = None if index == len(timesteps) - 1 else timesteps[index + 1].expand(batch_size)
            mean, std = self._ddim_transition(
                x_t, pred_noise, t, next_t, eta, min_logprob_std
            )
            if deterministic_mask is not None:
                det_mean, det_std = self._ddim_transition(
                    x_t, pred_noise, t, next_t, 0.0, min_logprob_std
                )
                mask = deterministic_mask[:, None, None]
                mean = torch.where(mask, det_mean, mean)
                std = torch.where(mask, det_std, std)
            target = chains[:, index + 1]
            log_probs.append(torch.distributions.Normal(mean, std).log_prob(target))
        return torch.stack(log_probs, dim=1)

    @torch.no_grad()
    def sample_trajectories(
        self,
        camera_feature,
        status_feature,
        risk_tokens=None,
        has_risk=None,
        risk_scale=None,
        deterministic: bool = True,
        seed: int = 0,
    ) -> torch.Tensor:
        return self._sample_trajectories(
            camera_feature, status_feature, risk_tokens, has_risk,
            risk_scale, deterministic, seed,
        )

    def sample_adaptive_trajectories(self, camera_feature, status_feature,
                                     risk_tokens, has_risk=None, risk_scale=None,
                                     seed=0):
        """Differentiable DDIM of the final DiT plan, in metric ego coordinates."""
        if not hasattr(self, "test_time_adapter"):
            raise RuntimeError("install_test_time_adapter must precede TTT sampling")
        return self._sample_trajectories(
            camera_feature, status_feature, risk_tokens, has_risk, risk_scale,
            deterministic=True, seed=seed, adaptive=True,
        )

    def _sample_trajectories(self, camera_feature, status_feature, risk_tokens=None,
                             has_risk=None, risk_scale=None, deterministic=True,
                             seed=0, adaptive=False):
        context, conditioning = self.encode_context(
            camera_feature, status_feature, risk_tokens, has_risk, risk_scale
        )
        batch_size = camera_feature.shape[0]
        device = camera_feature.device
        dtype = next(self.parameters()).dtype
        context = context.repeat_interleave(self.num_modes, dim=0)
        conditioning = conditioning.repeat_interleave(self.num_modes, dim=0)
        if deterministic:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            actions = torch.randn(
                (batch_size * self.num_modes, self.action_horizon, 3),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        else:
            actions = torch.randn(
                (batch_size * self.num_modes, self.action_horizon, 3),
                device=device,
                dtype=dtype,
            )

        # Match ReCogDrive's DDIM schedule: construct low-to-high training
        # indices with integer step spacing, then reverse for denoising.
        # Optional deployment-side exploration: DIT_SAMPLING_NOISE_FLOOR adds a
        # per-step stochastic noise floor and DIT_DEPLOY_ETA restores DDIM
        # stochasticity, mirroring sample_chain behavior used during GRPO
        # training.  Both default to 0 which reproduces the historical
        # deterministic rollout bit-for-bit.
        eta = 0.0 if adaptive else float(os.environ.get("DIT_DEPLOY_ETA", "0"))
        noise_floor = 0.0 if adaptive else float(os.environ.get("DIT_SAMPLING_NOISE_FLOOR", "0"))
        timesteps = self._ddim_schedule(device)
        for idx, t_value in enumerate(timesteps):
            t = torch.full((actions.shape[0],), int(t_value.item()), device=device, dtype=torch.long)
            pred_noise = self.denoise(actions, t, context, conditioning)
            next_t = None if idx == len(timesteps) - 1 else timesteps[idx + 1].expand(actions.shape[0])
            mean, std = self._ddim_transition(
                actions, pred_noise, t, next_t,
                max(eta, 0.0), max(noise_floor, 0.0),
            )
            if next_t is None:
                actions = mean
            elif eta > 0 or noise_floor > 0:
                actions = mean + std * torch.randn(
                    actions.shape, device=device, dtype=dtype,
                    generator=generator if deterministic else None,
                )
            else:
                actions = mean
        actions = self.denorm_trajectory(actions).reshape(
            batch_size, self.num_modes, self.action_horizon, 3
        )
        return actions

    def forward(
        self,
        camera_feature,
        status_feature,
        risk_tokens=None,
        has_risk=None,
        risk_scale=None,
        target_trajectory=None,
    ) -> dict[str, torch.Tensor]:
        if target_trajectory is not None:
            return self.training_loss(
                camera_feature,
                status_feature,
                target_trajectory,
                risk_tokens,
                has_risk,
                risk_scale,
            )
        trajectories = self.sample_trajectories(
            camera_feature,
            status_feature,
            risk_tokens,
            has_risk,
            risk_scale,
            deterministic=True,
        )
        batch_size = trajectories.shape[0]
        device = trajectories.device
        confidence_logits = torch.zeros(batch_size, self.num_modes, device=device)
        confidence = torch.softmax(confidence_logits, dim=-1)
        selected_mode = torch.zeros(batch_size, dtype=torch.long, device=device)
        return {
            "trajectory": trajectories[:, 0],
            "trajectories": trajectories,
            "confidence_logits": confidence_logits,
            "confidence": confidence,
            "selection_logits": confidence_logits,
            "selection_confidence": confidence,
            "selected_mode": selected_mode,
        }
