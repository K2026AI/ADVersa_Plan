"""NAVSIM agents backed by the first-stage risk-conditioned DiT planner.

The online risk imagination, skill selection, gate and reranker are inherited
from the existing risk agents.  Only ``_model`` is swapped from the legacy
direct-regression model to :class:`RiskDriveJEPADiTModel`.
"""

from __future__ import annotations

import gc
import os

from arbwam.stage2.planner.risk_model import DEFAULT_NUM_MODES
from arbwam.stage2.planner.risk_dit_model import RiskDriveJEPADiTModel
from arbwam.stage2.planner.risk_agent import (
    RiskDriveJEPAAgent,
    RiskDriveJEPAGatedAgent,
    RiskDriveJEPARerankAgent,
)


def _model_kwargs(values: dict) -> dict:
    defaults = {
        "image_architecture": "vit_large",
        "tf_d_model": 256,
        "tf_d_ffn": 1024,
        "tf_num_layers": 3,
        "tf_num_head": 8,
        "tf_dropout": 0.0,
        "num_keyval": 129,
        "front_only": True,
        "freeze_encoder": False,
        "double_image": True,
        "history_frames": 2,
        "temporal_pool_mode": "mean",
        "spatial_pool": 2,
    }
    return {key: values.get(key, default) for key, default in defaults.items()}


class _RiskDiTMixin:
    _defer_legacy_model_init = True

    def _replace_with_dit(
        self,
        trajectory_sampling,
        pretrain_pt_path,
        checkpoint_path,
        dit_num_modes: int,
        dit_dim: int,
        dit_heads: int,
        dit_head_dim: int,
        dit_layers: int,
        diffusion_train_timesteps: int,
        num_inference_steps: int,
        model_values: dict,
    ) -> None:
        old_skip = os.environ.get("VJEPA_SKIP_PRETRAIN_LOAD")
        if checkpoint_path:
            os.environ["VJEPA_SKIP_PRETRAIN_LOAD"] = "1"
        try:
            del self._model
            gc.collect()
            self._model = RiskDriveJEPADiTModel(
                trajectory_sampling,
                pretrain_pt_path,
                **_model_kwargs(model_values),
                num_modes=dit_num_modes,
                dit_dim=dit_dim,
                dit_heads=dit_heads,
                dit_head_dim=dit_head_dim,
                dit_layers=dit_layers,
                diffusion_train_timesteps=diffusion_train_timesteps,
                num_inference_steps=num_inference_steps,
                use_scene_residual=bool(model_values.get("use_scene_residual", False)),
            )
        finally:
            if checkpoint_path:
                if old_skip is None:
                    os.environ.pop("VJEPA_SKIP_PRETRAIN_LOAD", None)
                else:
                    os.environ["VJEPA_SKIP_PRETRAIN_LOAD"] = old_skip


class RiskDriveJEPADiTAgent(_RiskDiTMixin, RiskDriveJEPAAgent):
    """Plain NAVSIM agent exposing one deterministic DiT trajectory."""

    def __init__(
        self,
        trajectory_sampling,
        pretrain_pt_path,
        image_architecture="vit_large",
        tf_d_model=256,
        tf_d_ffn=1024,
        tf_num_layers=3,
        tf_num_head=8,
        tf_dropout=0.0,
        num_keyval=129,
        lr=1e-4,
        checkpoint_path=None,
        front_only=True,
        freeze_encoder=False,
        double_image=True,
        history_frames=2,
        temporal_pool_mode="mean",
        spatial_pool=2,
        num_modes=1,
        dit_dim=256,
        dit_heads=8,
        dit_head_dim=32,
        dit_layers=8,
        diffusion_train_timesteps=100,
        num_inference_steps=5,
        use_scene_residual=False,
        **kwargs,
    ):
        kwargs.pop("use_pdms_head", None)
        kwargs.pop("mode_select_source", None)
        kwargs.pop("mode_select_pdms_weight", None)
        # The legacy parent requires at least two modes.  It is constructed
        # only as a compatibility shell and is immediately replaced below.
        super().__init__(
            trajectory_sampling=trajectory_sampling,
            pretrain_pt_path=pretrain_pt_path,
            image_architecture=image_architecture,
            tf_d_model=tf_d_model,
            tf_d_ffn=tf_d_ffn,
            tf_num_layers=tf_num_layers,
            tf_num_head=tf_num_head,
            tf_dropout=tf_dropout,
            num_keyval=num_keyval,
            lr=lr,
            checkpoint_path=checkpoint_path,
            front_only=front_only,
            freeze_encoder=freeze_encoder,
            double_image=double_image,
            history_frames=history_frames,
            temporal_pool_mode=temporal_pool_mode,
            spatial_pool=spatial_pool,
            num_modes=max(2, int(num_modes)),
            use_pdms_head=False,
        )
        self._replace_with_dit(
            trajectory_sampling,
            pretrain_pt_path,
            checkpoint_path,
            int(num_modes),
            dit_dim,
            dit_heads,
            dit_head_dim,
            dit_layers,
            diffusion_train_timesteps,
            num_inference_steps,
            locals(),
        )


class RiskDriveJEPADiTGatedAgent(_RiskDiTMixin, RiskDriveJEPAGatedAgent):
    """DiT version of the existing online risk gate."""

    def __init__(self, *args, num_modes=1, dit_dim=256, dit_heads=8,
                 dit_head_dim=32, dit_layers=8,
                 diffusion_train_timesteps=100, num_inference_steps=5,
                 use_scene_residual=False, **kwargs):
        kwargs.pop("use_pdms_head", None)
        kwargs.pop("mode_select_source", None)
        kwargs.pop("mode_select_pdms_weight", None)
        values = dict(kwargs)
        values.setdefault("num_modes", num_modes)
        values.setdefault("use_scene_residual", use_scene_residual)
        pretrain = values.get("pretrain_pt_path")
        checkpoint = values.get("checkpoint_path")
        trajectory_sampling = values.get("trajectory_sampling", args[0] if args else None)
        super().__init__(*args, num_modes=max(2, int(num_modes)),
                         use_pdms_head=False, **kwargs)
        self._replace_with_dit(
            trajectory_sampling,
            pretrain,
            checkpoint,
            int(num_modes),
            dit_dim,
            dit_heads,
            dit_head_dim,
            dit_layers,
            diffusion_train_timesteps,
            num_inference_steps,
            values,
        )


class RiskDriveJEPADiTRerankAgent(_RiskDiTMixin, RiskDriveJEPARerankAgent):
    """DiT version of the existing future-aware risk reranker."""

    def __init__(self, *args, num_modes=1, dit_dim=256, dit_heads=8,
                 dit_head_dim=32, dit_layers=8,
                 diffusion_train_timesteps=100, num_inference_steps=5,
                 use_scene_residual=False, **kwargs):
        kwargs.pop("use_pdms_head", None)
        kwargs.pop("mode_select_source", None)
        kwargs.pop("mode_select_pdms_weight", None)
        values = dict(kwargs)
        values.setdefault("use_scene_residual", use_scene_residual)
        pretrain = values.get("pretrain_pt_path")
        checkpoint = values.get("checkpoint_path")
        trajectory_sampling = values.get("trajectory_sampling", args[0] if args else None)
        super().__init__(*args, num_modes=max(2, int(num_modes)),
                         use_pdms_head=False, **kwargs)
        self._replace_with_dit(
            trajectory_sampling,
            pretrain,
            checkpoint,
            int(num_modes),
            dit_dim,
            dit_heads,
            dit_head_dim,
            dit_layers,
            diffusion_train_timesteps,
            num_inference_steps,
            values,
        )
