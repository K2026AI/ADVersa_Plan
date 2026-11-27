"""Drive-JEPA perception-free compatibility layer for NAVSIM v1/v2.

The Phase-2 risk planner was trained from the v1 perception-free Drive-JEPA
agent. NAVSIM v2 keeps the official scorer/two-stage aggregation but no longer
ships that agent package, so this module carries the same model, features, and
checkpoint-loading contract under the arbwam namespace.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from einops import rearrange
from nuplan.planning.simulation.trajectory.trajectory_sampling import (
    TrajectorySampling,
)
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchvision import transforms

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory
from navsim.common.enums import StateSE2Index
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)

# Resolve the repository-local V-JEPA package even when a launcher forgot to
# export PYTHONPATH.  This keeps direct train.py/torchrun entry points
# consistent with the shell launchers.
def _find_vjepa_root() -> Path:
    config_rel = Path("vjepa2/configs/eval/vitl/in1k.yaml")
    candidates = [os.environ.get("VJEPA_ROOT"), os.environ.get("NAVSIM_DEVKIT_ROOT")]
    for parent in Path(__file__).resolve().parents:
        candidates.append(str(parent / "JEPA/Drive-JEPA-master/navsim_v1"))
    for raw in candidates:
        if raw:
            root = Path(raw).expanduser()
            if (root / config_rel).is_file():
                if str(root) not in sys.path:
                    sys.path.insert(0, str(root))
                return root
    raise FileNotFoundError(
        "V-JEPA config not found; set VJEPA_ROOT to a Drive-JEPA navsim_v1 "
        "checkout containing vjepa2/configs/eval/vitl/in1k.yaml"
    )


_VJEPA_ROOT = _find_vjepa_root()

from vjepa2.evals.image_classification_frozen.modelcustom.vit_encoder import (
    init_module,
)

MODEL_DICT = {
    "vit_large": {"filename": "vitl.pt", "dim": 1024},
    "vit_huge": {"filename": "vith.pt", "dim": 1280},
    "vit_giant_xformers": {"filename": "vitg.pt", "dim": 1408},
}


def make_front_only_sensor_config(include: Union[bool, List[int]] = True) -> SensorConfig:
    """NAVSIM v1 has SensorConfig.build_front_only_sensors; v2 does not."""
    return SensorConfig(
        cam_f0=include,
        cam_l0=False,
        cam_l1=False,
        cam_l2=False,
        cam_r0=False,
        cam_r1=False,
        cam_r2=False,
        cam_b0=False,
        lidar_pc=False,
    )


class DriveJEPAFeatureBuilder(AbstractFeatureBuilder):
    """Perception-free image/status feature builder copied from NAVSIM v1."""

    def __init__(self, front_only: bool = False):
        self.front_only = front_only

    def get_unique_name(self) -> str:
        return "drive_jepa_feature"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        return {
            "camera_feature": self._get_camera_feature(agent_input),
            "status_feature": torch.concatenate(
                [
                    torch.tensor(
                        agent_input.ego_statuses[-1].driving_command,
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        agent_input.ego_statuses[-1].ego_velocity,
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        agent_input.ego_statuses[-1].ego_acceleration,
                        dtype=torch.float32,
                    ),
                ],
            ),
        }

    def _get_camera_feature(self, agent_input: AgentInput) -> torch.Tensor:
        cameras = agent_input.cameras[-1]
        if self.front_only:
            f0 = cameras.cam_f0.image[28:-28]
            resized_image = cv2.resize(f0, (512, 256))
        else:
            l0 = cameras.cam_l0.image[28:-28, 416:-416]
            f0 = cameras.cam_f0.image[28:-28]
            r0 = cameras.cam_r0.image[28:-28, 416:-416]
            stitched_image = np.concatenate([l0, f0, r0], axis=1)
            resized_image = cv2.resize(stitched_image, (1024, 256))
        return transforms.ToTensor()(resized_image)


class DriveJEPAFeatureDIBuilder(DriveJEPAFeatureBuilder):
    """Multi-frame feature builder used by the perception-free checkpoint.

    ``num_frames`` is deliberately explicit.  The historical cache used two
    images (``camera_feature_1`` = newest, ``_2`` = previous); keeping that
    naming while emitting ``_3``/``_4`` lets us run a 4-frame ablation without
    invalidating old caches.
    """

    def __init__(self, front_only: bool = False, num_frames: int = 2):
        super().__init__(front_only)
        if int(num_frames) < 2:
            raise ValueError("DriveJEPAFeatureDIBuilder requires num_frames >= 2")
        self.num_frames = int(num_frames)

    def _get_camera_feature(
        self, agent_input: AgentInput
    ) -> List[torch.Tensor]:
        cameras = list(agent_input.cameras)
        if not cameras:
            raise ValueError("AgentInput contains no camera history")
        # SensorConfig normally guarantees this length.  Padding here keeps
        # the builder robust for incomplete inputs and early frames.
        selected = cameras[-self.num_frames:]
        if len(selected) < self.num_frames:
            selected = [selected[0]] * (self.num_frames - len(selected)) + selected

        images: List[torch.Tensor] = []
        # Return newest first to preserve the old feature_1/feature_2 contract.
        for cams in reversed(selected):
            if self.front_only:
                f0 = cams.cam_f0.image[28:-28]
                resized = cv2.resize(f0, (512, 256))
            else:
                l0 = cams.cam_l0.image[28:-28, 416:-416]
                f0 = cams.cam_f0.image[28:-28]
                r0 = cams.cam_r0.image[28:-28, 416:-416]
                stitched = np.concatenate([l0, f0, r0], axis=1)
                resized = cv2.resize(stitched, (1024, 256))
            images.append(transforms.ToTensor()(resized))
        return images

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        images = self._get_camera_feature(agent_input)
        features = {
            f"camera_feature_{index}": image
            for index, image in enumerate(images, start=1)
        }
        features.update({
            "status_feature": torch.concatenate(
                [
                    torch.tensor(
                        agent_input.ego_statuses[-1].driving_command,
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        agent_input.ego_statuses[-1].ego_velocity,
                        dtype=torch.float32,
                    ),
                    torch.tensor(
                        agent_input.ego_statuses[-1].ego_acceleration,
                        dtype=torch.float32,
                    ),
                ],
            ),
        })
        return features


def stack_camera_features(features: Dict[str, torch.Tensor], num_frames: int = 2) -> torch.Tensor:
    """Stack cached ``camera_feature_N`` tensors oldest -> newest.

    Supports both unbatched ``(C,H,W)`` tensors (online inference) and
    batched ``(B,C,H,W)`` tensors (training).  A clear error is preferable to
    silently falling back to two frames when a 4-frame cache is incomplete.
    """
    n = int(num_frames)
    keys = [f"camera_feature_{i}" for i in range(n, 0, -1)]
    missing = [key for key in keys if key not in features]
    if missing:
        raise KeyError(f"missing camera features for {n} frames: {missing}")
    first = features[keys[0]]
    dim = 2 if first.ndim == 4 else 1
    return torch.cat([features[key].unsqueeze(dim) for key in keys], dim=dim)


class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int):
        super().__init__()
        self._num_poses = num_poses
        self._mlp = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn, StateSE2Index.size()),
        )

    def forward(self, object_queries) -> Dict[str, torch.Tensor]:
        poses = self._mlp(object_queries).reshape(
            -1, self._num_poses, StateSE2Index.size()
        )
        poses[..., StateSE2Index.HEADING] = (
            poses[..., StateSE2Index.HEADING].tanh() * np.pi
        )
        return {"trajectory": poses}


class DriveJEPAModel(nn.Module):
    """Perception-free Drive-JEPA model with the v1 checkpoint key layout."""

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        pretrain_pt_path: str,
        image_architecture: str = "vit_large",
        tf_d_model: int = 256,
        tf_d_ffn: int = 1024,
        tf_num_layers: int = 3,
        tf_num_head: int = 8,
        tf_dropout: float = 0.0,
        num_keyval: int = 129,
        front_only: bool = True,
        freeze_encoder: bool = True,
        double_image: bool = False,
        history_frames: int = 2,
        temporal_pool_mode: str = "mean",
        spatial_pool: int = 2,
    ):
        super().__init__()
        self._double_image = double_image
        self._history_frames = int(history_frames) if double_image else 1
        if self._double_image and self._history_frames < 2:
            raise ValueError("history_frames must be >= 2 when double_image=true")
        self.temporal_pool_mode = str(temporal_pool_mode)
        if self.temporal_pool_mode not in {"mean", "tokens"}:
            raise ValueError("temporal_pool_mode must be 'mean' or 'tokens'")
        # Spatial pooling factor over the V-JEPA patch grid.  The legacy value
        # (2) averages 2x2 patches, yielding 128 scene tokens at 32x32 px each.
        # spatial_pool=1 keeps the native patch grid (512 tokens at 16x16 px),
        # which is the "more scene tokens" knob.  num_keyval must match the
        # resulting count (see expected_scene_tokens()).
        self.spatial_pool = int(spatial_pool)
        if self.spatial_pool < 1:
            raise ValueError("spatial_pool must be >= 1")

        vjepa_root = _find_vjepa_root()
        with open(vjepa_root / "vjepa2/configs/eval/vitl/in1k.yaml", "r", encoding="utf-8") as y_file:
            params = yaml.load(y_file, Loader=yaml.FullLoader)
        resolution = (256, 512) if front_only else (256, 1024)
        model_kwargs = params["model_kwargs"]
        wrapper_kwargs = model_kwargs["wrapper_kwargs"]
        wrapper_kwargs["img_as_video_nframes"] = self._history_frames
        model_kwargs = model_kwargs["pretrain_kwargs"]
        model_kwargs["encoder"]["model_name"] = image_architecture
        # Task-machine throughput profile: avoid recomputing every ViT block
        # when there is enough memory. Unset preserves historical behavior.
        if "DIT_ENCODER_CHECKPOINT" in os.environ:
            model_kwargs["encoder"]["use_activation_checkpointing"] = (
                os.environ["DIT_ENCODER_CHECKPOINT"] == "1")
        self.image_encoder = init_module(
            resolution,
            pretrain_pt_path,
            model_kwargs,
            wrapper_kwargs,
            register_prehook=not self._double_image,
        )
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            self.image_encoder.eval()
            for p in self.image_encoder.parameters():
                p.requires_grad = False

        self.avg_pool = nn.AvgPool2d(kernel_size=self.spatial_pool,
                                     stride=self.spatial_pool)
        self.image_fc = nn.Linear(MODEL_DICT[image_architecture]["dim"], tf_d_model)
        self._status_encoding = nn.Linear(4 + 2 + 2, tf_d_model)

        num_poses = trajectory_sampling.num_poses
        self._keyval_embedding = nn.Embedding(num_keyval, tf_d_model)
        self._query_embedding = nn.Embedding(num_poses, tf_d_model)
        self._transformer = nn.Transformer(
            d_model=tf_d_model,
            nhead=tf_num_head,
            num_encoder_layers=tf_num_layers,
            num_decoder_layers=tf_num_layers,
            dim_feedforward=tf_d_ffn,
            dropout=tf_dropout,
            batch_first=True,
        )
        self._trajectory_head = TrajectoryHead(num_poses, tf_d_ffn, tf_d_model)
        self.transform = self.make_transform()
        self._front_only = bool(front_only)
        self._expected_scene_tokens = self._compute_scene_tokens()

    def _compute_scene_tokens(self) -> int:
        """Scene token count = pooled patch grid (+ status), i.e. num_keyval."""
        width = 512 if self._front_only else 1024
        patch_h, patch_w = 256 // 16, width // 16
        if self.temporal_pool_mode == "tokens":
            temporal = max(self._history_frames // 2, 1)
        else:
            temporal = 1
        pooled = (patch_h // self.spatial_pool) * (patch_w // self.spatial_pool)
        return temporal * pooled + 1   # +1 status token

    def expected_scene_tokens(self) -> int:
        """Token count this model expects; use to set num_keyval consistently."""
        return self._expected_scene_tokens

    @staticmethod
    def make_transform():
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        return transforms.Compose([normalize])

    def forward(self, camera_feature, status_feature) -> Dict[str, torch.Tensor]:
        batch_size = camera_feature.shape[0]
        h, w = camera_feature.shape[-2:]
        nframes = camera_feature.shape[2]
        if nframes != self._history_frames:
            raise ValueError(
                f"model was built for {self._history_frames} history frames, "
                f"but received {nframes}"
            )

        camera_feature = rearrange(camera_feature, "B C S H W -> (B S) C H W")
        camera_feature = self.transform(camera_feature)
        camera_feature = rearrange(
            camera_feature, "(B S) C H W -> B C S H W", S=nframes
        )

        if self.freeze_encoder:
            with torch.no_grad():
                img_feat = self.image_encoder(camera_feature)
        else:
            img_feat = self.image_encoder(camera_feature)
        # V-JEPA uses tubelet_size=2.  With four observations the encoder
        # returns two temporal slices of spatial tokens; pool only that new
        # temporal axis so the legacy 128-token Transformer contract remains
        # unchanged (and old 2-frame checkpoints stay loadable).
        patch_h, patch_w = h // 16, w // 16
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
        keyval = torch.cat([img_feat, status_encoding[:, None]], dim=1)
        if keyval.shape[1] != self._keyval_embedding.num_embeddings:
            raise ValueError(
                f"visual/status token count {keyval.shape[1]} does not match "
                f"num_keyval={self._keyval_embedding.num_embeddings}; check "
                "temporal_pool_mode and num_keyval"
            )
        keyval = keyval.clone() + self._keyval_embedding.weight[None, ...]

        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._transformer(src=keyval, tgt=query)
        return self._trajectory_head(query_out)


class TrajectoryTargetBuilder(AbstractTargetBuilder):
    """Trajectory target builder from the v1 perception-free agent."""

    def __init__(self, trajectory_sampling: TrajectorySampling):
        self._trajectory_sampling = trajectory_sampling

    def get_unique_name(self) -> str:
        return "trajectory_target"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        future_trajectory = scene.get_future_trajectory(
            num_trajectory_frames=self._trajectory_sampling.num_poses
        )
        return {"trajectory": torch.tensor(future_trajectory.poses)}


class DriveJEPAAgent(AbstractAgent):
    """Perception-free Drive-JEPA agent usable from NAVSIM v1 or v2 Hydra."""

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        pretrain_pt_path: str,
        image_architecture: str = "vit_large",
        tf_d_model: int = 256,
        tf_d_ffn: int = 1024,
        tf_num_layers: int = 3,
        tf_num_head: int = 8,
        tf_dropout: float = 0.0,
        num_keyval: int = 129,
        lr: float = 1e-4,
        checkpoint_path: Optional[str] = None,
        front_only: bool = False,
        freeze_encoder: bool = True,
        double_image: bool = False,
        history_frames: int = 2,
        temporal_pool_mode: str = "mean",
        spatial_pool: int = 2,
    ):
        try:
            super().__init__()
        except TypeError:
            super().__init__(trajectory_sampling)
        if hasattr(self, "requires_scene"):
            self.requires_scene = False
        self._trajectory_sampling = trajectory_sampling
        self._checkpoint_path = checkpoint_path
        self._front_only = front_only
        self._double_image = double_image
        self._history_frames = int(history_frames) if double_image else 1
        self._lr = lr
        if getattr(self, "_defer_legacy_model_init", False):
            # Diffusion subclasses replace the planner immediately. Avoid
            # constructing the unused legacy model and its V-JEPA backbone.
            self._model = nn.Identity()
        else:
            self._model = DriveJEPAModel(
                trajectory_sampling,
                pretrain_pt_path,
                image_architecture,
                tf_d_model,
                tf_d_ffn,
                tf_num_layers,
                tf_num_head,
                tf_dropout,
                num_keyval,
                front_only,
                freeze_encoder,
                double_image,
                history_frames,
                temporal_pool_mode,
                spatial_pool,
            )

    def name(self) -> str:
        return "drive_jepa_perception_free_compat_agent"

    def initialize(self) -> None:
        if not self._checkpoint_path:
            if torch.cuda.is_available():
                self.cuda()
            return
        try:
            ckpt: Dict[str, Any] = torch.load(
                self._checkpoint_path,
                map_location=torch.device("cpu"),
                weights_only=False,
                mmap=True,
            )
        except (TypeError, RuntimeError, ValueError):
            ckpt = torch.load(
                self._checkpoint_path,
                map_location=torch.device("cpu"),
                weights_only=False,
            )
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        normalized_state = {k.replace("agent.", ""): v for k, v in state_dict.items()}

        # PDMS fine-tuning adds an optional scorer head.  Null/gated evaluators
        # may intentionally instantiate the legacy model without that head, so
        # discard only those optional weights instead of rejecting the whole
        # otherwise compatible planner checkpoint.
        model_keys = set(self.state_dict())
        ignored_prefixes = ["_model.pdms_score_head."]
        # A legacy risk checkpoint can also contain the old multimodal MLP
        # planner. The diffusion replacement intentionally has none of these
        # tensors, so discard only this known predecessor head.
        if getattr(self._model, "is_diffusion_planner", False):
            ignored_prefixes.extend(
                [
                    "_model._trajectory_head.",
                    "_model.mode_embedding",
                    "_model.mode_prior",
                    "_model.mode_confidence.",
                ]
            )
        ignored_optional = [
            key for key in normalized_state
            if key not in model_keys
            and any(key.startswith(prefix) for prefix in ignored_prefixes)
        ]
        for key in ignored_optional:
            normalized_state.pop(key)
        if ignored_optional:
            print(
                f"[initialize] {self.name()} ignoring optional PDMS head keys: "
                f"{ignored_optional[:8]}",
                flush=True,
            )

        msg = self.load_state_dict(
            normalized_state,
            strict=False,
        )
        if msg.unexpected_keys:
            raise RuntimeError(
                f"unexpected checkpoint keys for {self.name()}: "
                f"{msg.unexpected_keys[:8]}"
            )
        if msg.missing_keys:
            print(
                f"[initialize] {self.name()} fresh/missing keys: "
                f"{msg.missing_keys[:8]}",
                flush=True,
            )
        if torch.cuda.is_available():
            self.cuda()

    def get_sensor_config(self) -> SensorConfig:
        include = list(range(4 - self._history_frames, 4)) if self._double_image else [3]
        if self._front_only:
            return make_front_only_sensor_config(include=include)
        return SensorConfig.build_all_sensors(include=include)

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [TrajectoryTargetBuilder(trajectory_sampling=self._trajectory_sampling)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        if self._double_image:
            return [DriveJEPAFeatureDIBuilder(self._front_only, self._history_frames)]
        return [DriveJEPAFeatureBuilder(self._front_only)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self._double_image:
            cam_feature = stack_camera_features(features, self._history_frames)
            return self._model(cam_feature, features["status_feature"])
        return self._model(features["camera_feature"], features["status_feature"])

    @torch.no_grad()
    def compute_trajectory(
        self, agent_input: AgentInput, scene: Optional[Scene] = None
    ) -> Trajectory:
        self.eval()
        device = next(self.parameters()).device
        features: Dict[str, torch.Tensor] = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        features = {key: value.unsqueeze(0).to(device) for key, value in features.items()}
        poses = self.forward(features)["trajectory"].squeeze(0).float().cpu().numpy()
        return Trajectory(poses, self._trajectory_sampling)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        pred, gt = predictions["trajectory"], targets["trajectory"]
        return l1_length_normalized_loss(pred, gt, alpha=5.0)

    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        return torch.optim.Adam(self._model.parameters(), lr=self._lr)


def l1_length_normalized_loss(pred, gt, alpha=1.0, eps=1e-6):
    """L1 trajectory loss normalized by GT arc length."""
    per_sample_l1 = (pred - gt).abs().mean(dim=[1, 2])
    dxy = gt[:, 1:, :2] - gt[:, :-1, :2]
    arc_len = torch.linalg.norm(dxy, dim=-1).sum(dim=1)
    w = 1.0 / (alpha + arc_len)
    w = w * (w.numel() / (w.sum() + eps))
    return (w * per_sample_l1).mean()
