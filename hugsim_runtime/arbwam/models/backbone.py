"""Frozen driving-pretrained video backbone (pluggable).

Default: V-JEPA2 ViT-L extracted from the local Drive-JEPA checkpoint
(see extract_backbone.py). The DrivoR DINOv2 backbone can be added later behind
the same interface: forward(clip) -> per-time-step patch tokens.
"""

import sys
import os
from pathlib import Path

import torch
import torch.nn as nn

DRIVE_JEPA_ROOT = Path(os.environ['VJEPA_ROOT'])

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VJEPA2Backbone(nn.Module):
    """Frozen V-JEPA2 video encoder.

    forward(clip):  (B, 3, T, H, W) in [0,1]  ->  (B, T//tubelet, N_patch, C)
    """

    def __init__(self, weights: str, img_size=(192, 320), num_frames: int = 16,
                 lora: "dict | None" = None):
        super().__init__()
        if str(DRIVE_JEPA_ROOT) not in sys.path:
            sys.path.insert(0, str(DRIVE_JEPA_ROOT))
        import vjepa2.src.models.vision_transformer as vit  # noqa: deferred import

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        meta = ckpt["meta"]
        self.tubelet_size = meta["tubelet_size"]
        self.embed_dim = meta["embed_dim"]
        self.img_size = tuple(img_size)
        self.num_frames = num_frames

        self.encoder = vit.__dict__[meta["model_name"]](
            img_size=self.img_size,
            num_frames=num_frames,
            patch_size=meta["patch_size"],
            tubelet_size=self.tubelet_size,
            uniform_power=True,
            use_rope=meta["use_rope"],
            use_activation_checkpointing=False,
        )
        msg = self.encoder.load_state_dict(ckpt["encoder"], strict=True)
        assert not msg.missing_keys and not msg.unexpected_keys, msg
        self.n_patches = (img_size[0] // meta["patch_size"]) * (img_size[1] // meta["patch_size"])

        self.register_buffer("pix_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("pix_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1, 1), persistent=False)

        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

        self.lora = bool(lora and lora.get("enable"))
        if self.lora:
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(
                r=lora.get("r", 8),
                lora_alpha=lora.get("alpha", 16),
                lora_dropout=lora.get("dropout", 0.05),
                target_modules=list(lora.get("target_modules", ["qkv", "proj", "fc1", "fc2"])),
                bias="none",
            )
            self.encoder = get_peft_model(self.encoder, cfg)  # base weights stay frozen; only adapters train

    def train(self, mode: bool = True):
        # base encoder stays in eval; LoRA adapters follow the requested mode
        super().train(mode if self.lora else False)
        if self.lora:
            self.encoder.eval()  # keep dropout/attention deterministic; adapters are still trainable
        return self

    def forward(self, clip: torch.Tensor) -> torch.Tensor:
        B, _, T, _, _ = clip.shape
        x = (clip - self.pix_mean) / self.pix_std
        # LoRA adapters train only when grad is already enabled by the caller
        # (the EMA-target branch wraps this call in no_grad and must stay frozen).
        want_grad = self.lora and self.training and torch.is_grad_enabled()
        ctx = torch.enable_grad() if want_grad else torch.no_grad()
        with ctx:
            tokens = self.encoder(x)  # (B, T//tubelet * N_patch, C)
        return tokens.view(B, T // self.tubelet_size, self.n_patches, self.embed_dim)


def build_backbone(cfg: dict) -> VJEPA2Backbone:
    if cfg.get("name", "vjepa2_vitl") != "vjepa2_vitl":
        raise NotImplementedError(f"backbone {cfg['name']} not wired yet (DrivoR DINOv2 planned)")
    return VJEPA2Backbone(
        weights=cfg["weights"],
        img_size=tuple(cfg.get("img_size", (192, 320))),
        num_frames=cfg.get("num_frames", 16),
        lora=cfg.get("lora"),
    )
