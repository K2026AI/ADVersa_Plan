"""CLIP grounding generator — ablation of the Qwen abductor.

Drop-in replacement for RiskGenerator with the SAME .generate(scene_feats,
state, token) -> {actor, intention, region, reason, source, confidence} and
.abductor(...) interface, but it grounds the scene to a crash-memory entry by
CLIP image<->text cosine similarity instead of Qwen abduction.

Candidate keys are the corpus (actor, intention) vocabulary, each rendered to a
short text prompt ("a driving scene with a <actor> that <intention>"). The scene
front-camera image (attached to state["clip_image"] by the agent when
GROUNDING=clip) is CLIP-encoded; we pick the argmax-cosine key.

Ablation note: this tests whether the Qwen abductive grounding (Sec 4.2) is
actually doing better entry selection than a plain vision-language similarity.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

_REGION_XY = {
    "left": (0.25, 0.5), "right": (0.75, 0.5), "ahead": (0.5, 0.5),
    "near-left": (0.4, 0.3), "near-right": (0.6, 0.3),
}


class ClipGenerator(nn.Module):
    """CLIP image<->text top-1 grounding over the corpus (actor,intention) vocab."""

    def __init__(self, corpus, device: str = "cuda", min_count: int = 1,
                 clip_arch: str = "ViT-L-14", clip_pretrained: str = "openai", **_ignored):
        super().__init__()
        # open_clip (+ ftfy/regex/wcwidth) is not installed in the task-machine
        # container; it is vendored onto the shared CFS mount so the import works
        # with no network/pip. Prepend that dir before importing. Override with
        # CLIP_PYDEPS if the vendor location changes.
        import os as _os, sys as _sys
        _pydeps = _os.environ.get(
            "CLIP_PYDEPS",
            "public/clip_weights/pydeps")
        if _pydeps and _os.path.isdir(_pydeps) and _pydeps not in _sys.path:
            _sys.path.insert(0, _pydeps)
        import open_clip
        self.corpus = corpus
        self.device = device
        self.keys = corpus.actor_intention_vocab(min_count=min_count)  # [(actor,intention), ...]
        self.causes = {key: sorted({r.short_cause for r in corpus.by_actor_intention[key]
                                    if getattr(r, "short_cause", None)})
                       for key in self.keys}
        self.last_audit = {"generation_adapter": "clip", "responses": []}

        self.model, _, _ = open_clip.create_model_and_transforms(
            clip_arch, pretrained=clip_pretrained, device=device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(clip_arch)

        prompts = [f"a driving scene with a {a} that {i}" for (a, i) in self.keys]
        with torch.no_grad():
            tok = self.tokenizer(prompts).to(device)
            txt = self.model.encode_text(tok)
            self._text_emb = (txt / txt.norm(dim=-1, keepdim=True)).float()  # (K, D)
        # CLIP preprocessing done manually on the raw uint8 front image.
        self._mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    def _encode_image(self, img) -> "torch.Tensor | None":
        """img: HxWx3 uint8/float front-camera frame -> (D,) normalized CLIP emb."""
        if img is None:
            return None
        arr = np.asarray(img)
        if arr.ndim != 3 or arr.shape[-1] != 3:
            return None
        t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        t = torch.nn.functional.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        t = (t - self._mean) / self._std
        with torch.no_grad():
            emb = self.model.encode_image(t)
        return (emb / emb.norm(dim=-1, keepdim=True)).float()[0]

    def generate(self, scene_feats: torch.Tensor, state: dict,
                 token: "str | None" = None) -> dict:
        self.last_audit = {"generation_adapter": "clip", "responses": []}
        img_emb = self._encode_image(state.get("clip_image")) if isinstance(state, dict) else None
        if img_emb is None:
            # No raw image available -> deterministic fallback (same as Qwen path).
            actor, intention = self.corpus.fallback_propose(state)
            return {"actor": actor, "intention": intention, "region": "ahead",
                    "reason": "clip: no image", "context": {},
                    "behavior_precursor": "", "source": "clip_fallback", "confidence": 0.0}
        sims = (self._text_emb @ img_emb)  # (K,)
        idx = int(torch.argmax(sims).item())
        actor, intention = self.keys[idx]
        conf = float(torch.softmax(sims, dim=0)[idx].item())
        self.last_audit["responses"].append(f"clip top1={actor}:{intention} sim={float(sims[idx]):.3f}")
        return {"actor": actor, "intention": intention, "region": "ahead",
                "reason": "clip image-text top-1", "context": {},
                "behavior_precursor": "", "source": "clip", "confidence": conf}

    def abductor(self, scene_feats, state, token: "str | None" = None):
        g = self.generate(scene_feats, state, token=token)
        region_xy = _REGION_XY.get(g["region"], (0.5, 0.5))
        self.last = g
        return (g["actor"], g["intention"], region_xy, None)
