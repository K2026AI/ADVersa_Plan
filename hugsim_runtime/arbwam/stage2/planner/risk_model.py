"""Phase-2 risk-conditioned planner with multimodal risk responses.

The original planner emitted one trajectory from eight time queries.  That
made a risk-conditioned sample choose one response before the model had a
chance to represent alternative evasive futures.  This module keeps the
original image/status/transformer path and adds a small response bank:

* one shared scene-conditioned trajectory representation;
* ``num_modes`` learned response offsets, mode 0 being the exact old query;
* one confidence logit per response;
* a selected ``trajectory`` for existing NAVSIM callers plus all modes for
  training and diagnostics.

Stage-1 risk tokens remain detached and are appended to the transformer memory
through the same zero-initialized projection as the old model.  Thus the
multimodal head can be warm-started from the old ``33.9`` checkpoint without
changing its original weights, while training can learn several safe responses
from the candidate trajectories stored in the triplets.
"""

import torch.nn as nn
import torch

from arbwam.stage2.planner.drive_jepa_pf_compat import DriveJEPAModel

N_RISK_MEM = 8   # pooled risk memory slots (one per future step)
D_RISK = 256     # Stage-1 risk token dim == tf_d_model
# DiffusionDrive uses 20 trajectory hypotheses.  Keep the same capacity here
# so risk imagination is not bottlenecked by an unnecessarily small head.
DEFAULT_NUM_MODES = 20


class RiskDriveJEPAModel(DriveJEPAModel):
    def __init__(self, *args, num_modes: int = DEFAULT_NUM_MODES,
                 use_pdms_head: bool = False,
                 mode_select_source: str = "confidence",
                 mode_select_pdms_weight: float = 0.10,
                 **kwargs):
        super().__init__(*args, **kwargs)
        d = self._keyval_embedding.embedding_dim
        assert d == D_RISK, f"tf_d_model {d} != risk token dim {D_RISK}"
        if int(num_modes) < 2:
            raise ValueError("multimodal risk planner requires num_modes >= 2")
        self.num_modes = int(num_modes)
        self.use_pdms_head = bool(use_pdms_head)
        self.mode_select_source = str(mode_select_source)
        if self.mode_select_source not in {"confidence", "pdms_score", "hybrid"}:
            raise ValueError("mode_select_source must be confidence, pdms_score, or hybrid")
        self.mode_select_pdms_weight = float(mode_select_pdms_weight)
        self.risk_proj = nn.Linear(D_RISK, d)
        self.risk_pos = nn.Embedding(N_RISK_MEM, d)
        self.null_risk = nn.Parameter(torch.zeros(1, N_RISK_MEM, d))
        # zero init: added memory contributes nothing at the training start
        nn.init.zeros_(self.risk_proj.weight)
        nn.init.zeros_(self.risk_proj.bias)
        nn.init.zeros_(self.risk_pos.weight)

        # Mode 0 is deliberately the old planner response at initialization.
        # The remaining offsets are small, so diversity is learned rather than
        # injected as a large hand-designed route perturbation.
        self.mode_embedding = nn.Parameter(torch.zeros(self.num_modes, d))
        with torch.no_grad():
            nn.init.normal_(self.mode_embedding[1:], mean=0.0, std=0.02)

        # Zero-init keeps the old response as the initial confidence winner.
        # Training learns to rank the mode nearest to one of the safe targets.
        self.mode_confidence = nn.Linear(2 * d, 1)
        nn.init.zeros_(self.mode_confidence.weight)
        nn.init.zeros_(self.mode_confidence.bias)
        # Keep the confidence prior neutral. The old hard bias toward mode 0
        # made the selector overstay on the null-like response and prevented
        # the extra modes from competing during training.
        self.mode_prior = nn.Parameter(torch.zeros(self.num_modes))
        self.pdms_score_head = None
        if self.use_pdms_head:
            # ``super().__init__`` has already created the trajectory head;
            # the constructor argument is not kept as a local variable here.
            score_in = 2 * d + self._trajectory_head._num_poses * 3
            score_hidden = max(d, score_in // 2)
            self.pdms_score_head = nn.Sequential(
                nn.Linear(score_in, score_hidden),
                nn.GELU(),
                nn.Linear(score_hidden, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            last = self.pdms_score_head[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _risk_memory(self, batch_size: int, risk_tokens, has_risk, risk_scale,
                     device, dtype):
        null = (self.null_risk + self.risk_pos.weight[None]).expand(batch_size, -1, -1)
        if risk_tokens is None:
            return null.to(dtype)
        pooled = risk_tokens.to(dtype).mean(dim=2)
        mem = self.risk_proj(pooled) + self.risk_pos.weight[None]
        if risk_scale is not None:
            scale = torch.as_tensor(risk_scale, device=device, dtype=dtype)
            if scale.ndim == 0:
                scale = scale.expand(batch_size)
            mem = null.to(dtype) + scale.view(batch_size, 1, 1) * (mem - null.to(dtype))
        if has_risk is None:
            return mem
        return torch.where(has_risk.view(batch_size, 1, 1).bool(), mem, null.to(dtype))

    def forward(self, camera_feature, status_feature,
                risk_tokens=None, has_risk=None, risk_scale=None) -> torch.Tensor:
        """risk_tokens: (B, 8, 8, 256) DETACHED Stage-1 rollout tokens or None;
        has_risk: (B,) bool — False rows use the learnable null bank."""
        from einops import rearrange
        batch_size = camera_feature.shape[0]
        H, W = camera_feature.shape[-2:]
        nframes = camera_feature.shape[2]
        if nframes != self._history_frames:
            raise ValueError(
                f"model was built for {self._history_frames} history frames, "
                f"but received {nframes}"
            )

        camera_feature = rearrange(camera_feature, 'B C S H W -> (B S) C H W')
        camera_feature = self.transform(camera_feature)
        camera_feature = rearrange(camera_feature, '(B S) C H W -> B C S H W', S=nframes)

        if self.freeze_encoder:
            with torch.no_grad():
                img_feat = self.image_encoder(camera_feature)
        else:
            img_feat = self.image_encoder(camera_feature)
        patch_h, patch_w = H // 16, W // 16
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
        keyval = keyval.clone() + self._keyval_embedding.weight[None, ...]

        # risk generator is frozen upstream; detach again here for belt-and-braces
        if risk_tokens is not None:
            risk_tokens = risk_tokens.detach()
        risk_mem = self._risk_memory(batch_size, risk_tokens, has_risk, risk_scale,
                                     keyval.device, keyval.dtype)
        keyval = torch.cat([keyval, risk_mem], dim=1)            # (B, 129+8, d)

        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        query_out = self._transformer(src=keyval, tgt=query)

        # Keep the original transformer call as the shared scene representation.
        # Modes differ through learned response offsets, so mode 0 is exactly
        # compatible with the old single-trajectory head at step 0.
        mode_delta = self.mode_embedding[None, :, None, :]
        mode_query = query_out[:, None, :, :] + mode_delta
        flat_query = mode_query.reshape(batch_size * self.num_modes,
                                        query_out.shape[1], query_out.shape[2])
        flat_traj = self._trajectory_head(flat_query)["trajectory"]
        trajectories = flat_traj.reshape(batch_size, self.num_modes,
                                          query_out.shape[1], -1)

        scene_pool = query_out.mean(dim=1)
        risk_pool = risk_mem.mean(dim=1)
        conf_input = torch.cat(
            [
                scene_pool[:, None, :].expand(-1, self.num_modes, -1)
                + self.mode_embedding[None, :, :],
                risk_pool[:, None, :].expand(-1, self.num_modes, -1),
            ],
            dim=-1,
        )
        confidence_logits = self.mode_confidence(conf_input).squeeze(-1)
        confidence_logits = confidence_logits + self.mode_prior[None, :]
        confidence = confidence_logits.softmax(dim=-1)
        pdms_scores = None
        if self.pdms_score_head is not None:
            traj_feat = trajectories.reshape(batch_size, self.num_modes, -1)
            score_input = torch.cat([conf_input, traj_feat], dim=-1)
            pdms_scores = torch.sigmoid(self.pdms_score_head(score_input).squeeze(-1))
        selection_logits = confidence_logits
        if self.mode_select_source == "pdms_score" and pdms_scores is not None:
            selection_logits = pdms_scores
        elif self.mode_select_source == "hybrid" and pdms_scores is not None:
            # Keep confidence as the anchor.  A small standardized PDMS
            # correction avoids the score head taking over before calibration.
            score_z = (pdms_scores - pdms_scores.mean(dim=-1, keepdim=True)) / (
                pdms_scores.std(dim=-1, keepdim=True) + 1e-4
            )
            selection_logits = confidence_logits + self.mode_select_pdms_weight * score_z
        selection_confidence = selection_logits.softmax(dim=-1)
        selected_mode = selection_logits.argmax(dim=-1)
        row = torch.arange(batch_size, device=selected_mode.device)
        selected = trajectories[row, selected_mode]
        out = {
            "trajectory": selected,
            "trajectories": trajectories,
            "confidence_logits": confidence_logits,
            "confidence": confidence,
            "selection_logits": selection_logits,
            "selection_confidence": selection_confidence,
            "selected_mode": selected_mode,
        }
        if pdms_scores is not None:
            out["pdms_scores"] = pdms_scores
        return out
