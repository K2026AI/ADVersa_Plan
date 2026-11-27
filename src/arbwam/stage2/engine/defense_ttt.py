"""Observed-only defense distillation into the final planner's risk adapter."""
import copy
from pathlib import Path

import torch
import torch.nn.functional as F


class DefenseTTT:
    def __init__(self, planner, lr=1e-5, max_drift_m=.5, bottleneck=32,
                 frozen=False, snapshot_path=None):
        self.adapter = planner.install_test_time_adapter(bottleneck)
        self.frozen = bool(frozen)
        self.snapshot_path = str(snapshot_path) if snapshot_path else None
        if self.frozen and not self.snapshot_path:
            raise ValueError("frozen TTT requires snapshot_path")
        if self.snapshot_path:
            path = Path(self.snapshot_path)
            if not path.is_file():
                raise FileNotFoundError(f"TTT snapshot not found: {path}")
            state = torch.load(path, map_location="cpu", weights_only=False)
            state = state.get("adapter", state)
            self.adapter.load_state_dict(state, strict=True)
        self.params = [] if self.frozen else list(self.adapter.parameters())
        if self.frozen:
            self.adapter.requires_grad_(False)
        self.optimizer = (torch.optim.AdamW(self.params, lr=lr, weight_decay=0.)
                          if self.params else None)
        self.max_drift_m = float(max_drift_m)
        self.stats = {"attempted": 0, "steps": 0, "rolled_back": 0}

    def step(self, replan, teacher, verify):
        if self.frozen:
            return {"accepted": False, "reason": "frozen_snapshot"}
        self.stats["attempted"] += 1
        snapshot = copy.deepcopy(self.adapter.state_dict())
        opt_snapshot = copy.deepcopy(self.optimizer.state_dict())
        record = {"accepted": False, "reason": "not_improved"}
        try:
            before = replan()
            reference = before.detach().clone()
            def objective(plan):
                return (F.smooth_l1_loss(plan[..., :2], teacher[..., :2])
                        + .5 * F.mse_loss(plan[..., :2], reference[..., :2])
                        + .05 * F.smooth_l1_loss(plan[..., 2], teacher[..., 2]))
            loss = objective(before)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite_before")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(self.params, 1.)
            if not torch.isfinite(grad):
                raise ValueError("nonfinite_gradient")
            self.optimizer.step()
            with torch.no_grad():
                after = replan()
                loss_after = objective(after)
                drift = torch.linalg.vector_norm(after[..., :2] - reference[..., :2], dim=-1).max()
            record.update(loss_before=float(loss.detach()), loss_after=float(loss_after),
                          max_drift_m=float(drift))
            if not torch.isfinite(after).all() or not torch.isfinite(loss_after):
                record["reason"] = "nonfinite_after"
            elif float(drift) > self.max_drift_m:
                record["reason"] = "trust_region"
            elif float(loss_after) >= float(loss.detach()) - 1e-7:
                record["reason"] = "not_improved"
            else:
                rejection = verify(after)
                record["reason"] = rejection or "defense_distillation_improved"
                record["accepted"] = not bool(rejection)
        except Exception as exc:
            record["reason"] = f"update_error:{type(exc).__name__}:{exc}"
        if record["accepted"]:
            self.stats["steps"] += 1
        else:
            self.adapter.load_state_dict(snapshot)
            self.optimizer.load_state_dict(opt_snapshot)
            self.stats["rolled_back"] += 1
        self.optimizer.zero_grad(set_to_none=True)
        return record
