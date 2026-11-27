"""Test-time parameter adaptation with a hard trust region.

What this adapts
----------------
Only the runtime residual in the final DiT planner's risk-conditioning path.
The loss is computed on the final metric trajectory, not the imagined Stage-1
risk trajectory. Stage-1, Qwen and the DiT trunk remain frozen.

Why not more
------------
The Stage-1 weights stay read-only (the rollout is frozen by design), and the
DiT trunk is deliberately excluded: a single frame carries far too little signal
to move it without eroding the driving ability that was trained into it.

Safety rails, all mandatory:
  * update only on frames where the risk actually ignited and was injected;
  * clip the gradient norm;
  * reject any step whose resulting plan drifts beyond the trust region;
  * snapshot before every accepted step and roll back on violation.

Because weights change during evaluation, a TTT run is order-dependent by
construction; report it separately from the static planner (see the analysis
doc, reproducibility exemption).
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

from arbwam.stage2.engine.ttt_objective import TTTConfig, ttt_loss


@dataclass
class TTTStats:
    steps: int = 0
    attempted: int = 0
    accepted_neutral: int = 0
    rolled_back: int = 0
    skipped_comfortable: int = 0
    loss_before: float = 0.0
    loss_after: float = 0.0
    max_drift_m: float = 0.0
    started_at: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        return {
            "steps": self.steps,
            "attempted": self.attempted,
            "accepted_neutral": self.accepted_neutral,
            "rolled_back": self.rolled_back,
            "skipped_comfortable": self.skipped_comfortable,
            "loss_before": self.loss_before,
            "loss_after": self.loss_after,
            "max_drift_m": self.max_drift_m,
            "elapsed_s": time.time() - self.started_at,
        }


class TestTimeUpdater:
    """Adapt the final planner's risk residual with transactional rollback."""

    __test__ = False

    def __init__(
        self,
        planner=None,
        cfg: TTTConfig = TTTConfig(),
        lr: float = 1e-5,
        max_drift_m: float = 0.5,
        snapshot_dir: str | Path | None = None,
        seed: int = 0,
        min_improvement: float = 1e-6,
        bottleneck: int = 32,
        adaptable_module=None,
    ):
        self.cfg = cfg
        self.lr = float(lr)
        self.max_drift_m = float(max_drift_m)
        self.min_improvement = float(min_improvement)
        self.stats = TTTStats()
        self._snapshot_dir = Path(snapshot_dir) if snapshot_dir else None
        if adaptable_module is not None:
            self.out_proj = adaptable_module
            self.out_proj.requires_grad_(True)
        else:
            device = next(planner.parameters()).device
            devices = [device.index or 0] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(int(seed))
                self.out_proj = planner.install_test_time_adapter(bottleneck)
        self.params = [p for p in self.out_proj.parameters() if p.requires_grad]
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)
        self._reference = self._snapshot_state()
        self._initial = copy.deepcopy(self._reference)
        self._optimizer_reference = copy.deepcopy(self.optimizer.state_dict())

    def _snapshot_state(self) -> dict:
        return {k: v.detach().clone() for k, v in self.out_proj.state_dict().items()}

    def initial_state(self) -> dict:
        """The untouched weights, for a full reset or an A/B arm."""
        return copy.deepcopy(self._initial)

    # ------------------------------------------------------------------ update
    def step(
        self,
        traj: torch.Tensor,
        tau_risk: torch.Tensor,
        tau_null: torch.Tensor,
        traj_reference: torch.Tensor,
        replan=None,
        verify_plan=None,
    ) -> dict:
        """Take one guarded gradient step on the risk-conditioned plan.

        ``replan`` is required for the acceptance test to mean anything.  After
        the optimizer step the OLD graph still holds the pre-update trajectory,
        so re-evaluating the loss on it would trivially reproduce the same value
        and reject every step.  The caller must therefore re-run the *frozen*
        downstream model with the updated ``out_proj`` and return the new plan;
        the acceptance test then compares two genuinely different plans.

        Returns a record describing what happened, including the diagnostics
        that made the step worth taking (or not).
        """
        self.stats.attempted += 1
        record: dict = {"accepted": False, "reason": ""}

        loss, diagnostics = ttt_loss(traj, tau_risk, tau_null, traj_reference, self.cfg)
        before = {k: float(v) for k, v in diagnostics.items()}
        if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(traj).all()):
            record["reason"] = "non_finite_objective"
            return record
        if not loss.requires_grad:
            record["reason"] = "no_planner_gradient"
            return record

        comfortable = (before["clearance_loss"] <= 1e-4
                       and before["progress_loss"] <= 1e-4)
        if comfortable:
            self.stats.skipped_comfortable += 1
            record["reason"] = "already_satisfies_objective"
            record["diagnostics"] = before
            return record

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            self.params, self.cfg.max_grad_norm))
        if not torch.isfinite(torch.tensor(grad_norm)):
            record["reason"] = "non_finite_gradient"
            self.optimizer.zero_grad(set_to_none=True)
            return record
        if grad_norm == 0.0:
            record["reason"] = "zero_planner_gradient"
            return record

        self.optimizer.step()

        if replan is None:
            # Without a re-plan we cannot verify the step helped. Roll back so
            # an unverifiable step can never take effect.
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "no_replan_callback"
            record["diagnostics"] = before
            return record

        try:
            # Match the pre-update autograd execution path. Transformer/MHA
            # inference fastpaths can otherwise create a spurious ~1e-5 loss
            # change, comparable to the deliberately tiny adapter step.
            with torch.enable_grad():
                traj_after = replan()
            if traj_after is not None:
                traj_after = traj_after.detach()
        except Exception as exc:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = f"replan_failed:{exc}"
            return record
        if traj_after is None:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "replan_failed"
            record["diagnostics"] = before
            return record

        after_loss, after_diag = ttt_loss(
            traj_after, tau_risk, tau_null, traj_reference, self.cfg)
        after = {k: float(v) for k, v in after_diag.items()}
        drift = float((traj_after - traj_reference)[..., :2].norm(dim=-1).max())
        after_loss_value = float(after_loss)
        loss_value = float(loss.detach())

        # Trust region: the step must not move the plan more than the budget, and
        # it must not make the objective worse.
        if not bool(torch.isfinite(traj_after).all()) or not bool(torch.isfinite(after_loss)):
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "non_finite_replan"
            return record
        if after["progress_ratio"] < min(self.cfg.progress_floor, before["progress_ratio"]) - 1e-5:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "progress_guard_violated"
            return record
        if after["min_clearance"] < before["min_clearance"] - 1e-5:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "clearance_guard_violated"
            return record
        if drift > self.max_drift_m:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = f"trust_region_violated:drift={drift:.3f}m"
            record["diagnostics"] = before
            return record
        if after_loss_value > loss_value:
            self._restore()
            self.stats.rolled_back += 1
            record["reason"] = "objective_not_improved"
            record["diagnostics"] = before
            return record
        if verify_plan is not None:
            try:
                veto = verify_plan(traj_after)
            except Exception as exc:
                veto = f"verification_failed:{exc}"
            if veto:
                self._restore()
                self.stats.rolled_back += 1
                record["reason"] = str(veto)
                return record

        # A step that reduced nothing is not an error — a single frame simply
        # may not contain enough signal. Reject only clear regressions; a
        # neutral step is kept so the optimizer can accumulate across frames.
        # Requiring strict improvement every time would freeze a module whose
        # first Adam step is too small to move the objective measurably.
        if after_loss_value < loss_value - self.min_improvement:
            accepted, reason = True, "ok"
        elif after_loss_value <= loss_value:
            accepted, reason = True, "neutral_step_kept_for_accumulation"
        else:
            accepted, reason = False, "objective_not_improved"

        if accepted:
            if reason == "neutral_step_kept_for_accumulation":
                self.stats.accepted_neutral += 1
            try:
                self._persist_snapshot()
            except Exception:
                self._restore()
                raise
            self._reference = self._snapshot_state()
            self._optimizer_reference = copy.deepcopy(self.optimizer.state_dict())
            self.stats.steps += 1
            self.stats.loss_before += loss_value
            self.stats.loss_after += after_loss_value
            self.stats.max_drift_m = max(self.stats.max_drift_m, drift)

        record.update({
            "accepted": accepted,
            "reason": reason,
            "loss_before": loss_value,
            "loss_after": after_loss_value,
            "drift_m": drift,
            "grad_norm": grad_norm,
            "diagnostics_before": before,
            "diagnostics_after": after,
        })
        return record

    # ------------------------------------------------------------------ rollback
    def _restore(self) -> None:
        self.out_proj.load_state_dict(self._reference)
        self.optimizer.load_state_dict(copy.deepcopy(self._optimizer_reference))
        self.optimizer.zero_grad(set_to_none=True)

    def rollback(self) -> None:
        """Restore the last accepted state."""
        self._restore()

    def reset(self) -> None:
        """Restore the original (never-adapted) weights."""
        self.out_proj.load_state_dict(self.initial_state())
        self._reference = self._snapshot_state()
        self.optimizer = torch.optim.Adam(self.params, lr=self.lr)
        self._optimizer_reference = copy.deepcopy(self.optimizer.state_dict())
        self.stats = TTTStats()

    def _persist_snapshot(self) -> None:
        if self._snapshot_dir is None:
            return
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        from arbwam.stage2.engine.atomic_artifacts import atomic_torch_save
        atomic_torch_save(
            self._snapshot_dir / f"ttt_v{self.stats.steps}.pt",
            {"risk_adapter": self.out_proj.state_dict(), "stats": self.stats.as_dict()},
        )

    def dump_state(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        from arbwam.stage2.engine.atomic_artifacts import atomic_torch_save
        atomic_torch_save(path, {
            "risk_adapter": self.out_proj.state_dict(),
            "config": {
                "lr": self.lr,
                "max_drift_m": self.max_drift_m,
                **self.cfg.__dict__,
            },
            "stats": self.stats.as_dict(),
        })

    def summary(self) -> str:
        return json.dumps(self.stats.as_dict(), sort_keys=True)
