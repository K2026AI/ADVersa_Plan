"""Test-time objective: a self-supervised proxy for "did the risk conditioning help".

NAVSIM hands the planner no execution result and no PDM score, so a gradient
signal cannot come from the metric.  It CAN come from the geometry the agent has
already computed: Stage-1 imagines a risk body (``tau_risk``), and the planner's
risk-conditioned trajectory should stay clear of it while preserving progress.

That is exactly RCPlaner's thesis turned into a differentiable objective:

    risk token injected  ->  trajectory should avoid the imagined collision
                          ->  but must not stall (progress floor)
                          ->  and must stay near the pre-update policy

No ground truth, no metric cache, no future frames — only quantities available
inside the current inference step.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TTTConfig:
    """Weights and floors for the test-time objective.

    The clearance floor is deliberately generous: ``avoid_scores`` ramps its
    requirement from zero at t=0, so demanding full clearance everywhere would
    push the planner into an over-conservative stall, which the progress term
    then fights.  Both terms are hinge losses so a plan that already satisfies
    them contributes zero gradient and the update stays local.
    """

    clearance_floor: float = 1.0      # metres from the imagined risk body
    progress_floor: float = 0.85      # fraction of the null plan's progress
    anchor_weight: float = 0.5        # trust region toward the pre-update plan
    clearance_weight: float = 1.0
    progress_weight: float = 0.5
    max_grad_norm: float = 1.0
    grace_steps: int = 2


def plan_progress(traj: torch.Tensor) -> torch.Tensor:
    """Final displacement magnitude. ``traj`` is (B, H, 3) in the ego frame."""
    return traj[..., -1, :2].norm(dim=-1)


def ttt_loss(
    traj: torch.Tensor,
    tau_risk: torch.Tensor,
    tau_null: torch.Tensor,
    traj_reference: torch.Tensor | None = None,
    cfg: TTTConfig = TTTConfig(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Self-supervised test-time loss over one batch of risk-conditioned plans.

    Args:
        traj:          (B, H, 3) planned trajectory WITH risk conditioning.
        tau_risk:      (B, H, 3) Stage-1 imagined risk trajectory (detached).
        tau_null:      (B, H, 3) the unconditioned plan, used only as the
                       progress reference so the floor is meaningful.
        traj_reference: (B, H, 3) the plan produced *before* the update, used as
                       the trust-region anchor. ``None`` disables the anchor.

    Returns the scalar loss and a dict of detached diagnostics.
    """
    if traj.dim() != 3:
        raise ValueError(f"traj must be (B,H,3), got {tuple(traj.shape)}")
    if tau_risk.shape != traj.shape or tau_null.shape != traj.shape:
        raise ValueError("TTT trajectories must share metric units and (B,H,3) shape")

    # Step-wise clearance to the imagined risk body. The risk body is a frozen
    # Stage-1 output, so no gradient flows through it.
    distance = (traj[..., :2] - tau_risk.detach()[..., :2]).norm(dim=-1)  # (B,H)
    start = min(max(cfg.grace_steps, 0), traj.shape[1] - 1)
    min_clearance = distance[:, start:].min(dim=1).values

    # Hinge: zero once the plan clears the body by the required margin.
    clearance_loss = torch.relu(
        cfg.clearance_floor - min_clearance).mean()

    progress = plan_progress(traj)
    null_progress = plan_progress(tau_null.detach()).clamp(min=0.5)
    progress_ratio = progress / null_progress
    progress_loss = torch.relu(cfg.progress_floor - progress_ratio).mean()

    if traj_reference is None:
        anchor_loss = traj.new_zeros(())
        drift = traj.new_zeros(())
    else:
        anchor_loss = (traj - traj_reference.detach()).pow(2).mean()
        drift = (traj - traj_reference.detach())[..., :2].norm(dim=-1).mean()

    total = (
        cfg.clearance_weight * clearance_loss
        + cfg.progress_weight * progress_loss
        + cfg.anchor_weight * anchor_loss
    )

    with torch.no_grad():
        diagnostics = {
            "min_clearance": min_clearance.mean(),
            "progress_ratio": progress_ratio.mean(),
            "clearance_loss": clearance_loss.detach(),
            "progress_loss": progress_loss.detach(),
            "anchor_loss": anchor_loss.detach(),
            "plan_drift_m": drift.detach(),
        }
    return total, diagnostics


def should_apply_update(
    diagnostics: dict[str, torch.Tensor],
    enabled: bool = True,
) -> bool:
    """Whether an update step is worth taking.

    Skips when the planner is already comfortable: in that case the gradient is
    dominated by the anchor term and the step would only add drift.  This keeps
    TTT concentrated on the frames where risk adaptation is actually needed.
    """
    if not enabled:
        return False
    return float(diagnostics["clearance_loss"]) > 1e-4 or \
        float(diagnostics["progress_loss"]) > 1e-4
