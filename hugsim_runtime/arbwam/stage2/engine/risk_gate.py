"""Test-time gate for risk-token injection.

The gate uses only quantities available at inference time:

* the frozen Stage-1 rollout risk curve;
* the selected skill-card source;
* the null-mode planner trajectory;
* the injected planner trajectory, used only for cheap sanity guards.

It deliberately does not look at future ground truth, metric cache, or PDM score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arbwam.stage2.engine.safe_value import avoid_scores

_CTX_VIS = slice(4, 8)
_FUT = slice(8, 16)


DEFAULT_MIN_RISE = 3.2  # legacy hand-set value; calibrate per checkpoint


@dataclass(frozen=True)
class RiskGateConfig:
    # Stage-1 response: future risk must rise strongly over visible context.
    # NOTE: the default is the legacy hand-set value. It is NOT a property of
    # the model — the deployed checkpoint's own rise distribution is, so run
    # engine/calibrate_gate.py and pass the result as ``gate_min_rise``.
    min_rise: float = DEFAULT_MIN_RISE
    min_future_peak: float | None = None

    # Card selection confidence proxy. "rule" is a fallback, not a trusted agent.
    allowed_sources: tuple[str, ...] = ("qwen", "qwen_retry")
    min_qwen_confidence: float | None = None

    # Hard-risk detector: the null trajectory must conflict with the rolled-out
    # risk body before we allow a risk-conditioned trajectory to override it.
    max_null_avoid: float = 0.05
    max_null_min_clearance_m: float = 0.75
    max_t_violation_s: float = 2.5

    # Output sanity guards. These are intentionally conservative for navtest:
    # if the injected plan changes the route too much, null mode is safer for
    # official PDMS and the example should not be an always-on override.
    max_mean_shift_m: float = 3.0
    max_final_shift_m: float = 5.0
    min_progress_ratio: float = 0.75

    # Avoid firing on almost stationary scenes unless the conflict is severe.
    min_speed_mps: float = 0.0


@dataclass(frozen=True)
class RiskGateDecision:
    inject: bool
    reason: str
    signals: dict[str, float | bool | str]


def parse_allowed_sources(text: str) -> tuple[str, ...]:
    out = tuple(x.strip() for x in text.split(",") if x.strip())
    return out or ("qwen", "qwen_retry")


def calibrate_min_rise(risk_curves, quantile: float = 0.95,
                        context_slice: "slice" = _CTX_VIS,
                        future_slice: "slice" = _FUT) -> float:
    """Derive the gate's ``min_rise`` from the Stage-1 risk-curve distribution.

    The default of 3.2 was hand-set and sat above the observed rise range of the
    e45 checkpoint (1.14-2.97), so the gate rejected essentially every sample and
    the injection path was never exercised.  A threshold must be a property of
    the checkpoint, not a constant: collect risk curves from the Stage-1
    checkpoint you actually deploy and take a high quantile of the rise.

    ``quantile`` deliberately sits well above the median so the gate keeps its
    conservative character (only the strongest reactions inject) while still
    firing on a realistic number of scenes.
    """
    rises = []
    required = max(context_slice.stop, future_slice.stop)
    for curve in risk_curves:
        c = np.asarray(curve, np.float32)
        # A curve of exactly ``required`` points is the normal layout (8 context
        # + 8 future), so the bound must be exclusive.
        if c.ndim != 1 or c.size < required:
            continue
        rises.append(float(c[future_slice].max() - c[context_slice].mean()))
    if not rises:
        return DEFAULT_MIN_RISE
    return float(np.quantile(np.asarray(rises, np.float64), quantile))


def risk_curve_signals(risk_curve) -> dict[str, float]:
    c = np.asarray(risk_curve, np.float32)
    ctx = c[_CTX_VIS]
    fut = c[_FUT]
    return {
        "risk_ctx_mean": float(ctx.mean()),
        "risk_future_mean": float(fut.mean()),
        "risk_future_peak": float(fut.max()),
        "risk_rise": float(fut.max() - ctx.mean()),
        "risk_sustained_rise": float(fut.mean() - ctx.mean()),
    }


def _plan_progress(tau: np.ndarray) -> float:
    xy = np.asarray(tau, np.float32)[:, :2]
    return float(np.linalg.norm(xy[-1]))


def decide_risk_gate(
    risk_curve,
    tau_risk: np.ndarray,
    tau_null: np.ndarray,
    tau_injected: np.ndarray | None,
    select_source: str,
    state: dict | None = None,
    cfg: RiskGateConfig = RiskGateConfig(),
    select_confidence: float | None = None,
) -> RiskGateDecision:
    """Return whether test-time inference should inject risk tokens."""

    signals: dict[str, float | bool | str] = risk_curve_signals(risk_curve)
    signals["select_source"] = select_source
    if select_confidence is not None:
        signals["qwen_confidence"] = float(select_confidence)

    vm = avoid_scores(
        np.asarray(tau_null, np.float64)[None],
        np.asarray(tau_risk, np.float64),
    )
    signals["null_v_collision"] = bool(vm["violation"][0])
    signals["null_v_avoid"] = float(vm["avoid"][0])
    signals["null_v_min_clearance"] = float(vm["min_clearance"][0])
    signals["null_v_t_violation"] = float(vm["t_violation"][0])

    speed = float((state or {}).get("speed_mps", 0.0))
    signals["speed_mps"] = speed

    reasons: list[str] = []
    if select_source not in cfg.allowed_sources:
        reasons.append("low_selector_confidence")
    if (cfg.min_qwen_confidence is not None
            and select_source in cfg.allowed_sources
            and (select_confidence is None
                 or float(select_confidence) < cfg.min_qwen_confidence)):
        reasons.append("low_qwen_confidence")
    if signals["risk_rise"] < cfg.min_rise:
        reasons.append("weak_stage1_rise")
    if cfg.min_future_peak is not None and signals["risk_future_peak"] < cfg.min_future_peak:
        reasons.append("weak_stage1_peak")
    if speed < cfg.min_speed_mps:
        reasons.append("low_speed")

    conflict = (
        bool(signals["null_v_collision"])
        or signals["null_v_avoid"] <= cfg.max_null_avoid
        or signals["null_v_min_clearance"] <= cfg.max_null_min_clearance_m
    )
    if not conflict:
        reasons.append("no_null_conflict")
    if signals["null_v_t_violation"] > cfg.max_t_violation_s:
        reasons.append("late_or_no_conflict")

    if tau_injected is not None:
        null_xy = np.asarray(tau_null, np.float32)[:, :2]
        inj_xy = np.asarray(tau_injected, np.float32)[:, :2]
        shift = np.linalg.norm(inj_xy - null_xy, axis=1)
        null_progress = _plan_progress(tau_null)
        inj_progress = _plan_progress(tau_injected)
        progress_ratio = inj_progress / max(null_progress, 0.5)
        signals["mean_plan_shift_m"] = float(shift.mean())
        signals["final_plan_shift_m"] = float(shift[-1])
        signals["null_progress_m"] = float(null_progress)
        signals["injected_progress_m"] = float(inj_progress)
        signals["progress_ratio"] = float(progress_ratio)

        if shift.mean() > cfg.max_mean_shift_m:
            reasons.append("large_mean_shift")
        if shift[-1] > cfg.max_final_shift_m:
            reasons.append("large_final_shift")
        if progress_ratio < cfg.min_progress_ratio:
            reasons.append("progress_collapse")

    inject = len(reasons) == 0
    return RiskGateDecision(inject=inject, reason="inject" if inject else ";".join(reasons),
                            signals=signals)
