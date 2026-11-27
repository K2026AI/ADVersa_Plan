"""Explicit, opt-in HUGSIM tuning settings, separate from the existing runs."""
import json
import math
import os


def settings():
    policy = os.environ.get("RCP_INJECTION_POLICY", "legacy")
    if policy not in {"legacy", "threshold", "always", "guarded"}:
        raise ValueError(f"invalid RCP_INJECTION_POLICY: {policy}")
    generator = os.environ.get("RCP_GENERATOR_PROFILE", "legacy")
    if generator not in {"legacy", "base_greedy"}:
        raise ValueError(f"invalid RCP_GENERATOR_PROFILE: {generator}")
    threshold = float(os.environ.get("RCP_GATE_MIN_RISE", "3.2"))
    if not math.isfinite(threshold):
        raise ValueError("RCP_GATE_MIN_RISE must be finite")
    return {"policy": policy, "generator": generator, "threshold": threshold}


def apply_overrides(cfg, mode):
    """Accept only parameters supported by the existing agent constructors."""
    from omegaconf import OmegaConf
    overrides = json.loads(os.environ.get("RCP_TUNING_CONFIG_JSON", "{}"))
    allowed = {
        "gate_min_rise", "gate_allowed_sources", "gate_max_null_avoid", "gate_max_null_clearance",
        "gate_max_t_violation", "gate_max_mean_shift", "gate_max_final_shift", "gate_min_progress_ratio",
        "rerank_candidate_mode", "rerank_min_rise", "rerank_future_weight", "rerank_prior_weight",
        "rerank_progress_weight", "rerank_smooth_weight", "rerank_max_mean_shift", "rerank_max_final_shift",
        "rerank_min_progress_ratio", "rerank_max_progress_ratio",
        "ttt.lr", "ttt.max_drift_m", "ttt.anchor_weight", "ttt.progress_floor", "ttt.clearance_floor",
        "online_adaptation.window_size", "online_adaptation.check_interval",
        "online_adaptation.failure_threshold", "online_adaptation.min_reflect_confidence",
        "online_adaptation.max_reflections_per_round", "online_adaptation.safe_verify_samples",
    }
    if not isinstance(overrides, dict) or set(overrides) - allowed:
        raise ValueError(f"unsupported RCP_TUNING_CONFIG_JSON keys: {overrides}")
    if mode == "null":
        return
    for key, value in overrides.items():
        if key in {"gate_allowed_sources", "rerank_candidate_mode"}:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"expected nonempty string: {key}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"expected finite nonnegative number: {key}")
            if key.startswith("online_adaptation.") and key.rsplit(".", 1)[1] not in {
                    "failure_threshold", "min_reflect_confidence"} and (not isinstance(value, int) or value < 1):
                raise ValueError(f"expected positive integer: {key}")
            if key in {"ttt.progress_floor", "online_adaptation.failure_threshold",
                       "online_adaptation.min_reflect_confidence"} and value > 1:
                raise ValueError(f"expected fraction within [0,1]: {key}")
            if key in {"ttt.lr", "ttt.max_drift_m"} and value == 0:
                raise ValueError(f"expected positive value: {key}")
        OmegaConf.update(cfg, key, value, force_add=True)
    cfg.gate_min_rise = settings()["threshold"]
