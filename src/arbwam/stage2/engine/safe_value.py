"""Step C — safe value ranking -> tau_safe (PLAN §3, SafeAlign Alg.1 CSP idea).

Candidate pool = anchor vocabulary (8192.npy, 40@10Hz -> downsampled 8@2Hz,
same PAD recipe `poses[:, 4::5]`) + the expert trajectory. Each candidate gets:

  pdms        the official six-subscore PDM score (same simulator+scorer as
              evaluation — transform is the zero-velocity path the LQR ignores)
  avoid       risk-avoidance score in [0, 1]: the rolled-out tau_risk is a
              virtual risk body moving along its trajectory; score ramps with
              the worst-case clearance, with a TTC-flavored weighting that
              penalizes early closeness more than late
  safe_value  pdms * avoid   (multiplicative gate: either zero vetoes)

tau_safe = argmax safe_value. If the expert already clears the risk (or the
argmax is ~the expert), the sample is flagged low_conflict for down-weighting
in Phase-2 training.

Compute note: scoring is CPU-bound and vectorized over proposals inside
PDMScorer; the pool is pre-filtered by kinematic compatibility with the ego
speed and subsampled to k_candidates so a scene stays ~seconds, not minutes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import interp1d

from navsim.common.dataclasses import Trajectory
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    MultiMetricIndex, WeightedMetricIndex)
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

HORIZON_S = 4.0


def _fast_transform_trajectory(
    pred_trajectory: Trajectory,
    target_sampling: TrajectorySampling,
    initial_ego_state,
) -> np.ndarray:
    """Interpolate relative 2 Hz poses onto the 10 Hz PDM proposal grid.

    NAVSIM v2.2 removed the old ``fast_transform_trajectory`` helper from
    ``navsim.evaluate.pdm_score``. Keep this local compatibility helper for
    the custom safe-value ranker; the official scorer remains unchanged.
    """
    source_sampling = pred_trajectory.trajectory_sampling
    t_src = np.arange(
        0.0,
        source_sampling.time_horizon + source_sampling.interval_length,
        source_sampling.interval_length,
    )
    t_target = np.arange(
        0.0,
        target_sampling.time_horizon + target_sampling.interval_length,
        target_sampling.interval_length,
    )

    relative_poses = np.asarray(pred_trajectory.poses, dtype=np.float64)
    origin = initial_ego_state.rear_axle
    cos_heading = np.cos(origin.heading)
    sin_heading = np.sin(origin.heading)
    rotation = np.array(
        [[cos_heading, -sin_heading], [sin_heading, cos_heading]],
        dtype=np.float64,
    )

    absolute_poses = np.empty((relative_poses.shape[0] + 1, 3), dtype=np.float64)
    absolute_poses[0] = [origin.x, origin.y, origin.heading]
    absolute_poses[1:, :2] = relative_poses[:, :2] @ rotation.T + [origin.x, origin.y]
    absolute_poses[1:, 2] = relative_poses[:, 2] + origin.heading
    absolute_poses[:, 2] = np.unwrap(absolute_poses[:, 2])

    interpolated = interp1d(t_src, absolute_poses, axis=0)(t_target)
    interpolated[:, 2] = (interpolated[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return interpolated


@dataclass
class SafeValueConfig:
    k_candidates: int = 384
    multi_target_count: int = 20
    multi_target_min_separation_m: float = 0.50
    d_veto: float = 2.0
    d_clear: float = 8.0
    ttc_decay: float = 0.5
    low_conflict_avoid: float = 0.9
    low_conflict_l2: float = 0.5
    grace_s: float = 1.0
    # EP/GT-preserving constraints. Candidates that fail these constraints
    # cannot displace the expert, regardless of their virtual-risk clearance.
    min_progress_ratio: float = 0.90
    max_ade_m: float = 1.50
    max_fde_m: float = 3.00
    max_pdms_drop: float = 0.02
    min_avoid_gain: float = 0.02
    # Progress term in the selection utility.  The legacy utility
    # (avoid + 0.25*pdms - 0.05*ade - 0.02*fde) contains no progress, so it
    # always picks the safest near-expert candidate and the resulting tau_safe
    # carries essentially no progress headroom (measured: 55% of targets are
    # byte-for-byte the expert).  Setting this > 0 rewards candidates that make
    # more forward progress, which is what the PDMS bottleneck needs.  0.0
    # reproduces the legacy behaviour exactly.
    progress_bonus: float = 0.0
    # How many feasible candidates are PERSISTED to the triplet.  The
    # separation-filtered ``multi_target_count`` set only reaches ~6.2 rows in
    # practice (measured on progfix_b15) even though ~16.3 rows pass the
    # feasibility filter and 385 enter the pool, so the Phase-2 bank has almost
    # no room to pick a further-driving-but-still-safe target.  When > 0 this
    # stores the top-N eligible candidates by PDMS (separation no longer
    # applies), together with their per-subscore PDMS breakdown so Phase-2 can
    # select inside the PDM-safe plateau instead of guessing.
    bank_store_count: int = 0
    bank_min_separation_m: float = 0.0


def avoid_scores(cands: np.ndarray, tau_risk: np.ndarray,
                 cfg: SafeValueConfig = SafeValueConfig()) -> dict:
    """Virtual risk body along tau_risk: per-step clearance -> scores.

    Shared by Phase-1 tau_safe ranking and Phase-3 injected evaluation, so
    training supervision and evaluation use the same geometry.

    All trajectories (risk included) depart from the ego position, so an
    absolute clearance requirement would veto everything near t=0. The
    required clearance is therefore zero for the first grace_s seconds and
    ramps linearly to full (d_veto/d_clear) at the horizon; ttc_decay softens
    late-step demands relative to early ones.

    cands (K, 8, 3), tau_risk (8, 3) — both metric ego frame.
    Returns dict: avoid (K,), violation (K,) bool [inside veto radius =
    virtual collision], min_clearance (K,) [m, post-grace],
    t_violation (K,) [s, first veto breach, inf if none].
    """
    d = np.linalg.norm(cands[:, :, :2] - tau_risk[None, :, :2], axis=-1)  # (K, 8)
    t = (np.arange(d.shape[1]) + 1) * 0.5                    # 0.5 .. 4.0 s
    ramp = np.clip((t - cfg.grace_s) / (HORIZON_S - cfg.grace_s), 0.0, 1.0)
    veto_t = cfg.d_veto * ramp[None]
    clear_t = cfg.d_clear * ramp[None]
    step = np.where(
        ramp[None] <= 0, 1.0,
        np.clip((d - veto_t) / np.maximum(clear_t - veto_t, 1e-6), 0.0, 1.0))
    if cfg.ttc_decay > 0:
        # late-step leniency: a near pass at 4 s hurts less than at 1 s
        step = 1.0 - (1.0 - step) * np.exp(-cfg.ttc_decay * (t - t[0]))[None]
    breach = d < veto_t                                       # (K, 8)
    violation = breach.any(axis=1)
    t_violation = np.where(violation, t[np.argmax(breach, axis=1)], np.inf)
    post = ramp > 0
    return {
        "avoid": step.min(axis=1) * ~violation,
        "violation": violation,
        "min_clearance": d[:, post].min(axis=1),
        "t_violation": t_violation,
    }


class SafeValueRanker:
    def __init__(self, anchors_path: str, cfg: SafeValueConfig = SafeValueConfig()):
        poses = np.load(anchors_path)                    # (8192, 40, 3) @10Hz
        self.anchors = poses[:, 4::5].astype(np.float64)  # (8192, 8, 3) @2Hz
        self.cfg = cfg
        self.sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
        self.traj_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
        self.simulator = PDMSimulator(self.sampling)
        self.scorer = PDMScorer(self.sampling)

    # ------------------------------------------------------------- candidates
    def _candidate_pool(self, tau_exp: np.ndarray, speed_mps: float,
                        token: str) -> np.ndarray:
        """Kinematics-filtered, deterministically subsampled pool; expert last."""
        prog = np.linalg.norm(self.anchors[:, -1, :2], axis=1)
        target = max(speed_mps, 0.3) * HORIZON_S
        ok = (prog > 0.25 * target) & (prog < 2.0 * target)
        if speed_mps < 1.5:                       # near-stop: allow staying put
            ok |= prog < 3.0
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            idx = np.argsort(np.abs(prog - target))[: self.cfg.k_candidates]
        if len(idx) > self.cfg.k_candidates:
            rng = np.random.default_rng(int(token[:8], 16) if
                                        all(c in "0123456789abcdef" for c in token[:8])
                                        else abs(hash(token)) % 2**32)
            idx = rng.choice(idx, self.cfg.k_candidates, replace=False)
        return np.concatenate([self.anchors[idx], tau_exp[None].astype(np.float64)])

    # ------------------------------------------------------------- pdm scores
    def _pdm_scores(self, cands: np.ndarray, metric_cache) -> dict:
        """cands (K, 8, 3) ego frame -> official PDMS + subscores per candidate."""
        initial_ego_state = metric_cache.ego_state
        states = np.stack([
            _fast_transform_trajectory(Trajectory(c.astype(np.float32), self.traj_sampling),
                                       self.sampling, initial_ego_state)
            for c in cands])                                       # (K, 41, 3)
        extended = np.zeros((*states.shape[:-1], 11), dtype=states.dtype)
        extended[..., :3] = states
        simulated = self.simulator.simulate_proposals(extended, initial_ego_state)
        total = self.scorer.score_proposals(
            simulated, metric_cache.observation, metric_cache.centerline,
            metric_cache.route_lane_ids, metric_cache.drivable_area_map)
        return {
            "total": np.asarray(total, np.float64),
            "no_collision": self.scorer._multi_metrics[MultiMetricIndex.NO_COLLISION].copy(),
            "drivable": self.scorer._multi_metrics[MultiMetricIndex.DRIVABLE_AREA].copy(),
            "progress": self.scorer._weighted_metrics[WeightedMetricIndex.PROGRESS].copy(),
            "ttc": self.scorer._weighted_metrics[WeightedMetricIndex.TTC].copy(),
            "comfort": self.scorer._weighted_metrics[WeightedMetricIndex.COMFORTABLE].copy(),
        }

    # ---------------------------------------------------------- risk avoidance
    def _avoid_scores(self, cands: np.ndarray, tau_risk: np.ndarray) -> np.ndarray:
        return avoid_scores(cands, tau_risk, self.cfg)["avoid"]

    # ------------------------------------------------------------------- rank
    def rank(self, metric_cache, tau_exp: np.ndarray, tau_risk: np.ndarray,
             speed_mps: float, token: str) -> dict:
        cands = self._candidate_pool(tau_exp, speed_mps, token)
        pdm = self._pdm_scores(cands, metric_cache)
        avoid = self._avoid_scores(cands, np.asarray(tau_risk, np.float64))
        exp_i = len(cands) - 1

        xy_error = np.linalg.norm(cands[..., :2] - tau_exp[None, ..., :2], axis=-1)
        ade = xy_error.mean(axis=1)
        fde = xy_error[:, -1]
        exp_progress = max(float(pdm["progress"][exp_i]), 1e-6)
        progress_ratio = pdm["progress"] / exp_progress
        feasible = (
            (progress_ratio >= self.cfg.min_progress_ratio)
            & (ade <= self.cfg.max_ade_m)
            & (fde <= self.cfg.max_fde_m)
            & (pdm["total"] >= pdm["total"][exp_i] - self.cfg.max_pdms_drop)
            & (pdm["no_collision"] >= pdm["no_collision"][exp_i])
            & (pdm["drivable"] >= pdm["drivable"][exp_i])
        )
        improvement = avoid - avoid[exp_i]
        feasible &= improvement >= self.cfg.min_avoid_gain

        # Safety ranks only within the EP/GT-compatible set. Expert is the
        # deterministic fallback when no proposal produces meaningful gain.
        # ``progress_bonus`` > 0 tilts the choice toward the most forward
        # candidate inside the feasible set (see SafeValueConfig).
        utility = (avoid + 0.25 * pdm["total"]
                   + self.cfg.progress_bonus * progress_ratio
                   - 0.05 * ade - 0.02 * fde)
        eligible = np.flatnonzero(feasible)
        best = int(eligible[np.argmax(utility[eligible])]) if len(eligible) else exp_i
        tau_safe = cands[best].astype(np.float32)

        # Preserve several high-quality, geometrically distinct safe futures.
        # The old pipeline only kept ``best``; that forced the planner to learn
        # one deterministic avoidance route even when several routes had nearly
        # identical offline PDM value.  The first candidate is always ``best``.
        target_count = max(int(self.cfg.multi_target_count), 1)
        chosen = [best]
        if len(eligible) > 1 and target_count > 1:
            ordered = eligible[np.argsort(utility[eligible])[::-1]]
            min_sep = float(self.cfg.multi_target_min_separation_m)
            for idx in ordered:
                idx = int(idx)
                if idx in chosen:
                    continue
                separation = min(
                    float(np.linalg.norm(cands[idx, ..., :2] - cands[j, ..., :2],
                                          axis=-1).mean())
                    for j in chosen
                )
                if separation >= min_sep:
                    chosen.append(idx)
                if len(chosen) >= target_count:
                    break
        if self.cfg.bank_store_count > 0 and len(eligible) > 1:
            # Persist a wide PDM-ranked bank instead of the small
            # separation-filtered set, so Phase-2 can trade progress for speed
            # only while staying on the PDM-safe plateau.
            keep_n = int(self.cfg.bank_store_count)
            ordered = eligible[np.argsort(pdm["total"][eligible])[::-1]]
            picked = [int(ordered[0])]
            min_sep = float(self.cfg.bank_min_separation_m)
            if min_sep > 0.0:
                for idx in ordered:
                    idx = int(idx)
                    if idx in picked:
                        continue
                    sep = min(float(np.linalg.norm(cands[idx, ..., :2] - cands[j, ..., :2],
                                                  axis=-1).mean()) for j in picked)
                    if sep >= min_sep:
                        picked.append(idx)
                    if len(picked) >= keep_n:
                        break
            else:
                picked = [int(i) for i in ordered[:keep_n]]
        else:
            picked = chosen
        safe_candidates = cands[picked].astype(np.float32)
        candidate_pdms = pdm["total"][picked].astype(np.float32)
        candidate_avoid = avoid[picked].astype(np.float32)
        candidate_value = (candidate_pdms * candidate_avoid).astype(np.float32)
        # Per-candidate subscore breakdown, so Phase-2 can enforce
        # "keep nc/da/ttc at or above the expert, then take the furthest
        # candidate" without re-running the PDM simulator.
        candidate_parts = {f"candidate_{k}": pdm[k][picked].astype(np.float32)
                           for k in ("no_collision", "drivable", "progress", "ttc")}
        candidate_parts["candidate_ade"] = ade[picked].astype(np.float32)
        candidate_parts["candidate_fde"] = fde[picked].astype(np.float32)
        low_conflict = bool(best == exp_i or avoid[exp_i] >= self.cfg.low_conflict_avoid
                            or ade[best] <= self.cfg.low_conflict_l2)
        return {
            "tau_safe": tau_safe,
            "safe_candidates": safe_candidates,
            "candidate_pdms": candidate_pdms,
            "candidate_avoid": candidate_avoid,
            "candidate_value": candidate_value,
            **candidate_parts,
            "safe_value": float(utility[best]),
            "safe_is_expert": best == exp_i,
            "low_conflict": low_conflict,
            "feasible_candidates": int(len(eligible)),
            "expert": {"pdms": float(pdm["total"][exp_i]), "avoid": float(avoid[exp_i]),
                       "safe_value": float(utility[exp_i])},
            "best": {k: float(v[best]) for k, v in pdm.items()} | {
                "avoid": float(avoid[best]), "ade_gt": float(ade[best]),
                "fde_gt": float(fde[best]), "progress_ratio": float(progress_ratio[best]),
                "avoid_gain": float(improvement[best])},
            "pool_size": len(cands),
        }


class DefenseSafeValueRanker(SafeValueRanker):
    """Prevention-compatible supervision, verified by real-scene PDM only.

    The imagined ego path is intentionally NOT used as an obstacle. Expert
    futures are confined to this offline label builder, never the Qwen prompt.
    """

    def rank(self, metric_cache, tau_exp, tau_risk, speed_mps, token, policy=None):
        from arbwam.stage2.engine.defense_policy import (
            DefensePolicy, physical_mask, policy_candidates, policy_scores)
        policy = policy or DefensePolicy()
        pool = self._candidate_pool(tau_exp, speed_mps, token)
        cands = np.concatenate([pool[:-1], policy_candidates(tau_exp, policy), pool[-1:]])
        exp_i = len(cands) - 1
        pdm = self._pdm_scores(cands, metric_cache)
        defense = policy_scores(cands, tau_exp, policy)
        error = np.linalg.norm(cands[..., :2] - tau_exp[None, ..., :2], axis=-1)
        ade, fde = error.mean(-1), error[:, -1]
        progress = pdm["progress"] / max(float(pdm["progress"][exp_i]), 1e-6)
        feasible = (defense["valid"] & physical_mask(cands, speed_mps)
                    & (progress >= self.cfg.min_progress_ratio)
                    & (ade <= self.cfg.max_ade_m) & (fde <= self.cfg.max_fde_m)
                    & (pdm["total"] >= pdm["total"][exp_i] - self.cfg.max_pdms_drop)
                    & (pdm["no_collision"] >= pdm["no_collision"][exp_i])
                    & (pdm["drivable"] >= pdm["drivable"][exp_i])
                    & (pdm["ttc"] >= pdm["ttc"][exp_i])
                    & (pdm["comfort"] >= pdm["comfort"][exp_i]))
        utility = (pdm["total"] + .20 * defense["score"]
                   + self.cfg.progress_bonus * progress - .02 * ade - .01 * fde)
        eligible = np.flatnonzero(feasible)
        best = int(eligible[np.argmax(utility[eligible])]) if len(eligible) else exp_i
        fallback = not len(eligible)
        count = max(self.cfg.bank_store_count or self.cfg.multi_target_count, 1)
        ordered = eligible[np.argsort(utility[eligible])[::-1]]
        picked = ordered[:count].tolist() if len(ordered) else [exp_i]
        parts = {f"candidate_{k}": pdm[k][picked].astype(np.float32)
                 for k in ("no_collision", "drivable", "progress", "ttc", "comfort")}
        return {"tau_safe": cands[best].astype(np.float32),
                "safe_candidates": cands[picked].astype(np.float32),
                "candidate_pdms": pdm["total"][picked].astype(np.float32),
                "candidate_avoid": defense["score"][picked].astype(np.float32),
                "candidate_value": utility[picked].astype(np.float32),
                "candidate_defense_valid": feasible[picked],
                "candidate_defense_score": defense["score"][picked].astype(np.float32),
                "candidate_ade": ade[picked].astype(np.float32),
                "candidate_fde": fde[picked].astype(np.float32), **parts,
                "safe_value": float(utility[best]), "safe_is_expert": best == exp_i,
                "low_conflict": bool(fallback or ade[best] <= self.cfg.low_conflict_l2),
                "defense_policy": policy.to_dict(), "defense_fallback": bool(fallback),
                "fallback_reason": ("policy_inapplicable" if not policy.applicable else
                                    "no_pdm_policy_compatible_candidate") if fallback else "",
                "feasible_candidates": len(eligible), "pool_size": len(cands),
                "expert": {"pdms": float(pdm["total"][exp_i]), "avoid": 1.,
                           "safe_value": float(utility[exp_i])},
                "best": {k: float(v[best]) for k, v in pdm.items()} | {
                    "ade_gt": float(ade[best]), "fde_gt": float(fde[best]),
                    "progress_ratio": float(progress[best]),
                    "defense_score": float(defense["score"][best])}}
