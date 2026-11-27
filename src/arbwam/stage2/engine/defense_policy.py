"""Qwen prevention tokens -> bounded ego policy, never fabricated waypoints.

This module only accepts observable scene descriptors. The imagined ego risk
trajectory describes a behaviour, not the location of a collidable road agent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math

import numpy as np

POLICY_VERSION = "ego_defense_v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    default=str).encode()).hexdigest()


def json_object(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(str(text)):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(str(text)[i:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    return {}


@dataclass(frozen=True)
class DefensePolicy:
    applicable: bool = False
    longitudinal: str = "maintain"
    speed_ratio: float = 1.0
    lateral: str = "hold_route"
    confidence: float = 0.0
    evidence_sid: str = ""
    reason: str = "unverified_policy"
    version: str = POLICY_VERSION

    def to_dict(self):
        return asdict(self)


def validate_policy(obj, evidence):
    """Fail closed: neither a Qwen claim nor a malformed number is evidence."""
    default = DefensePolicy()
    if not isinstance(obj, dict) or obj.get("applicable") is not True:
        return default
    action = obj.get("longitudinal")
    if action not in {"maintain", "caution", "brake", "yield"}:
        return default
    if obj.get("lateral", "hold_route") != "hold_route":
        return default
    try:
        ratio, confidence = float(obj["speed_ratio"]), float(obj["confidence"])
    except (KeyError, TypeError, ValueError):
        return default
    limits = {"maintain": (.97, 1.02), "caution": (.90, 1.),
              "brake": (.80, .98), "yield": (.75, .95)}
    lo, hi = limits[action]
    sid = str(obj.get("evidence_sid", ""))
    if (not math.isfinite(ratio) or not lo <= ratio <= hi
            or not math.isfinite(confidence) or not .5 <= confidence <= 1
            or sid not in {str(e["sid"]) for e in evidence}
            or not str(obj.get("reason", "")).strip()):
        return default
    return DefensePolicy(True, action, ratio, "hold_route", confidence, sid,
                         str(obj["reason"])[:400])


def memory_defense(proto):
    return {"skill_id": proto.get("id", ""),
            "prevention": proto.get("prevention", ""),
            "causal": proto.get("causal", ""),
            "canonical": proto.get("canonical", ""),
            "evidence": proto.get("defense_evidence", [])}


def defense_prompt(memory, state, proposal, risk):
    # NO expert/safe future or official metrics may be passed here.
    risk = np.asarray(risk, np.float64)
    proposal = {key: proposal[key] for key in ("actor", "intention", "region",
                "reason", "context", "behavior_precursor", "source", "confidence")
                if key in proposal}
    summary = {"ego_future_endpoint_m": risk[-1, :2].round(2).tolist(),
               "ego_future_heading_rad": round(float(risk[-1, 2]), 3)}
    return (
        "You are RCPlaner's ego defensive-driving agent. Read the prevention "
        "advice tokens and same-accident cause/advice evidence below. Adapt ONLY "
        "ego's response to the CURRENT observed scene and supported risk mechanism. "
        "The predicted trajectory belongs to EGO, NOT another vehicle or obstacle. "
        "Never interpret distance from it as collision clearance. Never invent "
        "road geometry, actors, map access or future observations. Evidence advice "
        "may address another driver: only use it if an ego-executable response "
        "is causally justified. Otherwise applicable=false. Do not emit coordinates. "
        "Lateral policy is hold_route: follow the reference route, no speculative "
        "lane change. speed_ratio means horizon distance relative to the "
        "unmodified current-scene reference plan, NOT relative to the imagined "
        "crash path. Bounds: maintain .97-1.02; caution .90-1; brake .80-.98; "
        "yield .75-.95. Numerical safety checks can veto your policy. "
        "Return ONLY JSON: applicable (bool), longitudinal "
        "(maintain/caution/brake/yield), speed_ratio (number), lateral=hold_route, "
        "evidence_sid (copy a provided paired evidence sid), confidence (0..1), "
        "reason (explain cause -> prevention -> ego action in <=45 words).\n"
        + json.dumps({"risk_memory": memory, "observations": state,
                      "visual_abduction": proposal, "imagined_ego_risk": summary},
                     ensure_ascii=True, default=str)
    )


class DefenseAgent:
    def __init__(self, llm, cache=None):
        self.llm = llm
        self.cache = cache if cache is not None else {}

    def propose(self, memory, state, proposal, risk):
        prompt = defense_prompt(memory, state, proposal, risk)
        key = digest({"prompt": prompt, "version": POLICY_VERSION})
        if key in self.cache:
            return DefensePolicy(**self.cache[key]), {"prompt_sha256": key, "cached": True}
        answer = self.llm.chat(prompt, max_new_tokens=256)
        policy = validate_policy(json_object(answer), memory.get("evidence", []))
        self.cache[key] = policy.to_dict()
        return policy, {"prompt_sha256": key, "cached": False,
                        "raw_response": answer, "prevention_sha256": digest(memory)}


def retime(reference, ratio):
    """Resample along the same route, including ego origin, preserving heading."""
    ref = np.asarray(reference, np.float64)
    path = np.concatenate([np.zeros((1, 3)), ref])
    path[:, 2] = np.unwrap(path[:, 2])
    times = np.arange(len(path)) * .5
    query = np.clip(times[1:] * ratio, 0, times[-1])
    out = np.stack([np.interp(query, times, path[:, i]) for i in range(3)], axis=1)
    out[:, 2] = (out[:, 2] + np.pi) % (2 * np.pi) - np.pi
    return out.astype(np.float32)


def policy_candidates(reference, policy):
    if not policy.applicable:
        return np.empty((0, *np.asarray(reference).shape), np.float32)
    ratios = sorted({float(np.clip(policy.speed_ratio + delta, .75, 1.02))
                     for delta in (-.02, 0, .02)})
    return np.stack([retime(reference, ratio) for ratio in ratios])


def path_length(trajectories):
    arr = np.asarray(trajectories)
    origin = np.zeros((*arr.shape[:-2], 1, 2))
    return np.linalg.norm(np.diff(np.concatenate([origin, arr[..., :2]], axis=-2),
                                  axis=-2), axis=-1).sum(axis=-1)


def policy_scores(candidates, reference, policy):
    cands = np.asarray(candidates, np.float64)
    ref = np.asarray(reference, np.float64)
    ratio = path_length(cands) / max(float(path_length(ref)), .5)
    # Compare against a retimed route, not world y=0 (which rejects real turns).
    targets = np.stack([retime(ref, min(float(r), 1.)) for r in ratio])
    route_error = np.linalg.norm(cands[..., :2] - targets[..., :2], axis=-1).mean(-1)
    error = np.abs(ratio - policy.speed_ratio)
    score = np.exp(-8 * error - .5 * route_error)
    valid = (np.isfinite(cands).all(axis=(1, 2)) & (error <= .06)
             & (route_error <= .8))
    if policy.longitudinal != "maintain":
        valid &= ratio <= 1.02
    if not policy.applicable:
        valid[:] = False
    return {"score": score, "valid": valid, "distance_ratio": ratio,
            "route_error": route_error}


def physical_mask(candidates, speed_mps):
    c = np.asarray(candidates, np.float64)
    pos = np.concatenate([np.zeros((len(c), 1, 2)), c[..., :2]], axis=1)
    vel = np.diff(pos, axis=1) / .5
    speed = np.linalg.norm(vel, axis=-1)
    accel = np.diff(np.concatenate([np.full((len(c), 1), max(speed_mps, 0)), speed],
                                   axis=1), axis=1) / .5
    heading = np.unwrap(np.concatenate([np.zeros((len(c), 1)), c[..., 2]], axis=1))
    yaw_rate = np.abs(np.diff(heading, axis=1)) / .5
    return (np.isfinite(c).all(axis=(1, 2)) & (speed.max(-1) <= max(speed_mps * 1.5, 8.))
            & (accel.max(-1) <= 4.5) & (accel.min(-1) >= -6.)
            & (yaw_rate.max(-1) <= .9))
