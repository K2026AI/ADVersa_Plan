"""HUGSIM-only ablations: exact threshold injection plus optional guarded TTT."""
import json
from pathlib import Path

import numpy as np
import torch
from navsim.common.dataclasses import Trajectory

from arbwam.stage2.engine.memory_skill_selector import render_scene_condition
from arbwam.stage2.engine.navsim_adapter import scene_state_summary
from arbwam.stage2.engine.risk_gate import RiskGateDecision, risk_curve_signals
from arbwam.stage2.planner.risk_dit_ttt_agent import RiskDriveJEPADiTTTTTAgent
from tuning_config import settings
from tuning_generator import base_language_model


def threshold_allows(rise, threshold, policy):
    if not np.isfinite(rise):
        raise ValueError("nonfinite Stage-1 risk rise")
    return policy == "always" or float(rise) >= float(threshold)


def materialize_direct(selector, pick):
    """Explicit within-bank backoff for an otherwise uncovered direct ablation."""
    pick = dict(pick, memory_backoff="none")
    if pick.get("condition_text"):
        return pick
    from arbwam.skills.impl_prototype import PrototypeSkill
    prototypes = [p for p in getattr(selector.bank, "prototypes", []) if not p.get("quarantined")]
    exact = [p for p in prototypes if (p["actor"], p["intention"]) == (pick["actor"], pick["intention"])]
    same_actor = [p for p in prototypes if p["actor"] == pick["actor"]]
    candidates = exact or same_actor or prototypes
    if not candidates:
        raise ValueError("direct injection requires a nonempty usable prototype memory")
    proto = max(candidates, key=lambda p: (selector.bank._specificity(p, pick), selector.bank._priority(p), p["id"]))
    skill = PrototypeSkill(proto)
    pick.update(skill_id=skill.id, condition_text=render_scene_condition(skill, pick, live_proto=proto),
                memory_backoff="exact_key_relaxed" if exact else "same_actor" if same_actor else "global",
                retrieved_actor=proto["actor"], retrieved_intention=proto["intention"])
    return pick


class HugSimTuningAgent(RiskDriveJEPADiTTTTTAgent):
    def initialize(self):
        super().initialize()
        # Static mode also loads the large risk models before the first step's
        # watchdog starts; TTT/reflection already initialize them in the parent.
        with torch.inference_mode(False):
            self._ensure_risk_modules(next(self._model.parameters()).device)

    def _select_rerank_skill(self, *args, **kwargs):
        pick = super()._select_rerank_skill(*args, **kwargs)
        generator = self._memory_selector.generator
        if self._gate_log_path:
            path = Path(self._gate_log_path).parent / "generation.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps({"source": pick.get("source"), "reason": pick.get("reason"),
                                         **getattr(generator, "last_audit", {})}) + "\n")
        return pick

    def run_adaptation_pass(self, force=False):
        if self._adaptor and settings()["generator"] == "base_greedy":
            with base_language_model(self._memory_selector.generator.llm):
                return super().run_adaptation_pass(force=force)
        return super().run_adaptation_pass(force=force)

    @torch.no_grad()
    def compute_trajectory(self, agent_input, scene=None):
        tuning = settings()
        if tuning["policy"] == "guarded":
            return super().compute_trajectory(agent_input, scene)
        if tuning["policy"] not in {"threshold", "always"}:
            raise ValueError("HugSimTuningAgent requires threshold, always or guarded policy")
        self.eval()
        device = next(self._model.parameters()).device
        self._ensure_risk_modules(device)
        features = self._batched_features(agent_input, device)
        null = self.forward(features)["trajectory"][0].float().cpu().numpy()
        state = scene_state_summary(agent_input)
        vfeats, meds, acts = self._rollout.context_features([agent_input])
        token_seed = self._token_seed(agent_input, state)
        pick = materialize_direct(self._memory_selector, self._select_rerank_skill(vfeats[0], state, token_seed))
        res = self._rollout.rollout(vfeats, meds, acts, [pick["condition_text"]])[0]
        curve = risk_curve_signals(res["risk_curve"])
        inject = threshold_allows(curve["risk_rise"], tuning["threshold"], tuning["policy"])
        plan = null
        update = None
        if inject:
            risk_features = dict(features,
                risk_tokens=torch.as_tensor(np.asarray(res["risk_tokens"], np.float32), device=device)[None],
                has_risk=torch.ones(1, dtype=torch.bool, device=device))
            if self._updater is not None:
                # Existing updater retains its objective checks, drift bound and rollback.
                # These govern adapter updates; they do not cancel threshold injection.
                def verify(candidate):
                    return "" if torch.isfinite(candidate).all() else "nonfinite_plan"
                update = self._ttt_update(features, res, null, verify_plan=verify)
            plan = self.forward(risk_features)["trajectory"][0].float().cpu().numpy()
        if not np.isfinite(plan).all():
            raise ValueError("nonfinite final trajectory")
        reason = "direct_all" if inject and tuning["policy"] == "always" else "direct_threshold" if inject else "below_threshold"
        self.last_gate_decision = RiskGateDecision(inject, reason, {
            **curve, "threshold": tuning["threshold"], "policy": tuning["policy"],
            "select_source": pick["source"], "original_ignited": bool(res["ignited"]),
            "memory_backoff": pick["memory_backoff"], "memory_eligible": bool(pick.get("eligible", True)),
            "selected_name": "risk" if inject else "null"})
        self._write_gate_log(token_seed, pick, res)
        self._write_rerank_log(token_seed, pick, {
            "selected_name": "risk" if inject else "null", "policy": tuning["policy"],
            "ttt": update, "memory_backoff": pick["memory_backoff"]})
        if self._collector is not None:
            start = min(max(int(self._ttt_cfg.get("grace_steps", 2)), 0), len(null)-1)
            clearance = float(np.linalg.norm(plan[start:, :2]-res["tau_risk"][start:, :2], axis=-1).min())
            self._collector.record(
                token=str(self._eval_token or token_seed), actor=pick["actor"], intention=pick["intention"],
                skill_id=pick["skill_id"], ignited=bool(res["ignited"]), inject=inject, gate_reason=reason,
                confidence=float(pick.get("confidence", 0)), risk_peak=curve["risk_rise"],
                min_clearance=clearance, progress_ratio=float(np.linalg.norm(plan[-1, :2])/max(np.linalg.norm(null[-1, :2]), .5)),
                bank_version=pick.get("bank_version", 0), scene_context={"ego": state,
                    "context": pick.get("context", {}), "visual_abduction": pick.get("reason", "")})
            self.run_adaptation_pass()
        return Trajectory(plan, self._trajectory_sampling)
