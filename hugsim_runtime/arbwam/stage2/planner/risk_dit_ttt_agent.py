"""Final-planner gradient TTT and evidence-gated, shared risk memory evolution.

Updates use current observations and frozen JEPA predictions only. Official
scores, metric caches and future annotations must never enter this agent.
Synchronous reflection is the reproducible default; async is deployment-only.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.common.dataclasses import AgentInput, Scene, Trajectory

from arbwam.skills.build_skill_bank import QwenText
from arbwam.stage2.engine.feedback_collector import FeedbackCollector
from arbwam.stage2.engine.navsim_adapter import scene_state_summary
from arbwam.stage2.engine.online_bank_adaptor import OnlineBankAdaptor
from arbwam.stage2.engine.risk_gate import RiskGateDecision, decide_risk_gate, risk_curve_signals
from arbwam.stage2.engine.ttt_objective import TTTConfig
from arbwam.stage2.engine.ttt_updater import TestTimeUpdater
from arbwam.stage2.planner.risk_dit_agent import RiskDriveJEPADiTRerankAgent
from arbwam.stage2.planner.drive_jepa_pf_compat import stack_camera_features


class RiskDriveJEPADiTTTTTAgent(RiskDriveJEPADiTRerankAgent):
    def __init__(self, trajectory_sampling: TrajectorySampling, pretrain_pt_path: str,
                 checkpoint_path: Optional[str] = None, skill_bank_path=None,
                 stage1_ckpt=None, ttt=None, online_adaptation=None,
                 ttt_log_path=None, ttt_snapshot_dir=None, **kwargs):
        super().__init__(trajectory_sampling=trajectory_sampling,
                         pretrain_pt_path=pretrain_pt_path,
                         checkpoint_path=checkpoint_path, skill_bank_path=skill_bank_path,
                         stage1_ckpt=stage1_ckpt, **kwargs)
        self._ttt_cfg = dict(ttt or {})
        self._online_cfg = dict(online_adaptation or {})
        self._ttt_enabled = bool(self._ttt_cfg.get("enable", False))
        self._online_enabled = bool(self._online_cfg.get("enable", False))
        self._ttt_log_path = ttt_log_path
        self._ttt_snapshot_dir = ttt_snapshot_dir
        self._updater = None
        self._collector = None
        self._adaptor = None
        self._adapt_thread = None
        self._stop_adapt = threading.Event()
        self._shutdown_done = False
        self._ttt_step_count = 0
        self._ttt_records = []

    def name(self):
        return "risk_drive_jepa_dit_ttt_agent"

    def initialize(self):
        super().initialize()
        if not (self._ttt_enabled or self._online_enabled):
            return
        if self._ttt_enabled and any(float(os.environ.get(key, "0")) != 0 for key in
                                    ("DIT_DEPLOY_ETA", "DIT_SAMPLING_NOISE_FLOOR")):
            raise ValueError("TTT verification requires deterministic deployment sampling")
        with torch.inference_mode(False):
            device = next(self._model.parameters()).device
            self.eval()
            self._ensure_risk_modules(device)
            if self._ttt_enabled and self._updater is None:
                fields = TTTConfig.__dataclass_fields__
                objective = TTTConfig(**{k: v for k, v in self._ttt_cfg.items() if k in fields})
                self._updater = TestTimeUpdater(
                    planner=self._model, cfg=objective,
                    lr=float(self._ttt_cfg.get("lr", 1e-5)),
                    max_drift_m=float(self._ttt_cfg.get("max_drift_m", 0.5)),
                    bottleneck=int(self._ttt_cfg.get("bottleneck", 32)),
                    snapshot_dir=self._ttt_snapshot_dir,
                    seed=int(self._ttt_cfg.get("seed", 0)))
                print(f"[ttt] final DiT risk adapter: {sum(p.numel() for p in self._updater.params)} parameters",
                      flush=True)
            if self._online_enabled and self._adaptor is None:
                if self._memory_selector is None:
                    raise ValueError("online reflection requires a persisted risk memory")
                out = Path(self._online_cfg.get("output_dir") or "arbwam_data/skills/memory/online")
                memory_path = self._online_cfg.get("memory_path") or str(out / "feedback.jsonl")
                keys = ("window_size", "check_interval", "failure_threshold",
                        "confidence_floor", "risk_peak_floor")
                self._collector = FeedbackCollector(memory_path,
                    **{k: self._online_cfg[k] for k in keys if k in self._online_cfg})
                asynchronous = bool(self._online_cfg.get("asynchronous", False))
                generator = self._memory_selector.generator
                llm = (QwenText(path=self._online_cfg.get("llm_path"), device=str(device))
                       if asynchronous else QwenText.from_model(generator.llm, generator.tokenizer))
                self._adaptor = OnlineBankAdaptor(
                    self._skill_bank_path, self._collector, llm=llm,
                    memory_store=self._memory_selector.memory_store, output_dir=out,
                    reflection_interval_seconds=(float(self._online_cfg.get("update_interval_seconds", 30))
                                                 if asynchronous else 0),
                    max_reflections_per_round=int(self._online_cfg.get("max_reflections_per_round", 3)),
                    safe_verify_samples=int(self._online_cfg.get("safe_verify_samples", 10)),
                    min_reflect_confidence=float(self._online_cfg.get("min_reflect_confidence", 0.5)),
                    max_memory_entries=int(self._online_cfg.get("max_memory_entries", 1024)))
                if asynchronous:
                    self._adapt_thread = threading.Thread(target=self._adaptation_loop, daemon=True)
                    self._adapt_thread.start()
                print(f"[memory] shared evolving risk memory; asynchronous={asynchronous}", flush=True)
        atexit.register(self.shutdown)

    def _adaptation_loop(self):
        while not self._stop_adapt.wait(5):
            try:
                self.run_adaptation_pass()
            except Exception as exc:
                print(f"[memory] reflection pass failed: {exc}", flush=True)

    def _ttt_update(self, features, res, tau_null, verify_plan=None):
        # Inference tensors cannot be saved for backward. Clone after leaving
        # the scorer's inference context, keeping all JEPA outputs detached.
        with torch.inference_mode(False), torch.enable_grad():
            camera = (stack_camera_features(features, self._history_frames)
                      if self._double_image else features["camera_feature"]).detach().clone()
            status = features["status_feature"].detach().clone()
            risk = torch.as_tensor(np.asarray(res["risk_tokens"], np.float32),
                                   device=camera.device)[None].clone()
            risk_body = torch.as_tensor(np.asarray(res["tau_risk"], np.float32),
                                        device=camera.device)[None].clone()
            null = torch.as_tensor(np.asarray(tau_null, np.float32),
                                   device=camera.device)[None].clone()

            def replan():
                return self._model.sample_adaptive_trajectories(camera, status, risk, seed=0)[:, 0]

            before = replan()
            record = self._updater.step(before, risk_body, null,
                                        before.detach().clone(), replan=replan, verify_plan=verify_plan)
        record.update(token=str(self._eval_token or ""), step=self._ttt_step_count)
        self._ttt_step_count += 1
        self._ttt_records.append(record)
        self._ttt_records = self._ttt_records[-100:]
        if self._ttt_log_path:
            path = Path(self._ttt_log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return record

    @torch.no_grad()
    def compute_trajectory(self, agent_input: AgentInput, scene: Optional[Scene] = None):
        if not (self._ttt_enabled or self._online_enabled):
            return super().compute_trajectory(agent_input, scene)
        self.eval()
        device = next(self._model.parameters()).device
        self._ensure_risk_modules(device)
        features = self._batched_features(agent_input, device)
        tau_null = self.forward(features)["trajectory"][0].float().cpu().numpy()
        state = scene_state_summary(agent_input)
        vfeats, meds, acts = self._rollout.context_features([agent_input])
        token_seed = self._token_seed(agent_input, state)
        pick = self._select_rerank_skill(vfeats[0], state, token_seed)
        if pick.get("eligible") is False:
            self.last_gate_decision = RiskGateDecision(False, "memory_ineligible", {})
            self._write_gate_log(token_seed, pick, {"ignited": False})
            self._write_rerank_log(token_seed, pick, {"selected_name": "null", "memory_retired": True})
            return Trajectory(tau_null, self._trajectory_sampling)
        res = self._rollout.rollout(vfeats, meds, acts, [pick["condition_text"]])[0]
        risk_features = dict(features)
        risk_features["risk_tokens"] = torch.as_tensor(
            np.asarray(res["risk_tokens"], np.float32), device=device)[None]
        risk_features["has_risk"] = torch.ones(1, dtype=torch.bool, device=device)
        tau_risk = (self.forward(risk_features)["trajectory"][0].float().cpu().numpy()
                    if res["ignited"] else tau_null)
        gd = decide_risk_gate(res["risk_curve"], res["tau_risk"], tau_null, tau_risk,
                              pick["source"], state, self._gate_cfg,
                              select_confidence=pick.get("confidence"))
        names, cands, conf, pdms = self._candidate_pool(
            tau_null, tau_risk if res["ignited"] else None, None, None, None)
        best, _ = self._score_candidates(names, cands, conf, pdms,
                                        tau_null, res["tau_risk"], res["risk_curve"])
        would_inject = (gd.inject and res["ignited"] and names[best] != "null")
        if would_inject and self._drivable_guard and self._drivable_veto(tau_null, cands[best], scene):
            would_inject = False

        def verify_plan(plan):
            candidate = plan[0].detach().float().cpu().numpy()
            gate = decide_risk_gate(res["risk_curve"], res["tau_risk"], tau_null, candidate,
                                   pick["source"], state, self._gate_cfg,
                                   select_confidence=pick.get("confidence"))
            if not gate.inject:
                return f"post_update_gate:{gate.reason}"
            if self._drivable_guard and self._drivable_veto(tau_null, candidate, scene):
                return "post_update_drivable_veto"
            return ""

        record = None
        if self._updater is not None and would_inject:
            try:
                record = self._ttt_update(features, res, tau_null, verify_plan)
            except Exception as exc:
                self._updater.rollback()
                print(f"[ttt] update failed, restored adapter: {exc}", flush=True)
            tau_risk = self.forward(risk_features)["trajectory"][0].float().cpu().numpy()
            gd = decide_risk_gate(res["risk_curve"], res["tau_risk"], tau_null, tau_risk,
                                 pick["source"], state, self._gate_cfg,
                                 select_confidence=pick.get("confidence"))
        names, cands, conf, pdms = self._candidate_pool(
            tau_null, tau_risk if res["ignited"] else None, None, None, None)
        best, signals = self._score_candidates(names, cands, conf, pdms,
                                              tau_null, res["tau_risk"], res["risk_curve"])
        if not gd.inject or not res["ignited"]:
            best = names.index("null")
        vetoed = (names[best] != "null" and self._drivable_guard and
                  self._drivable_veto(tau_null, cands[best], scene))
        if vetoed:
            best = names.index("null")
        signals.update(rollout_ignited=bool(res["ignited"]), selected_name=names[best],
                       gate_reason=gd.reason, bank_version=pick.get("bank_version", 0))
        if record:
            signals["ttt"] = {k: record[k] for k in ("accepted", "reason")}
        actual_inject = names[best] != "null"
        reason = ("drivable_veto" if vetoed else "rerank_selected_null"
                  if gd.inject and not actual_inject else gd.reason)
        self.last_gate_decision = replace(gd, inject=actual_inject, reason=reason,
            signals={**gd.signals, "gate_allowed": gd.inject, "selected_name": names[best]})
        self._write_gate_log(token_seed, pick, res)
        self._write_rerank_log(token_seed, pick, signals)
        if self._collector is not None:
            curve = risk_curve_signals(res["risk_curve"])
            start = min(max(int(self._ttt_cfg.get("grace_steps", 2)), 0), len(tau_null) - 1)
            clearance = np.linalg.norm(cands[best][start:, :2] - res["tau_risk"][start:, :2], axis=-1).min()
            self._collector.record(
                token=str(self._eval_token or token_seed), actor=pick["actor"],
                intention=pick["intention"], skill_id=pick["skill_id"],
                ignited=bool(res["ignited"]), inject=names[best] != "null",
                gate_reason=reason, confidence=float(pick.get("confidence", 0)),
                risk_peak=curve["risk_rise"], min_clearance=float(clearance),
                progress_ratio=float(np.linalg.norm(cands[best][-1, :2]) /
                                     max(np.linalg.norm(tau_null[-1, :2]), 0.5)),
                bank_version=pick.get("bank_version", 0),
                scene_context={"context": pick.get("context", {}),
                               "region": pick.get("region"),
                               "behavior_precursor": pick.get("behavior_precursor", ""),
                               "visual_abduction": pick.get("reason", ""),
                               "ego": state})
            if self._adapt_thread is None:
                self.run_adaptation_pass()
        return Trajectory(cands[best], self._trajectory_sampling)

    def run_adaptation_pass(self, force=False):
        return self._adaptor.check_and_maybe_update(force=force) if self._adaptor else []

    def get_adaptation_status(self):
        return {"ttt_enabled": self._updater is not None,
                "ttt_stats": self._updater.stats.as_dict() if self._updater else {},
                "memory": self._adaptor.get_status() if self._adaptor else {}}

    def dump_ttt_state(self, path=None):
        if self._updater is None:
            return None
        target = path or str(Path(self._ttt_snapshot_dir or "arbwam_data/stage2/runs/ttt") / "risk_adapter.pt")
        self._updater.dump_state(target)
        return target

    def shutdown(self):
        if self._shutdown_done:
            return
        self._stop_adapt.set()
        if self._adapt_thread is not None:
            self._adapt_thread.join()
        self.run_adaptation_pass(force=True)
        if self._adaptor:
            self._adaptor.flush()
        self.dump_ttt_state()
        root = (Path(self._online_cfg.get("output_dir"))
                if self._online_cfg.get("output_dir") else
                Path(self._ttt_snapshot_dir) if self._ttt_snapshot_dir else None)
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
            (root / "adaptation_status.json").write_text(
                json.dumps(self.get_adaptation_status(), indent=2))
        self._shutdown_done = True
