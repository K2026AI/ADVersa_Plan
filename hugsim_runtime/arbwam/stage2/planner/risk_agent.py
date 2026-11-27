"""Risk-conditioned agents for the official run_pdm_score pipeline.

Identical interface/features to DriveJEPAAgent; the model is
RiskDriveJEPAModel running with the learnable null-risk bank (no injection),
i.e. exactly the deployment mode on normal scenes. Injected evaluation (gate
#2) needs per-token risk tokens and runs through the Phase-3 script instead.
"""

import hashlib
import gc
import json
import os
from typing import Dict, Optional

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory

from arbwam.stage2.engine.card_selector import CardSelector, rule_fallback
from arbwam.stage2.engine.memory_skill_selector import MemorySkillSelector
from arbwam.stage2.engine.navsim_adapter import TauCalibration, scene_state_summary
from arbwam.stage2.engine.risk_gate import (
    RiskGateConfig, RiskGateDecision, decide_risk_gate, parse_allowed_sources,
    risk_curve_signals)
from arbwam.stage2.engine.risk_rollout import RiskRollout
from arbwam.stage2.engine.safe_value import avoid_scores
from arbwam.stage2.planner.drive_jepa_pf_compat import (
    DriveJEPAAgent, make_front_only_sensor_config, stack_camera_features)
from arbwam.stage2.planner.risk_model import RiskDriveJEPAModel


class RiskDriveJEPAAgent(DriveJEPAAgent):
    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        pretrain_pt_path: str,
        image_architecture: str = "vit_large",
        tf_d_model: int = 256,
        tf_d_ffn: int = 1024,
        tf_num_layers: int = 3,
        tf_num_head: int = 8,
        tf_dropout: float = 0.0,
        num_keyval: int = 129,
        lr: float = 1e-4,
        checkpoint_path: Optional[str] = None,
        front_only: bool = False,
        freeze_encoder: bool = True,
        double_image: bool = False,
        history_frames: int = 2,
        temporal_pool_mode: str = "mean",
        spatial_pool: int = 2,
        num_modes: int = 20,
        use_pdms_head: bool = False,
        mode_select_source: str = "confidence",
        mode_select_pdms_weight: float = 0.10,
    ):
        old_skip_vjepa = os.environ.get("VJEPA_SKIP_PRETRAIN_LOAD")
        if checkpoint_path:
            os.environ["VJEPA_SKIP_PRETRAIN_LOAD"] = "1"
        try:
            # Keyword form on purpose: a positional forward silently breaks
            # whenever the parent gains/renames a parameter (that is exactly how
            # the `spatial_pool` arity failure happened).  With keywords a
            # mismatch fails loudly naming the parameter instead.
            super().__init__(
                trajectory_sampling=trajectory_sampling,
                pretrain_pt_path=pretrain_pt_path,
                image_architecture=image_architecture,
                tf_d_model=tf_d_model,
                tf_d_ffn=tf_d_ffn,
                tf_num_layers=tf_num_layers,
                tf_num_head=tf_num_head,
                tf_dropout=tf_dropout,
                num_keyval=num_keyval,
                lr=lr,
                checkpoint_path=checkpoint_path,
                front_only=front_only,
                freeze_encoder=freeze_encoder,
                double_image=double_image,
                history_frames=history_frames,
                temporal_pool_mode=temporal_pool_mode,
                spatial_pool=spatial_pool,
            )
            if getattr(self, "_defer_legacy_model_init", False):
                return
            # The base agent ctor creates a plain Drive-JEPA model.  This class
            # immediately replaces it with the risk model, so release it before
            # building the real model to keep eval startup memory bounded.
            del self._model
            gc.collect()
            # swap in the risk-conditioned model (same ctor args as the base model)
            self._model = RiskDriveJEPAModel(
                trajectory_sampling, pretrain_pt_path, image_architecture, tf_d_model,
                tf_d_ffn, tf_num_layers, tf_num_head, tf_dropout, num_keyval,
                front_only, freeze_encoder, double_image, history_frames,
                temporal_pool_mode, spatial_pool,
                num_modes=num_modes,
                use_pdms_head=use_pdms_head,
                mode_select_source=mode_select_source,
                mode_select_pdms_weight=mode_select_pdms_weight)
        finally:
            if checkpoint_path:
                if old_skip_vjepa is None:
                    os.environ.pop("VJEPA_SKIP_PRETRAIN_LOAD", None)
                else:
                    os.environ["VJEPA_SKIP_PRETRAIN_LOAD"] = old_skip_vjepa

    def name(self) -> str:
        return "risk_drive_jepa_agent"

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        risk = features.get("risk_tokens")       # absent in standard eval -> null bank
        has = features.get("has_risk")
        if self._double_image:
            cam = stack_camera_features(features, self._history_frames)
            return self._model(cam, features["status_feature"], risk, has)
        return self._model(features["camera_feature"], features["status_feature"], risk, has)


class RiskDriveJEPAGatedAgent(RiskDriveJEPAAgent):
    """Official-eval compatible online risk policy.

    The NAVSIM scorer is unchanged: it calls this agent with the current
    AgentInput and receives one ordinary Trajectory. Internally the agent:

      1. computes the null-mode planner trajectory;
      2. runs frozen Stage-1 + Qwen card selection on the same visible history;
      3. computes the risk-conditioned trajectory;
      4. uses RiskGate to choose risk vs null.

    No future trajectory, metric cache, PDM score, or scene annotations are read.
    """

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        pretrain_pt_path: str,
        image_architecture: str = "vit_large",
        tf_d_model: int = 256,
        tf_d_ffn: int = 1024,
        tf_num_layers: int = 3,
        tf_num_head: int = 8,
        tf_dropout: float = 0.0,
        num_keyval: int = 129,
        lr: float = 1e-4,
        checkpoint_path: Optional[str] = None,
        front_only: bool = False,
        freeze_encoder: bool = True,
        double_image: bool = False,
        history_frames: int = 2,
        temporal_pool_mode: str = "mean",
        spatial_pool: int = 2,
        stage1_ckpt: Optional[str] = None,
        skill_bank_path: Optional[str] = None,
        skill_min_count: int = 1,
        skill_min_feedback: int = 12,
        skill_min_success_rate: float = 0.4,
        skill_min_mean_delta: float = -0.002,
        tau_alpha: float = 1.0,
        gate_min_rise: float = 3.2,
        gate_min_future_peak: Optional[float] = None,
        gate_allowed_sources: str = "qwen,qwen_retry",
        gate_max_null_avoid: float = 0.05,
        gate_max_null_clearance: float = 0.75,
        gate_max_t_violation: float = 2.5,
        gate_max_mean_shift: float = 3.0,
        gate_max_final_shift: float = 5.0,
        gate_min_progress_ratio: float = 0.75,
        gate_min_speed: float = 0.0,
        gate_min_qwen_confidence: Optional[float] = None,
        gate_log_path: Optional[str] = None,
        drivable_guard: bool = False,
        drivable_margin: float = 0.0,
        drivable_radius: float = 50.0,
        drivable_current_frame: int = 3,
        num_modes: int = 20,
        use_pdms_head: bool = False,
        mode_select_source: str = "confidence",
        mode_select_pdms_weight: float = 0.10,
    ):
        super().__init__(
            trajectory_sampling, pretrain_pt_path, image_architecture,
            tf_d_model, tf_d_ffn, tf_num_layers, tf_num_head, tf_dropout,
            num_keyval, lr, checkpoint_path, front_only, freeze_encoder,
            double_image, history_frames, temporal_pool_mode, spatial_pool,
            num_modes=num_modes, use_pdms_head=use_pdms_head,
            mode_select_source=mode_select_source,
            mode_select_pdms_weight=mode_select_pdms_weight)
        ws = os.environ.get("WS_ROOT", os.getcwd())
        self._stage1_ckpt = stage1_ckpt or f"{ws}/arbwam_data/runs/stage1_phaseA/ckpt_e45.pt"
        self._skill_bank_path = skill_bank_path
        self._skill_min_count = int(skill_min_count)
        self._skill_min_feedback = int(skill_min_feedback)
        self._skill_min_success_rate = float(skill_min_success_rate)
        self._skill_min_mean_delta = float(skill_min_mean_delta)
        self._tau_alpha = tau_alpha
        self._gate_cfg = RiskGateConfig(
            min_rise=gate_min_rise,
            min_future_peak=gate_min_future_peak,
            allowed_sources=parse_allowed_sources(gate_allowed_sources),
            max_null_avoid=gate_max_null_avoid,
            max_null_min_clearance_m=gate_max_null_clearance,
            max_t_violation_s=gate_max_t_violation,
            max_mean_shift_m=gate_max_mean_shift,
            max_final_shift_m=gate_max_final_shift,
            min_progress_ratio=gate_min_progress_ratio,
            min_speed_mps=gate_min_speed,
            min_qwen_confidence=gate_min_qwen_confidence,
        )
        # do-no-harm 可行域门(opt-in):注入前比较 risk vs null 轨迹离开可行域的点数，
        # risk 更差则否决注入。需要 scene(map_api)，故置 requires_scene。全程 try/except
        # 兜底：任何失败都回退到原始 gate 决策，绝不破坏评测。
        self._drivable_guard = bool(drivable_guard)
        self._drivable_margin = float(drivable_margin)
        self._drivable_radius = float(drivable_radius)
        self._drivable_current_frame = int(drivable_current_frame)
        self._drivable_vetoes = 0
        if self._drivable_guard:
            self.requires_scene = True
        self._rollout = None
        self._selector = None
        self._memory_selector = None
        self._card_text = {}
        self._card_spec = {}
        self._gate_log_path = gate_log_path
        self.last_gate_decision = None
        self._eval_token = None
        # Set by RiskDriveJEPADiTOnlineAgent / TTT agents so the base planner
        # stays inert (zero behaviour change) unless online mode is requested.
        self._feedback_recorder = None

    def set_feedback_recorder(self, recorder) -> None:
        """Install the per-frame feedback sink used by online evolution."""
        self._feedback_recorder = recorder

    def set_eval_token(self, token: str) -> None:
        """Set the official scorer token used to join diagnostics to PDM rows."""
        self._eval_token = str(token)

    def name(self) -> str:
        return "risk_drive_jepa_gated_agent"

    def get_sensor_config(self) -> SensorConfig:
        return make_front_only_sensor_config(include=[0, 1, 2, 3])

    def _ensure_risk_modules(self, device: torch.device) -> None:
        if self._rollout is None:
            self._rollout = RiskRollout(
                self._stage1_ckpt, device=str(device),
                calib=TauCalibration(alpha=self._tau_alpha))
            sd = torch.load(self._stage1_ckpt, map_location="cpu", weights_only=False)["model"]
            if self._skill_bank_path:
                self._memory_selector = MemorySkillSelector(
                    self._skill_bank_path, stage1_state=sd, device=str(device),
                    min_count=self._skill_min_count,
                    skill_min_feedback=self._skill_min_feedback,
                    skill_min_success_rate=self._skill_min_success_rate,
                    skill_min_mean_delta=self._skill_min_mean_delta,
                )
            else:
                # Legacy ablation only. Production dynamic-skill runs must pass
                # skill_bank_path and do not consult the fixed 25-card catalog.
                self._selector = CardSelector(stage1_ckpt=sd, device=str(device))
                from arbwam.skills.skill_cards import SKILL_CARDS
                self._card_text = {c["skill_id"]: c["risk_evolution"] for c in SKILL_CARDS}
                self._card_spec = {c["skill_id"]: c.get("skill_spec", {}) for c in SKILL_CARDS}
            del sd

    def _select_skill(self, vfeats: torch.Tensor, state: dict, token_seed: str) -> dict:
        if self._memory_selector is not None:
            return self._memory_selector.select(vfeats, state, token_seed)
        pick = self._selector.select(vfeats, state, token_seed)
        card_id = pick["card_id"]
        return {
            "skill_id": card_id,
            "actor": "",
            "intention": "",
            "reason": pick.get("reason", ""),
            "source": pick.get("source", "legacy_card"),
            "confidence": pick.get("confidence", 0.0),
            "mean_logprob": pick.get("mean_logprob"),
            "condition_text": self._card_text[card_id],
            "skill_spec": self._card_spec.get(card_id, {}),
            "memory_provider": "legacy_card",
        }

    @staticmethod
    def _token_seed(agent_input: AgentInput, state: dict) -> str:
        h = hashlib.sha1()
        img = np.asarray(agent_input.cameras[-1].cam_f0.image)
        if img.size:
            h.update(np.ascontiguousarray(img[::64, ::64]).tobytes())
        h.update(str(state).encode("utf-8"))
        return h.hexdigest()[:16]

    def _batched_features(self, agent_input: AgentInput,
                          device: torch.device) -> Dict[str, torch.Tensor]:
        features: Dict[str, torch.Tensor] = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        return {k: v.unsqueeze(0).to(device) for k, v in features.items()}

    @staticmethod
    def _mode_diagnostics(output: dict | None) -> dict:
        if not output or "trajectories" not in output:
            return {}
        trajectories = output["trajectories"][0].detach().float().cpu().numpy()
        confidence = output["confidence"][0].detach().float().cpu().numpy()
        diag = {
            "selected_mode": int(output["selected_mode"][0].item()),
            "mode_confidence": confidence.tolist(),
            "mode_trajectories": trajectories.tolist(),
            "mode_final_progress": [
                float(np.linalg.norm(mode[-1, :2])) for mode in trajectories
            ],
        }
        if "pdms_scores" in output:
            diag["pdms_scores"] = (
                output["pdms_scores"][0].detach().float().cpu().numpy().tolist()
            )
        return diag

    def _write_gate_log(self, token_seed: str, pick: dict, rollout: dict,
                        planner: dict | None = None) -> None:
        if not self._gate_log_path or self.last_gate_decision is None:
            return
        path = os.path.expanduser(self._gate_log_path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rec = {
            "eval_token": self._eval_token,
            "token_seed": token_seed,
            "planner_checkpoint": self._checkpoint_path,
            "stage1_checkpoint": self._stage1_ckpt,
            "skill_id": pick.get("skill_id"),
            "actor": pick.get("actor"),
            "intention": pick.get("intention"),
            "memory_provider": pick.get("memory_provider"),
            "skill_spec": pick.get("skill_spec", {}),
            "select_source": pick.get("source"),
            "select_confidence": pick.get("confidence"),
            "select_mean_logprob": pick.get("mean_logprob"),
            "select_reason": pick.get("reason"),
            "memory_eligible": pick.get("eligible"),
            "memory_reject_reason": pick.get("memory_reject_reason"),
            "memory_stats": pick.get("memory_stats"),
            "ignited": bool(rollout.get("ignited", False)),
            "inject": bool(self.last_gate_decision.inject),
            "gate_reason": self.last_gate_decision.reason,
            "signals": self.last_gate_decision.signals,
            "planner_modes": planner or {},
        }
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        except OSError:
            pass

    def _drivable_map_and_origin(self, scene):
        """Build (PDMDrivableMap, global-origin StateSE2) for the current frame.
        Returns (None, None) on any failure so the caller falls back safely."""
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.state_representation import (
            StateSE2, StateVector2D, TimePoint)
        from nuplan.common.actor_state.vehicle_parameters import (
            get_pacifica_parameters)
        from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import (  # noqa: E501
            PDMDrivableMap)

        idx = min(self._drivable_current_frame, len(scene.frames) - 1)
        gx, gy, gh = [float(v) for v in scene.frames[idx].ego_status.ego_pose[:3]]
        origin = StateSE2(gx, gy, gh)
        ego_state = EgoState.build_from_center(
            center=origin,
            center_velocity_2d=StateVector2D(0.0, 0.0),
            center_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(0),
            vehicle_parameters=get_pacifica_parameters(),
        )
        dmap = PDMDrivableMap.from_simulation(scene.map_api, ego_state,
                                              map_radius=self._drivable_radius)
        return dmap, origin

    @staticmethod
    def _offroad_count(dmap, origin, tau_local: np.ndarray) -> int:
        """# of trajectory waypoints outside the drivable area. tau_local is in
        the current-ego frame; transform to global then test point-in-polygons."""
        from nuplan.common.actor_state.state_representation import StateSE2
        from nuplan.common.geometry.convert import relative_to_absolute_poses

        rel = [StateSE2(float(p[0]), float(p[1]),
                        float(p[2]) if len(p) > 2 else 0.0) for p in tau_local]
        absolute = relative_to_absolute_poses(origin, rel)
        pts = np.array([[p.x, p.y] for p in absolute], dtype=np.float64)
        in_poly = dmap.points_in_polygons(pts)          # (num_polygons, num_pts)
        in_any = np.asarray(in_poly).any(axis=0)        # (num_pts,)
        return int((~in_any).sum())

    def _drivable_veto(self, null_tau: np.ndarray, risk_tau: np.ndarray,
                       scene) -> bool:
        """True -> injection would put the plan off-drivable more than null does;
        veto it (do no harm). Any failure returns False (keep original decision)."""
        if scene is None:
            return False
        try:
            dmap, origin = self._drivable_map_and_origin(scene)
            if dmap is None:
                return False
            off_risk = self._offroad_count(dmap, origin, risk_tau)
            off_null = self._offroad_count(dmap, origin, null_tau)
            if off_risk > off_null + self._drivable_margin:
                self._drivable_vetoes += 1
                print(f"[DRIVABLE_VETO] off_risk={off_risk} off_null={off_null} "
                      f"total_vetoes={self._drivable_vetoes}", flush=True)
                return True
        except Exception:
            return False
        return False

    @torch.no_grad()
    def compute_trajectory(
        self, agent_input: AgentInput, scene=None
    ) -> Trajectory:
        self.eval()
        device = next(self._model.parameters()).device
        self._ensure_risk_modules(device)

        features = self._batched_features(agent_input, device)
        null_output = self.forward(features)
        null_tau = null_output["trajectory"][0].float().cpu().numpy()
        planner_diag = {"null": self._mode_diagnostics(null_output)}

        state = scene_state_summary(agent_input)
        vfeats, meds, acts = self._rollout.context_features([agent_input])
        token_seed = self._token_seed(agent_input, state)
        pick = self._select_skill(vfeats[0], state, token_seed)
        if pick.get("eligible") is False:
            self.last_gate_decision = RiskGateDecision(
                inject=False,
                reason="memory_retired",
                signals={
                    "memory_reject_reason": pick.get("memory_reject_reason", ""),
                    "skill_id": pick.get("skill_id", ""),
                },
            )
            self._write_gate_log(token_seed, pick, {"ignited": False})
            return Trajectory(null_tau)
        res = self._rollout.rollout(vfeats, meds, acts, [pick["condition_text"]])[0]

        risk_tau = null_tau
        if res["ignited"]:
            rt = torch.from_numpy(res["risk_tokens"].astype(np.float32))[None].to(device)
            risk_features = dict(features)
            risk_features["risk_tokens"] = rt
            risk_features["has_risk"] = torch.ones(1, dtype=torch.bool, device=device)
            risk_output = self.forward(risk_features)
            risk_tau = risk_output["trajectory"][0].float().cpu().numpy()
            planner_diag["risk"] = self._mode_diagnostics(risk_output)

        gd = decide_risk_gate(
            res["risk_curve"], res["tau_risk"], null_tau, risk_tau,
            pick["source"], state, self._gate_cfg,
            select_confidence=pick.get("confidence"))
        self.last_gate_decision = gd
        self._write_gate_log(token_seed, pick, res, planner=planner_diag)

        use_risk = gd.inject
        if use_risk and self._drivable_guard and self._drivable_veto(
                null_tau, risk_tau, scene):
            use_risk = False

        # Feed the per-frame geometry back into the online feedback loop. The
        # collector derives its own outcome label from these signals, so no
        # ground truth is required (NAVSIM never reveals one).
        self._record_feedback(
            pick=pick, res=res, gd=gd, inject=bool(use_risk),
            null_tau=null_tau, risk_tau=risk_tau,
        )
        return Trajectory(risk_tau if use_risk else null_tau)

    def _record_feedback(self, *, pick, res, gd, inject, null_tau, risk_tau) -> None:
        """Hand the frame's observable outcome to the online adaptor.

        Guarded so any failure here degrades to "no feedback" rather than
        breaking trajectory generation.
        """
        record = getattr(self, "_feedback_recorder", None)
        if record is None:
            return
        try:
            signals = dict(getattr(gd, "signals", {}) or {})
            curve = np.asarray(res.get("risk_curve", []), np.float64)
            risk_peak = float(curve[8:16].max()) if curve.size >= 16 else 0.0
            record(
                token=str(self._eval_token or ""),
                actor=pick.get("actor", ""),
                intention=pick.get("intention", ""),
                skill_id=pick.get("skill_id", ""),
                ignited=bool(res.get("ignited", False)),
                inject=bool(inject),
                gate_reason=getattr(gd, "reason", ""),
                confidence=float(pick.get("confidence", 0.0) or 0.0),
                risk_peak=risk_peak,
                progress_ratio=float(signals.get("progress_ratio", 1.0) or 1.0),
                mean_shift=float(signals.get("mean_plan_shift_m", 0.0) or 0.0),
                min_clearance=float(signals.get("null_v_min_clearance", 0.0) or 0.0),
            )
        except Exception as exc:  # noqa: BLE001 - feedback must never break planning
            print(f"[feedback] record failed: {exc}", flush=True)


class RiskDriveJEPARerankAgent(RiskDriveJEPAGatedAgent):
    """Test-time future-aware trajectory reranker.

    This is the lightweight WorldDrive-style variant: the official scorer still
    receives one trajectory, but the agent first imagines a Stage-1 latent future
    and scores a small candidate set using only current observations, the null
    plan, and the imagined risk trajectory. It does not read GT, metric cache,
    route labels, or PDM scores.
    """

    def __init__(
        self,
        *args,
        rerank_selector: str = "rule",
        rerank_log_path: Optional[str] = None,
        rerank_candidate_mode: str = "all",
        rerank_min_rise: float = 0.8,
        rerank_min_risk_weight: float = 0.0,
        rerank_min_score_gain: float = 0.0,
        rerank_min_avoid_gain: float = 0.0,
        rerank_null_bias: float = 0.0,
        rerank_future_weight: float = 1.0,
        rerank_prior_weight: float = 0.45,
        rerank_progress_weight: float = 0.25,
        rerank_smooth_weight: float = 0.08,
        rerank_mode_confidence_weight: float = 0.12,
        rerank_pdms_score_weight: float = 0.0,
        rerank_prior_source: str = "confidence",
        rerank_max_mean_shift: float = 2.5,
        rerank_max_final_shift: float = 4.0,
        rerank_min_progress_ratio: float = 0.75,
        rerank_max_progress_ratio: float = 1.25,
        rerank_progress_target: float = 1.0,
        rerank_progress_bonus: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._rerank_selector = rerank_selector
        self._rerank_log_path = rerank_log_path or self._gate_log_path
        self._rerank_candidate_mode = rerank_candidate_mode
        self._rerank_min_rise = float(rerank_min_rise)
        self._rerank_min_risk_weight = float(rerank_min_risk_weight)
        self._rerank_min_score_gain = float(rerank_min_score_gain)
        self._rerank_min_avoid_gain = float(rerank_min_avoid_gain)
        self._rerank_null_bias = float(rerank_null_bias)
        self._rerank_future_weight = float(rerank_future_weight)
        self._rerank_prior_weight = float(rerank_prior_weight)
        self._rerank_progress_weight = float(rerank_progress_weight)
        self._rerank_smooth_weight = float(rerank_smooth_weight)
        self._rerank_mode_confidence_weight = float(rerank_mode_confidence_weight)
        self._rerank_pdms_score_weight = float(rerank_pdms_score_weight)
        self._rerank_prior_source = str(rerank_prior_source)
        self._rerank_max_mean_shift = float(rerank_max_mean_shift)
        self._rerank_max_final_shift = float(rerank_max_final_shift)
        self._rerank_min_progress_ratio = float(rerank_min_progress_ratio)
        self._rerank_max_progress_ratio = float(rerank_max_progress_ratio)
        self._rerank_progress_target = max(float(rerank_progress_target), 1e-3)
        self._rerank_progress_bonus = float(rerank_progress_bonus)

    def name(self) -> str:
        return "risk_drive_jepa_rerank_agent"

    def _ensure_risk_modules(self, device: torch.device) -> None:
        if self._rollout is None:
            self._rollout = RiskRollout(
                self._stage1_ckpt, device=str(device),
                calib=TauCalibration(alpha=self._tau_alpha))
            sd = None
            if self._skill_bank_path or self._rerank_selector == "qwen":
                sd = torch.load(self._stage1_ckpt, map_location="cpu", weights_only=False)["model"]
            if self._skill_bank_path:
                self._memory_selector = MemorySkillSelector(
                    self._skill_bank_path, stage1_state=sd, device=str(device),
                    min_count=self._skill_min_count,
                    skill_min_feedback=self._skill_min_feedback,
                    skill_min_success_rate=self._skill_min_success_rate,
                    skill_min_mean_delta=self._skill_min_mean_delta,
                )
            elif self._rerank_selector == "qwen":
                self._selector = CardSelector(stage1_ckpt=sd, device=str(device))
                from arbwam.skills.skill_cards import SKILL_CARDS
                self._card_text = {c["skill_id"]: c["risk_evolution"] for c in SKILL_CARDS}
                self._card_spec = {c["skill_id"]: c.get("skill_spec", {}) for c in SKILL_CARDS}
            else:
                from arbwam.skills.skill_cards import SKILL_CARDS
                self._card_text = {c["skill_id"]: c["risk_evolution"] for c in SKILL_CARDS}
                self._card_spec = {c["skill_id"]: c.get("skill_spec", {}) for c in SKILL_CARDS}
            del sd

    def _select_rerank_skill(self, vfeats: torch.Tensor, state: dict, token_seed: str) -> dict:
        if self._memory_selector is not None:
            return self._memory_selector.select(vfeats, state, token_seed)
        if self._rerank_selector == "qwen":
            pick = self._selector.select(vfeats, state, token_seed)
            cid = pick["card_id"]
        else:
            cid = rule_fallback(state, token_seed)
            pick = {
                "card_id": cid,
                "reason": "rule rerank selector",
                "source": "rule",
                "confidence": 1.0,
                "mean_logprob": 0.0,
            }
        if cid not in self._card_text:
            cid = rule_fallback(state, token_seed)
            pick["card_id"] = cid
            pick["source"] = "rule"
        return {
            "skill_id": cid,
            "actor": "",
            "intention": "",
            "reason": pick.get("reason", ""),
            "source": pick.get("source", "legacy_card"),
            "confidence": pick.get("confidence", 0.0),
            "mean_logprob": pick.get("mean_logprob"),
            "condition_text": self._card_text[cid],
            "skill_spec": self._card_spec.get(cid, {}),
            "memory_provider": "legacy_card",
        }

    def _candidate_pool(
        self,
        tau_null: np.ndarray,
        tau_risk: np.ndarray | None,
        mode_confidence: np.ndarray | None = None,
        mode_pdms_scores: np.ndarray | None = None,
        null_pdms_score: float | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        names: list[str] = []
        cands: list[np.ndarray] = []
        conf_priors: list[float] = []
        pdms_priors: list[float] = []
        mode = self._rerank_candidate_mode

        def add(
            name: str,
            tau: np.ndarray,
            confidence_prior: float = 1.0,
            pdms_prior: float | None = None,
        ) -> None:
            tau = np.asarray(tau, np.float32).copy()
            if np.isfinite(tau).all():
                names.append(name)
                cands.append(tau)
                conf_priors.append(float(confidence_prior))
                pdms_priors.append(float(0.5 if pdms_prior is None else pdms_prior))

        add("null", tau_null, confidence_prior=1.0, pdms_prior=null_pdms_score)
        risk_modes: list[tuple[str, np.ndarray]] = []
        if tau_risk is not None:
            arr = np.asarray(tau_risk, np.float32)
            if arr.ndim == 2:
                risk_modes = [("risk", arr)]
            elif arr.ndim == 3:
                risk_modes = [(f"risk_mode_{i}", arr[i]) for i in range(arr.shape[0])]
        if risk_modes and (mode_confidence is not None or mode_pdms_scores is not None):
            conf = (
                np.asarray(mode_confidence, np.float32).reshape(-1)
                if mode_confidence is not None else None
            )
            pdms = (
                np.asarray(mode_pdms_scores, np.float32).reshape(-1)
                if mode_pdms_scores is not None else None
            )

            def sort_key(entry: tuple[int, tuple[str, np.ndarray]]) -> float:
                idx = entry[0]
                if self._rerank_prior_source == "pdms_score" and pdms is not None and idx < len(pdms):
                    return float(pdms[idx])
                if conf is not None and idx < len(conf):
                    return float(conf[idx])
                return 0.0

            indexed = list(enumerate(risk_modes))
            indexed.sort(key=sort_key, reverse=True)
            risk_modes = [entry[1] for entry in indexed]
        if risk_modes:
            if mode in ("all", "learned_modes", "blend", "blend_small"):
                for name, tau in risk_modes:
                    idx = int(name.rsplit("_", 1)[-1]) if name.startswith("risk_mode_") else 0
                    pdms_prior = (
                        float(mode_pdms_scores[idx])
                        if mode_pdms_scores is not None and idx < len(mode_pdms_scores)
                        else None
                    )
                    conf_prior = (
                        float(mode_confidence[idx])
                        if mode_confidence is not None and idx < len(mode_confidence)
                        else 1.0
                    )
                    add(name, tau, conf_prior, pdms_prior)
            if mode == "all":
                blend_weights = (0.25, 0.50, 0.75)
            elif mode == "blend":
                blend_weights = (0.15, 0.25, 0.35, 0.50)
            elif mode == "blend_small":
                blend_weights = (0.10, 0.20, 0.30)
            else:
                blend_weights = ()
            for w in blend_weights:
                # Blend against the model's top-confidence risk mode only.
                top_name, top_tau = risk_modes[0]
                top_idx = int(top_name.rsplit("_", 1)[-1]) if top_name.startswith("risk_mode_") else 0
                top_prior = (
                    float(mode_pdms_scores[top_idx])
                    if self._rerank_prior_source == "pdms_score"
                    and mode_pdms_scores is not None and top_idx < len(mode_pdms_scores)
                    else (
                        float(mode_confidence[top_idx])
                        if mode_confidence is not None and top_idx < len(mode_confidence)
                        else 1.0
                    )
                )
                top_pdms = (
                    float(mode_pdms_scores[top_idx])
                    if mode_pdms_scores is not None and top_idx < len(mode_pdms_scores)
                    else None
                )
                top_conf = (
                    float(mode_confidence[top_idx])
                    if mode_confidence is not None and top_idx < len(mode_confidence)
                    else top_prior
                )
                add(
                    f"blend_{w:.2f}",
                    (1.0 - w) * tau_null + w * top_tau,
                    top_conf,
                    top_pdms,
                )

        if mode == "all":
            for scale in (0.85, 0.95, 1.05, 1.12):
                tau = tau_null.copy()
                tau[:, :2] *= scale
                add(f"speed_{scale:.2f}", tau)

            ramp = np.linspace(0.25, 1.0, tau_null.shape[0], dtype=np.float32)
            for offset in (-0.60, -0.30, 0.30, 0.60):
                tau = tau_null.copy()
                tau[:, 1] += ramp * offset
                add(f"lat_{offset:+.2f}", tau)

        return (
            names,
            np.stack(cands, axis=0),
            np.asarray(conf_priors, np.float32),
            np.asarray(pdms_priors, np.float32),
        )

    def _score_candidates(
        self,
        names: list[str],
        cands: np.ndarray,
        confidence_prior: np.ndarray,
        pdms_prior: np.ndarray,
        tau_null: np.ndarray,
        tau_risk: np.ndarray,
        risk_curve: np.ndarray,
    ) -> tuple[int, dict]:
        sig = risk_curve_signals(risk_curve)
        rise = sig["risk_rise"]
        risk_weight = float(np.clip((rise - self._rerank_min_rise) / 2.0, 0.0, 1.0))

        vm = avoid_scores(cands.astype(np.float64), tau_risk.astype(np.float64))
        avoid = np.asarray(vm["avoid"], dtype=np.float32)
        clearance = np.clip((np.asarray(vm["min_clearance"], dtype=np.float32) - 1.0) / 5.0, 0.0, 1.0)
        future = 0.75 * avoid + 0.25 * clearance

        shift = np.linalg.norm(cands[:, :, :2] - tau_null[None, :, :2], axis=-1)
        mean_shift = shift.mean(axis=1)
        final_shift = shift[:, -1]
        prior = -mean_shift / max(self._rerank_max_mean_shift, 1e-6) - 0.25 * final_shift / max(
            self._rerank_max_final_shift, 1e-6
        )

        null_progress = max(float(np.linalg.norm(tau_null[-1, :2])), 0.5)
        progress = np.linalg.norm(cands[:, -1, :2], axis=1)
        progress_ratio = progress / null_progress
        progress_score = -np.abs(np.log(
            np.clip(progress_ratio / self._rerank_progress_target, 1e-3, 1e3)))
        progress_score += self._rerank_progress_bonus * np.log(
            np.clip(progress_ratio, 1e-3, 1e3))

        dtheta = np.diff(cands[:, :, 2], axis=1)
        dxy = np.diff(cands[:, :, :2], axis=1)
        step = np.linalg.norm(dxy, axis=-1)
        smooth = -(0.2 * np.abs(dtheta).mean(axis=1) + 0.05 * np.abs(np.diff(step, axis=1)).mean(axis=1))

        total = (
            self._rerank_prior_weight * prior
            + self._rerank_progress_weight * progress_score
            + self._rerank_smooth_weight * smooth
            + self._rerank_future_weight * risk_weight * future
            + self._rerank_mode_confidence_weight
            * np.log(np.clip(confidence_prior, 1e-4, 1.0))
            + self._rerank_pdms_score_weight * pdms_prior
        )

        feasible = (
            (mean_shift <= self._rerank_max_mean_shift)
            & (final_shift <= self._rerank_max_final_shift)
            & (progress_ratio >= self._rerank_min_progress_ratio)
            & (progress_ratio <= self._rerank_max_progress_ratio)
        )
        # Null must always be a feasible fallback.
        null_idx = names.index("null")
        total[null_idx] += self._rerank_null_bias
        feasible[null_idx] = True
        masked = np.where(feasible, total, -1e9)
        raw_best = int(np.argmax(masked))
        best = raw_best
        score_gain = float(total[raw_best] - total[null_idx])
        avoid_gain = float(avoid[raw_best] - avoid[null_idx])
        fallback_reason = None
        if raw_best != null_idx:
            if risk_weight < self._rerank_min_risk_weight:
                fallback_reason = "low_risk_weight"
            elif score_gain < self._rerank_min_score_gain:
                fallback_reason = "low_score_gain"
            elif avoid_gain < self._rerank_min_avoid_gain:
                fallback_reason = "low_avoid_gain"
            if fallback_reason is not None:
                best = null_idx
        return best, {
            **sig,
            "risk_weight": risk_weight,
            "candidate_mode": self._rerank_candidate_mode,
            "rerank_prior_source": self._rerank_prior_source,
            "raw_best_name": names[raw_best],
            "raw_best_score_gain": score_gain,
            "raw_best_avoid_gain": avoid_gain,
            "fallback_reason": fallback_reason,
            "best_name": names[best],
            "best_score": float(total[best]),
            "best_avoid": float(avoid[best]),
            "best_clearance": float(vm["min_clearance"][best]),
            "best_mean_shift": float(mean_shift[best]),
            "best_final_shift": float(final_shift[best]),
            "best_progress_ratio": float(progress_ratio[best]),
            "null_score": float(total[null_idx]),
            "null_avoid": float(avoid[null_idx]),
            "candidate_count": int(len(names)),
            "feasible_count": int(feasible.sum()),
            "candidate_confidence_prior": confidence_prior.tolist(),
            "candidate_pdms_prior": pdms_prior.tolist(),
        }

    def _write_rerank_log(self, token_seed: str, pick: dict, signals: dict) -> None:
        if not self._rerank_log_path:
            return
        path = os.path.expanduser(self._rerank_log_path)
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        rec = {
            "eval_token": self._eval_token,
            "token_seed": token_seed,
            "planner_checkpoint": self._checkpoint_path,
            "stage1_checkpoint": self._stage1_ckpt,
            "skill_id": pick.get("skill_id"),
            "actor": pick.get("actor"),
            "intention": pick.get("intention"),
            "memory_provider": pick.get("memory_provider"),
            "skill_spec": pick.get("skill_spec", {}),
            "select_source": pick.get("source"),
            "select_confidence": pick.get("confidence"),
            "select_reason": pick.get("reason"),
            "memory_eligible": pick.get("eligible"),
            "memory_reject_reason": pick.get("memory_reject_reason"),
            "memory_stats": pick.get("memory_stats"),
            "signals": signals,
        }
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")
        except OSError:
            pass

    @torch.no_grad()
    def compute_trajectory(self, agent_input: AgentInput, scene=None) -> Trajectory:
        self.eval()
        device = next(self._model.parameters()).device
        self._ensure_risk_modules(device)

        features = self._batched_features(agent_input, device)
        null_output = self.forward(features)
        tau_null = null_output["trajectory"][0].float().cpu().numpy()
        planner_diag = {"null": self._mode_diagnostics(null_output)}

        state = scene_state_summary(agent_input)
        vfeats, meds, acts = self._rollout.context_features([agent_input])
        token_seed = self._token_seed(agent_input, state)
        pick = self._select_rerank_skill(vfeats[0], state, token_seed)
        if pick.get("eligible") is False:
            signals = {
                "selected_name": "null",
                "best_name": "null",
                "rollout_ignited": False,
                "memory_retired": True,
                "memory_reject_reason": pick.get("memory_reject_reason", ""),
            }
            self._write_rerank_log(token_seed, pick, signals)
            return Trajectory(tau_null, self._trajectory_sampling)

        res = self._rollout.rollout(vfeats, meds, acts, [pick["condition_text"]])[0]
        tau_risk = tau_null
        if res["ignited"]:
            rt = torch.from_numpy(res["risk_tokens"].astype(np.float32))[None].to(device)
            risk_features = dict(features)
            risk_features["risk_tokens"] = rt
            risk_features["has_risk"] = torch.ones(1, dtype=torch.bool, device=device)
            risk_output = self.forward(risk_features)
            tau_risk = risk_output["trajectories"][0].float().cpu().numpy()
            planner_diag["risk"] = self._mode_diagnostics(risk_output)

        risk_confidence = (
            risk_output.get("selection_confidence", risk_output["confidence"])[0]
            .float().cpu().numpy()
            if res["ignited"] else None
        )
        risk_pdms_scores = (
            risk_output["pdms_scores"][0].float().cpu().numpy()
            if res["ignited"] and "pdms_scores" in risk_output else None
        )
        null_pdms_score = None
        if "pdms_scores" in null_output:
            null_mode = int(null_output["selected_mode"][0].item())
            null_scores = null_output["pdms_scores"][0].float().cpu().numpy()
            if null_mode < len(null_scores):
                null_pdms_score = float(null_scores[null_mode])
        names, cands, confidence_prior, pdms_prior = self._candidate_pool(
            tau_null, tau_risk, risk_confidence, risk_pdms_scores, null_pdms_score)
        best, signals = self._score_candidates(
            names, cands, confidence_prior, pdms_prior,
            tau_null, res["tau_risk"], res["risk_curve"])
        signals["rollout_ignited"] = bool(res["ignited"])
        signals["selected_name"] = names[best]
        signals["planner_modes"] = planner_diag
        self._write_rerank_log(token_seed, pick, signals)
        return Trajectory(cands[best], self._trajectory_sampling)
