"""Drive the arbwam risk-conditioned DiT planner (the ``1gpu_r27`` checkpoint)
inside the HUGSIM closed-loop simulator -- zero-shot, HUGSIM is never modified.

This is the arbwam counterpart of WA-JEPA's ``close_loop/hugsim_planner.py``.
HUGSIM already supports an external driving stack over two FIFOs
(``sim/utils/launch_ad.py``); this module only implements the policy that the
client calls: ``plan(obs, info) -> waypoints[horizon, 2]`` in the lidar frame.

The checkpoint is a navsim agent (``RiskDriveJEPADiTAgent`` / ``dit_null`` mode),
so the model is built and the weights are restored exactly the way the official
NavHard evaluator does it (``run_navhard_official_8gpu_eval.sh`` +
``risk_drive_jepa_dit_null_agent.yaml``). The only thing that changes for
closed-loop is where the observations come from: instead of navsim's
``AgentInput`` we build the same feature dict by hand from HUGSIM's rendered
front camera and ego info.

**ttt mode** (``--config risk_drive_jepa_dit_ttt_agent.yaml``): the mode is read
straight from the yaml's ``_target_`` (``RiskDriveJEPADiTTTTTAgent``), same
switch the official 3-benchmark evaluator (``eval_top6_three_benchmarks.sh``)
uses. This is the risk-injection + gradient test-time-adaptation agent
(``arbwam/stage2/planner/risk_dit_ttt_agent.py``): it needs the frozen Stage-1
risk-imagination checkpoint (``stage1_ckpt``) and a persisted skill/risk memory
(``skill_bank_path``) in addition to the final-DiT ``checkpoint_path``, and its
``compute_trajectory(agent_input, scene)`` entry point expects a real navsim
``AgentInput`` (4 history frames/ego-statuses, see ``NAVSIM_HISTORY`` in
``arbwam/stage2/engine/navsim_adapter.py``) rather than a raw feature dict, so
this module builds one by hand from a deeper HUGSIM observation buffer instead
of calling ``agent.forward()`` directly. ``scene=None`` is safe because
``drivable_guard`` defaults to ``False`` for this checkpoint family (never
dereferenced). HUGSIM's native render is 800x450 (same aspect as navsim's
1920x1080); the official feature builders hardcode a 28px crop calibrated for
1080-row frames, so the buffered frame is upscaled 2.4x before being wrapped in
``Camera`` -- this reproduces the *proportional* crop the null-mode adapter
gets right explicitly via ``RCP_CROP_FRAC``.

Every HUGSIM<->navsim conversion below is deliberate; a wrong one lowers the
score with no error anywhere:

1. Camera. The model is ``front_only`` (``cam_f0`` only). It reads HUGSIM's
   ``obs['rgb']['CAM_FRONT']``, which is already RGB uint8 HWC -- do NOT cvtColor.
   Preprocessing mirrors ``DriveJEPAFeatureDIBuilder`` exactly: crop a small top/
   bottom band (navsim crops ``image[28:-28]`` on a 1080-row frame, i.e. ~2.59%),
   resize to 512x256 (WxH), ``ToTensor()`` -> [0,1]. No mean/std normalization
   here (the model applies ImageNet normalization internally in ``forward``).

2. Two frames. The DiT encoder consumes two front frames 0.5 s apart
   (``history_frames=2``). HUGSIM steps at 0.25 s (4 Hz), so the previous frame is
   2 simulator steps back (stride 2). ``camera_feature_1`` = newest,
   ``camera_feature_2`` = previous, matching the cached-feature contract.

3. Ego status. ``status_feature = [driving_command(4 one-hot), vx, vy, ax, ay]``
   (8-dim). HUGSIM reports a scalar speed and a longitudinal acceleration, so
   vy = ay = 0.

4. Command. HUGSIM uses 0=right / 1=left / 2=straight; navsim uses
   0=left / 1=straight / 2=right. Map with ``[2, 0, 1]`` (``RCP_COMMAND_MAP``).

5. Output frame. The model returns navsim poses ``(x fwd, y left, heading)``.
   ``closed_loop.py`` reads the plan as a lidar-frame (x right, y forward)
   trajectory, so this module emits ``(x, y)_lidar = (-y, x)_ego`` -- identical to
   WA-JEPA's adapter.

6. Precision. fp32 weights under ``torch.autocast(bfloat16)`` (the model was
   trained with bf16 autocast). Toggle with ``RCP_AUTOCAST_BF16`` (default 1).

Configuration comes from the agent YAML passed by the client plus a few env vars
so the client stays generic:
  WS_ROOT              release root (set by scripts/hugsim.sh)
  NAVSIM_ROOT          official navsim devkit (default $WS_ROOT/official_navsim/navsim-main)
  VJEPA_ROOT           Drive-JEPA tree with vjepa2/ (default $WS_ROOT/JEPA/Drive-JEPA-master/navsim_v2)
  RCP_ARBWAM_ROOT      dir that CONTAINS the `arbwam` package (default $WS_ROOT)
  RCP_PRETRAIN_PT      V-JEPA ViT-L pretrain pt (default $WS_ROOT/JEPA/vitl_merge_3dataset_e50.pt)
  RCP_DIT_LAYERS       DiT depth override (default 16 -- the r27 eval value; YAML default is 8)
  RCP_CROP_FRAC        top/bottom crop fraction before resize (default 0.02593 = 28/1080)
  RCP_COMMAND_MAP      HUGSIM->navsim command map (default "2,0,1")
  RCP_SIM_DT_S         simulator step seconds (default 0.25)
  RCP_MODEL_INTERVAL_S model frame interval seconds (default 0.5)
  RCP_AUTOCAST_BF16    1 to run inference under bf16 autocast (default 1)

ttt-mode only (ignored for the null agent):
  RCP_STAGE1_CKPT       frozen Stage-1 risk-imagination ckpt
                        (default $WS_ROOT/8B_New/rcplaner8b_v3_72g/stage1/ckpt_last.pt,
                        same default as eval_top6_three_benchmarks.sh)
  RCP_SKILL_BANK_PATH   persisted risk memory json (default matches that script's
                        shared MEMORY: adam_muon_72g_8gpu_d16_v3_incremental/risk_memory_r2.json)
  RCP_TTT_ENABLE        1 to turn on gradient test-time adaptation (default 1 --
                        the whole point of this yaml; set 0 for a rerank-only,
                        no-adaptation ablation using the same checkpoint)
  RCP_ONLINE_ADAPT_ENABLE  1 to turn on Agent3 crash-memory reflection
                        (default 0). Synchronous reflection reuses the
                        already-loaded Qwen3-VL (no second LLM load), but a
                        triggered rewrite+verify pass is much slower than a
                        normal step.
  RCP_REFLECTION_OUTPUT_DIR  where the evolved risk_memory_live.json is
                        flushed at shutdown (default: a relative path inside
                        whatever the process cwd is -- set this explicitly)
  RCP_GATE_MIN_RISE     override the risk-rise gate threshold (default: unset,
                        keep the yaml's 3.2 -- eval_top6_three_benchmarks.sh's
                        own default)
"""

from __future__ import annotations

import contextlib
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np


def _env(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


class RCPHugsimPlanner:
    """Loads the r27 DiT agent, keeps the 2-frame history, turns ``(obs, info)``
    into waypoints. The client relies on ``plan``, ``horizon``, ``hugsim_cams``,
    ``traj_log``, ``n_warmup_pad`` and ``reset``."""

    def __init__(
        self,
        repo_root: str,
        config_path: str,
        checkpoint_path: str,
        device: str = "cuda",
        log=print,
    ):
        import torch
        from omegaconf import OmegaConf

        self.torch = torch
        self.log = log
        self.device = device
        self.autocast_device = "cuda" if str(device).startswith("cuda") else "cpu"
        self.use_autocast = _env("RCP_AUTOCAST_BF16", "1") == "1"

        ws_root = _env("WS_ROOT", str(Path(__file__).resolve().parents[1]))
        arbwam_root = _env("RCP_ARBWAM_ROOT", ws_root)
        navsim_root = _env("NAVSIM_ROOT", f"{ws_root}/official_navsim/navsim-main")
        vjepa_root = _env("VJEPA_ROOT", f"{ws_root}/JEPA/Drive-JEPA-master/navsim_v2")
        pretrain_pt = _env("RCP_PRETRAIN_PT",
                           _env("PRETRAIN_PT", f"{ws_root}/JEPA/vitl_merge_3dataset_e50.pt"))
        dit_layers = int(_env("RCP_DIT_LAYERS", "16"))

        for p in (arbwam_root, navsim_root, vjepa_root):
            if p and p not in sys.path:
                sys.path.insert(0, p)
        # The encoder is built but its pretrained weights are not loaded when a
        # full checkpoint is restored; the agent sets this itself, we mirror it.
        os.environ.setdefault("VJEPA_ROOT", vjepa_root)
        if checkpoint_path:
            os.environ["VJEPA_SKIP_PRETRAIN_LOAD"] = "1"

        for label, path in (("pretrain_pt", pretrain_pt),
                            ("checkpoint", checkpoint_path),
                            ("vjepa_root/vjepa2", os.path.join(vjepa_root, "vjepa2"))):
            if not os.path.exists(path):
                raise FileNotFoundError(f"[planner] {label} not found: {path}")

        # ---- HUGSIM <-> navsim conversion knobs ----
        self.command_map = [int(x) for x in _env("RCP_COMMAND_MAP", "2,0,1").split(",")]
        self.crop_frac = float(_env("RCP_CROP_FRAC", str(28.0 / 1080.0)))
        sim_dt = float(_env("RCP_SIM_DT_S", "0.25"))
        model_interval = float(_env("RCP_MODEL_INTERVAL_S", "0.5"))
        self.history_stride = max(1, int(round(model_interval / sim_dt)))

        # ---- build the agent exactly like the official eval ----
        cfg = OmegaConf.load(config_path)
        OmegaConf.set_struct(cfg, False)
        c = OmegaConf.to_container(cfg, resolve=True)
        ts = c.get("trajectory_sampling") or {}
        time_horizon = float(ts.get("time_horizon", 4))
        interval_length = float(ts.get("interval_length", 0.5))

        from nuplan.planning.simulation.trajectory.trajectory_sampling import (
            TrajectorySampling,
        )

        traj_sampling = TrajectorySampling(
            time_horizon=time_horizon, interval_length=interval_length
        )

        # The yaml's own _target_ says which agent class this is -- the same
        # switch eval_top6_three_benchmarks.sh uses (agent_for_mode()). No
        # separate --mode flag to keep in sync with --config.
        target = str(c.get("_target_", ""))
        self.mode = "ttt" if target.endswith("RiskDriveJEPADiTTTTTAgent") else "null"

        drop = {"_target_", "_convert_", "trajectory_sampling",
                "checkpoint_path", "pretrain_pt_path", "dit_layers"}
        if self.mode == "null":
            # ttt-only knobs: the null agent ignores them and they are not ctor args.
            drop |= {"stage1_ckpt", "skill_bank_path", "gate_log_path"}

        if self.mode == "ttt":
            from arbwam.stage2.engine.navsim_adapter import NAVSIM_HISTORY
            from arbwam.stage2.planner.risk_dit_ttt_agent import RiskDriveJEPADiTTTTTAgent as AgentCls
            if os.environ.get("RCP_INJECTION_POLICY", "legacy") != "legacy":
                from tuning_agent import HugSimTuningAgent as AgentCls
                from tuning_config import settings
                if settings()["generator"] == "base_greedy":
                    from tuning_generator import install
                    install()
                self.log(f"[planner] HUGSIM tuning: {settings()}")

            ws = ws_root
            c["stage1_ckpt"] = _env("RCP_STAGE1_CKPT",
                c.get("stage1_ckpt") or f"{ws}/8B_New/rcplaner8b_v3_72g/stage1/ckpt_last.pt")
            c["skill_bank_path"] = _env("RCP_SKILL_BANK_PATH",
                c.get("skill_bank_path") or
                f"{ws}/8B_New/defense_agent_20261010/runs/adam_muon_72g_8gpu_d16_v3_incremental/risk_memory_r2.json")
            ttt_cfg = dict(c.get("ttt") or {})
            ttt_cfg["enable"] = _env("RCP_TTT_ENABLE", "1") == "1"
            c["ttt"] = ttt_cfg
            online_cfg = dict(c.get("online_adaptation") or {})
            online_cfg["enable"] = _env("RCP_ONLINE_ADAPT_ENABLE", "0") == "1"
            # Default output_dir is a relative path ("arbwam_data/skills/memory/online")
            # resolved against whatever the agent process's cwd happens to be --
            # under HUGSIM that's HUGSIM_ROOT (closed_loop.py does os.chdir into it),
            # not this scenario's own output dir. RCP_REFLECTION_OUTPUT_DIR makes the
            # evolved-memory destination explicit and per-run instead of silently
            # landing inside the simulator checkout.
            reflection_out = os.environ.get("RCP_REFLECTION_OUTPUT_DIR")
            if reflection_out:
                online_cfg["output_dir"] = reflection_out
            c["online_adaptation"] = online_cfg
            gate_override = os.environ.get("RCP_GATE_MIN_RISE")
            if gate_override:
                c["gate_min_rise"] = float(gate_override)
            for label, path in (("stage1_ckpt", c["stage1_ckpt"]),
                                ("skill_bank_path", c["skill_bank_path"])):
                if not os.path.exists(path):
                    raise FileNotFoundError(f"[planner] ttt {label} not found: {path}")
            self.navsim_history = NAVSIM_HISTORY
        else:
            from arbwam.stage2.planner.risk_dit_agent import RiskDriveJEPADiTAgent as AgentCls

        kwargs = {k: v for k, v in c.items() if k not in drop}
        self.history_frames = int(kwargs.get("history_frames", 2))

        self.log(f"[planner] building {AgentCls.__name__} mode={self.mode} dit_layers={dit_layers} "
                 f"front_only={kwargs.get('front_only')} stride={self.history_stride}")
        agent = AgentCls(
            trajectory_sampling=traj_sampling,
            pretrain_pt_path=pretrain_pt,
            checkpoint_path=checkpoint_path,
            dit_layers=dit_layers,
            **kwargs,
        )
        agent.initialize()           # torch.load(ckpt) -> strip 'agent.' -> load_state_dict -> .cuda()
                                      # ttt mode also builds RiskRollout/MemorySkillSelector/TestTimeUpdater here.
        self.agent = agent.eval()
        if self.autocast_device == "cuda":
            self.agent = self.agent.to(device)
        mem = (f" (cuda mem {torch.cuda.memory_allocated() / 1e9:.2f} GB)"
               if self.autocast_device == "cuda" else "")
        self.log(f"[planner] weights loaded from {checkpoint_path}{mem}")
        if self.mode == "ttt":
            self.log(f"[planner] ttt.enable={ttt_cfg['enable']} "
                     f"online_adaptation.enable={online_cfg['enable']} "
                     f"stage1_ckpt={c['stage1_ckpt']} skill_bank_path={c['skill_bank_path']}")

        self.horizon = int(traj_sampling.num_poses)        # 8
        self.hugsim_cams = ["CAM_FRONT"]
        # null mode only needs `history_frames` (2) model-frames for agent.forward();
        # ttt mode additionally needs NAVSIM_HISTORY (4) model-frames of raw
        # (image, ego_pos, ego_velo, accelerate, command) for compute_trajectory's
        # AgentInput (the risk-rollout context), so its buffer is deeper.
        n_model_frames = max(self.history_frames,
                             self.navsim_history if self.mode == "ttt" else 0)
        self.buf_len = self.history_stride * (n_model_frames - 1) + 1
        self.buf = deque(maxlen=self.buf_len)
        self.n_calls = 0
        self.n_warmup_pad = 0
        self.traj_log: list[dict] = []

    # ---------- obs / info -> tensors ----------

    def _front_tensor(self, rgb):
        """HUGSIM front render -> model input ``[3, 256, 512]`` in [0,1].

        Mirrors ``DriveJEPAFeatureDIBuilder._get_camera_feature`` (front_only):
        crop top/bottom band, resize to 512x256, ToTensor. ``obs['rgb']['CAM_FRONT']``
        is already RGB uint8 HWC."""
        import cv2
        from torchvision import transforms

        if rgb is None:
            raise RuntimeError("obs['rgb']['CAM_FRONT'] is None")
        img = np.asarray(rgb)
        if img.ndim != 3 or img.shape[2] != 3:
            raise RuntimeError(f"CAM_FRONT has unexpected shape {img.shape}")
        h = img.shape[0]
        cut = int(round(h * self.crop_frac))
        if cut > 0 and 2 * cut < h:
            img = img[cut:h - cut]
        img = cv2.resize(img, (512, 256))
        return transforms.ToTensor()(np.ascontiguousarray(img))

    def _status(self, info):
        """navsim ``status_feature = [cmd_onehot(4), vx, vy, ax, ay]`` (8-dim)."""
        raw_cmd = int(np.asarray(info["command"]).ravel()[0])
        if not 0 <= raw_cmd < len(self.command_map):
            raise RuntimeError(
                f"HUGSIM command={raw_cmd} outside command_map {self.command_map}")
        nav_cmd = self.command_map[raw_cmd]
        st = np.zeros(8, dtype=np.float32)
        st[min(nav_cmd, 3)] = 1.0
        st[4] = float(np.asarray(info["ego_velo"]).ravel()[0])    # vx
        st[5] = 0.0                                                # vy
        st[6] = float(np.asarray(info["accelerate"]).ravel()[0])  # ax
        st[7] = 0.0                                                # ay
        return st, nav_cmd, raw_cmd

    def _raw_for_ttt(self, rgb):
        """HUGSIM front render -> upscaled-to-1080-row uint8 RGB HWC.

        See module docstring: the official feature builders hardcode a 28px
        crop calibrated for ~1080-row navsim frames; upscaling by height here
        (preserving whatever aspect HUGSIM rendered) reproduces that crop as
        the same *proportion* of the frame instead of an arbitrary 28px slice
        of a 450-row image."""
        import cv2

        img = np.asarray(rgb)
        if img.ndim != 3 or img.shape[2] != 3:
            raise RuntimeError(f"CAM_FRONT has unexpected shape {img.shape}")
        h, w = img.shape[:2]
        scale = 1080.0 / h
        return cv2.resize(img, (int(round(w * scale)), 1080))

    def _build_agent_input(self):
        """``self.buf`` (ttt mode: raw per-step records) -> navsim ``AgentInput``
        with ``navsim_history`` entries, 0.5s apart, oldest first."""
        from navsim.common.dataclasses import AgentInput, Camera, Cameras, EgoStatus

        recs = list(self.buf)
        cameras, statuses = [], []
        for k in range(self.navsim_history - 1, -1, -1):
            rec = recs[max(0, len(recs) - 1 - k * self.history_stride)]
            cameras.append(Cameras(
                cam_f0=Camera(image=rec["img"]),
                cam_l0=Camera(), cam_l1=Camera(), cam_l2=Camera(),
                cam_r0=Camera(), cam_r1=Camera(), cam_r2=Camera(), cam_b0=Camera(),
            ))
            statuses.append(EgoStatus(
                ego_pose=rec["ego_pos"],
                ego_velocity=np.asarray([rec["vx"], 0.0], dtype=np.float32),
                ego_acceleration=np.asarray([rec["ax"], 0.0], dtype=np.float32),
                driving_command=rec["cmd_onehot"],
            ))
        return AgentInput(ego_statuses=statuses, cameras=cameras, lidars=[])

    # ---------- public interface ----------

    def reset(self) -> None:
        self.buf.clear()
        self.n_calls = 0
        self.n_warmup_pad = 0
        self.traj_log = []

    def plan(self, obs, info) -> np.ndarray:
        """``(obs, info)`` -> waypoints ``[horizon, 2]`` in lidar frame (x right, y fwd)."""
        if self.mode == "ttt":
            return self._plan_ttt(obs, info)
        return self._plan_null(obs, info)

    def _plan_null(self, obs, info) -> np.ndarray:
        torch = self.torch

        self.buf.append(self._front_tensor(obs["rgb"]["CAM_FRONT"]))
        padded = len(self.buf) < self.buf_len
        if padded:
            self.n_warmup_pad += 1

        newest = self.buf[-1]
        prev = self.buf[max(0, len(self.buf) - 1 - self.history_stride)]
        status, nav_cmd, raw_cmd = self._status(info)

        features = {
            "camera_feature_1": newest.unsqueeze(0).to(self.device),  # (1,3,256,512)
            "camera_feature_2": prev.unsqueeze(0).to(self.device),
            "status_feature": torch.from_numpy(status).unsqueeze(0).to(self.device),  # (1,8)
        }

        ctx = (torch.autocast(self.autocast_device, dtype=torch.bfloat16)
               if self.use_autocast else contextlib.nullcontext())
        with torch.no_grad(), ctx:
            out = self.agent.forward(features)
        traj = out["trajectory"].squeeze(0).float().cpu().numpy().astype(np.float64)  # (H,3)

        # ego (x fwd, y left) -> lidar (x right, y fwd); see docstring item 5.
        lidar = np.stack([-traj[:, 1], traj[:, 0]], axis=1)

        self.n_calls += 1
        self.traj_log.append({
            "step": self.n_calls - 1,
            "hugsim_command": raw_cmd,
            "navsim_command": nav_cmd,
            "ego_velo": float(status[4]),
            "accelerate": float(status[6]),
            "hist_pad": padded,
            "traj_ego": traj.tolist(),
        })
        return np.ascontiguousarray(lidar, dtype=np.float64)

    def _plan_ttt(self, obs, info) -> np.ndarray:
        """Same conversion as the null planner, but routed through the official
        ``compute_trajectory(AgentInput, scene)`` so the risk rollout, memory
        selection, gate and (if enabled) the gradient TTT update all run exactly
        as they do in the navtest/navhard evaluators."""
        torch = self.torch
        status, nav_cmd, raw_cmd = self._status(info)

        self.buf.append({
            "img": self._raw_for_ttt(obs["rgb"]["CAM_FRONT"]),
            "ego_pos": np.asarray(info["ego_pos"], dtype=np.float64).ravel()[:3],
            "vx": float(status[4]),
            "ax": float(status[6]),
            "cmd_onehot": status[:4].copy(),
        })
        padded = len(self.buf) < self.buf_len
        if padded:
            self.n_warmup_pad += 1

        agent_input = self._build_agent_input()
        ctx = (torch.autocast(self.autocast_device, dtype=torch.bfloat16)
               if self.use_autocast else contextlib.nullcontext())
        with ctx:
            trajectory = self.agent.compute_trajectory(agent_input, scene=None)
        traj = np.asarray(trajectory.poses, dtype=np.float64)  # (H,3) ego frame

        # ego (x fwd, y left) -> lidar (x right, y fwd); see docstring item 5.
        lidar = np.stack([-traj[:, 1], traj[:, 0]], axis=1)

        gate = getattr(self.agent, "last_gate_decision", None)
        self.n_calls += 1
        self.traj_log.append({
            "step": self.n_calls - 1,
            "hugsim_command": raw_cmd,
            "navsim_command": nav_cmd,
            "ego_velo": float(status[4]),
            "accelerate": float(status[6]),
            "hist_pad": padded,
            "traj_ego": traj.tolist(),
            "gate_inject": bool(gate.inject) if gate is not None else None,
            "gate_reason": gate.reason if gate is not None else None,
        })
        return np.ascontiguousarray(lidar, dtype=np.float64)
