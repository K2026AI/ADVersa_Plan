"""NavSim scene -> Stage-1 RiskJEPA input adaptation.

Bridges the two data conventions:

  Stage-1 (MMAU)                      NavSim (openscene)
  ------------------------------      -------------------------------
  32-frame clip @0.25s (16 ctx)       4 history front-cam frames @0.5s
  latent step dt (canonical 0.5s)     fixed 0.5s frame interval
  normalized traj (x lat-right,       metric traj (x fwd, y left, heading
    y fwd, dyaw cw+) / scale            ccw+) in rear-axle frame
  actions (v_norm, kappa, a_norm)     ego_statuses history

Frame assembly: each NavSim frame (0.5 s apart) fills one latent step by frame
duplication inside the tubelet (tubelet=2 consumes 2 frames per latent step at
the canonical rate; a static pair encodes "0.25 s of no visual change", which
is the closest available approximation). The 4 history frames occupy the LAST
4 context steps; earlier steps are padded with the oldest frame and hidden from
the predictor via ctx_len=4 (Stage-1 trained with ctx_len down to 2).

Scale calibration (tau): Stage-1 normalizes trajectories by
scale = median_pose_step * n_fut. Here the median history step is known in
meters, so tau_metric = tau_norm * (median_step_m * 8) * alpha, with alpha an
empirical correction (default 1.0) to be verified on navmini by comparing
decoded magnitudes against expert trajectories (PLAN §3 Step B).

Axis mapping (verify on navmini BEV overlays, flip via cfg if wrong):
  navsim_x (fwd)  = tau_norm[:, 1] * scale
  navsim_y (left) = -tau_norm[:, 0] * scale   (Stage-1 x is right-positive)
  heading (ccw+)  = -tau_norm[:, 2]           (Stage-1 yaw is cw-positive)
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

N_CTX_STEPS = 8          # Stage-1 predictor context steps
N_FUT_STEPS = 8
NAVSIM_DT = 0.5          # seconds between NavSim frames == canonical latent dt
NAVSIM_HISTORY = 4       # frames in AgentInput


@dataclass
class TauCalibration:
    alpha: float = 1.0          # global magnitude correction
    flip_lateral: bool = True   # stage1 +x right vs navsim +y left
    flip_yaw: bool = True


def front_cam_clip(agent_input, img_hw=(192, 320)) -> torch.Tensor:
    """AgentInput (4 history Cameras with cam_f0) -> (3, 16, H, W) ctx clip.

    Layout (latent steps 0..7): [f0 f0 f0 f0 f0 f0 f0 f0 | f1 f1 | f2 f2 | f3 f3]
    is wrong — we want steps 4..7 = frames 0..3, steps 0..3 = pad(frame 0):
      frames per step (2 each): [p p p p p p p p f0 f0 f1 f1 f2 f2 f3 f3], p=f0.
    """
    H, W = img_hw
    imgs = []
    for cams in agent_input.cameras[-NAVSIM_HISTORY:]:
        img = cams.cam_f0.image
        img = img[28:-28]                       # same crop as DriveJEPA features
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
        imgs.append(torch.from_numpy(img).float() / 255.0)  # (H, W, 3)
    pad = [imgs[0]] * (N_CTX_STEPS - len(imgs))
    per_step = pad + imgs                       # 8 entries, one per latent step
    frames = [f for f in per_step for _ in range(2)]        # tubelet duplication
    return torch.stack(frames).permute(3, 0, 1, 2)          # (3, 16, H, W)


def history_actions(agent_input) -> tuple:
    """Ego history -> Stage-1 (v_norm, kappa, a_norm) per context latent step,
    plus the metric median step length (for tau denormalization).

    Returns (actions (16,3) float32 [future zeros — free rollout], med_step_m).
    """
    poses = np.array([s.ego_pose for s in agent_input.ego_statuses], np.float64)  # (4,3) rel
    d = np.diff(poses[:, :2], axis=0)
    step_len = np.linalg.norm(d, axis=1)                    # (3,)
    v_lon = float(np.hypot(*agent_input.ego_statuses[-1].ego_velocity))
    # median step; fall back to velocity if history is (near) stationary noise
    med = float(np.median(step_len)) if step_len.max() > 0.05 else max(v_lon * NAVSIM_DT, 1e-3)
    med = max(med, 1e-3)
    v_norm = np.concatenate([step_len / med, [step_len[-1] / med if len(step_len) else 1.0]])
    dyaw = np.diff(np.unwrap(poses[:, 2]))
    kappa = np.clip(dyaw / np.maximum(step_len, 0.1 * med + 1e-9), -10.0, 10.0)
    kappa = np.concatenate([kappa, kappa[-1:]])
    a_norm = np.diff(v_norm, prepend=v_norm[:1])

    acts = np.zeros((N_CTX_STEPS + N_FUT_STEPS, 3), np.float32)
    # history occupies ctx steps 4..7 (see front_cam_clip); pad steps copy step 4
    acts[N_CTX_STEPS - NAVSIM_HISTORY:N_CTX_STEPS, 0] = v_norm
    acts[N_CTX_STEPS - NAVSIM_HISTORY:N_CTX_STEPS, 1] = kappa
    acts[N_CTX_STEPS - NAVSIM_HISTORY:N_CTX_STEPS, 2] = a_norm
    acts[:N_CTX_STEPS - NAVSIM_HISTORY] = acts[N_CTX_STEPS - NAVSIM_HISTORY]
    return acts, med


def tau_to_metric(tau_norm: np.ndarray, med_step_m: float,
                  calib: TauCalibration = TauCalibration()) -> np.ndarray:
    """(8,3) normalized Stage-1 trajectory -> (8,3) NavSim metric ego frame."""
    scale = med_step_m * N_FUT_STEPS * calib.alpha
    lat = tau_norm[:, 0] * scale * (-1.0 if calib.flip_lateral else 1.0)
    fwd = tau_norm[:, 1] * scale
    yaw = tau_norm[:, 2] * (-1.0 if calib.flip_yaw else 1.0)
    return np.stack([fwd, lat, yaw], axis=1).astype(np.float32)


def scene_state_summary(agent_input) -> dict:
    """Cheap ego-state descriptors for the selector prompt / rule fallback."""
    st = agent_input.ego_statuses[-1]
    speed = float(np.hypot(*st.ego_velocity))
    cmd = np.asarray(st.driving_command).astype(int).tolist()
    names = ["left", "straight", "right", "unknown"]
    command = names[int(np.argmax(cmd))] if any(cmd) else "unknown"
    return {"speed_mps": round(speed, 2), "driving_command": command}
