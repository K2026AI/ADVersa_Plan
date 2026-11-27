"""HUGSIM AD client for the arbwam r27 planner.

Same FIFO protocol as WA-JEPA's ``close_loop/hugsim_client.py`` (verified against
``closed_loop.py``): the simulator writes ``pickle((obs, info))`` to
``<output>/obs_pipe`` and reads ``pickle(plan)`` from ``<output>/plan_pipe``;
teardown is ``pickle('Done')`` on obs_pipe. ``plan`` must be an ``(N, 2)`` float64
array (never ``None`` -- ``closed_loop.py`` does ``plan[:, [1, 0]]`` unconditionally).

Failure policy: never degrade silently. A failed inference step returns a zeroed
(braking) plan to keep the scenario alive, and the failure is counted in
``planner_stats.json`` so ``aggregate_results.py`` can mark that scenario
untrustworthy. The stats schema is kept identical to WA-JEPA's client so the
unmodified ``aggregate_results.py`` reads it.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def log(msg: str) -> None:
    print(f"[rcp-ad {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class _StepTimeout(Exception):
    pass


def _raise_step_timeout(signum, frame):
    raise _StepTimeout()


class step_watchdog:
    """SIGALRM guard around a single inference step.

    One scenario (scene-0930-easy-00, nuscenes) was observed hanging inside
    ``planner.plan()`` for 2+ hours with no exception and no CPU use (blocked, not
    crashed) -- the existing try/except around that call only catches raised
    exceptions, so a silent hang stalled the whole xargs work-pool indefinitely
    since run_rcp_all.sh runs datasets sequentially and waits for every scenario
    in a split to finish. SIGALRM forces the stuck call to raise, which the
    existing handler turns into a zeroed (braking) plan and a counted failure,
    matching the "never degrade silently" policy already used for real exceptions.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds

    def __enter__(self):
        signal.signal(signal.SIGALRM, _raise_step_timeout)
        signal.alarm(int(self.seconds))
        return self

    def __exit__(self, exc_type, exc, tb):
        signal.alarm(0)
        return False


def wait_for_pipes(obs_pipe: str, plan_pipe: str, timeout: float = 150.0) -> bool:
    # The model is already loaded onto the GPU by the time this is called (see main()),
    # so every second spent waiting here is a second the process holds its GPU slot even
    # though the sim side (closed_loop.py) has nothing to pair it with. Under xargs -P
    # work-pool concurrency, a sim crash before `os.mkfifo` (e.g. CUDA OOM while loading
    # the 3DGS scene) used to leak that memory for up to the old 3600s timeout while new
    # scenarios kept launching -- a runaway OOM cascade. closed_loop.py creates the FIFOs
    # right after `env.reset()` on gym.make, which in the slowest observed case (heavy
    # scene + contention) is well under a minute; 150s leaves generous margin while still
    # self-healing fast.
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(obs_pipe) and os.path.exists(plan_pipe):
            log(f"FIFOs ready after {time.time() - t0:.1f}s")
            return True
        time.sleep(0.5)
    return False


def _drain_with_stop(obs_pipe: str, plan_pipe: str) -> None:
    """Walk the protocol to its end after a fatal error so closed_loop.py does
    not block forever in ``open(plan_pipe)`` holding the GPU slot."""
    while True:
        try:
            with open(obs_pipe, "rb") as p:
                raw = p.read()
            if not raw:
                return
            if isinstance(pickle.loads(raw), str):
                return
            with open(plan_pipe, "wb") as p:
                p.write(pickle.dumps(np.zeros((8, 2), dtype=np.float64)))
        except Exception:
            return


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="scenario output dir (FIFOs live here)")
    ap.add_argument("--config", required=True, help="agent yaml, e.g. risk_drive_jepa_dit_null_agent.yaml")
    ap.add_argument("--checkpoint", required=True, help="r27 .ckpt path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-viz", type=int, default=0)
    args = ap.parse_args()

    # The task-machine suite starts every independent episode from the same seed.
    # Legacy launchers retain their existing behavior when this is not set.
    if "RCP_EVAL_SEED" in os.environ:
        import random
        import torch
        seed = int(os.environ["RCP_EVAL_SEED"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    output = args.output
    obs_pipe = os.path.join(output, "obs_pipe")
    plan_pipe = os.path.join(output, "plan_pipe")

    # ttt mode (risk rollout + Qwen3-VL skill selection + gradient TTT update) is
    # ~25s/step by measurement -- the null agent's 30s default would misfire on
    # every normal step, not just real hangs. Auto-detect from the yaml name
    # (same "ttt" vs "null" naming eval_top6_three_benchmarks.sh uses) unless
    # RCP_STEP_TIMEOUT_S is set explicitly.
    _step_timeout_default = 180.0 if "ttt" in Path(args.config).stem else 30.0
    step_timeout = float(os.environ.get("RCP_STEP_TIMEOUT_S", _step_timeout_default))

    # the planner module sits next to this file
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    dump_obs_n = int(os.environ.get("HUGSIM_DUMP_OBS", "0"))
    dumped = []

    log(f"step_timeout={step_timeout}s")
    stats = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "step_timeout_s": step_timeout,
        "n_steps": 0,
        "n_failures": 0,
        "n_hist_pad": 0,
        "failures": [],
        "latency_ms": [],
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    viz_dir = Path(output) / "viz"
    if args.save_viz:
        (viz_dir / "front").mkdir(parents=True, exist_ok=True)
    plan_log = []

    try:
        log("loading model")
        t0 = time.time()
        from rcp_hugsim_planner import RCPHugsimPlanner

        planner = RCPHugsimPlanner(
            repo_root=str(Path(__file__).resolve().parent),
            config_path=args.config,
            checkpoint_path=args.checkpoint,
            device=args.device,
            log=log,
        )
        stats["model_load_s"] = round(time.time() - t0, 1)
        log(f"model ready in {stats['model_load_s']}s")
    except Exception:
        log("model failed to load, this scenario cannot run:\n" + traceback.format_exc())
        stats["fatal"] = traceback.format_exc()
        with open(os.path.join(output, "planner_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        if wait_for_pipes(obs_pipe, plan_pipe):
            _drain_with_stop(obs_pipe, plan_pipe)
        return 1

    if not wait_for_pipes(obs_pipe, plan_pipe):
        log("FIFOs never appeared, giving up")
        return 1

    import cv2

    while True:
        with open(obs_pipe, "rb") as p:
            raw = p.read()
        if not raw:
            log("obs_pipe returned no data, treating as end of episode")
            break
        data = pickle.loads(raw)
        if isinstance(data, str):
            log(f"received control signal {data!r}, finishing")
            break
        obs, info = data

        if len(dumped) < dump_obs_n:
            dumped.append((obs, info))
            if len(dumped) == dump_obs_n:
                with open(os.path.join(output, "dumped_obs.pkl"), "wb") as f:
                    pickle.dump(dumped, f)
                log(f"dumped {dump_obs_n} real (obs, info) frames")

        t0 = time.time()
        try:
            with step_watchdog(step_timeout):
                plan = planner.plan(obs, info)
            if not (isinstance(plan, np.ndarray) and plan.ndim == 2 and plan.shape[1] == 2):
                raise RuntimeError(f"illegal waypoint shape: {getattr(plan, 'shape', type(plan))}")
            if not np.isfinite(plan).all():
                raise RuntimeError("waypoints contain NaN/Inf")
        except Exception:
            tb = traceback.format_exc()
            stats["n_failures"] += 1
            stats["failures"].append({"step": stats["n_steps"], "traceback": tb})
            log(f"!!! inference failed at step {stats['n_steps']}, braking plan "
                f"(scenario not trustworthy):\n{tb}")
            plan = np.zeros((planner.horizon, 2), dtype=np.float64)
        latency_ms = (time.time() - t0) * 1000.0
        stats["latency_ms"].append(round(latency_ms, 1))
        if os.environ.get("RCP_SUITE_MODE") and planner.traj_log:
            stats["n_gate_inject"] = stats.get("n_gate_inject", 0) + int(
                bool(planner.traj_log[-1].get("gate_inject", False)))

        with open(plan_pipe, "wb") as p:
            p.write(pickle.dumps(plan))

        if args.save_viz:
            try:
                step = stats["n_steps"]
                front = obs["rgb"]["CAM_FRONT"]
                cv2.imwrite(str(viz_dir / "front" / f"{step:04d}.jpg"),
                            cv2.cvtColor(front, cv2.COLOR_RGB2BGR),
                            [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                plan_log.append({
                    "step": step,
                    "traj_lidar": plan.tolist(),
                    "planner": planner.traj_log[-1] if planner.traj_log else None,
                    "ego_box": list(info["ego_box"]),
                    "command": int(np.asarray(info["command"]).ravel()[0]),
                    "ego_velo": float(np.asarray(info["ego_velo"]).ravel()[0]),
                    "timestamp": float(info["timestamp"]),
                })
            except Exception:
                log("viz archive failed (eval unaffected):\n" + traceback.format_exc())

        stats["n_steps"] += 1
        if stats["n_steps"] % 20 == 0:
            log(f"{stats['n_steps']} steps, last latency {latency_ms:.0f}ms, "
                f"{stats['n_failures']} failures")

    if os.environ.get("RCP_SUITE_MODE") and hasattr(planner.agent, "get_adaptation_status"):
        try:
            stats["adaptation_during_rollout"] = planner.agent.get_adaptation_status()
            planner.agent.shutdown()
            stats["adaptation_final"] = planner.agent.get_adaptation_status()
        except Exception:
            stats["n_failures"] += 1
            stats["failures"].append({"step": stats["n_steps"], "traceback": traceback.format_exc()})
            log("adaptation shutdown failed:\n" + traceback.format_exc())
    stats["n_hist_pad"] = planner.n_warmup_pad
    stats["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if stats["latency_ms"]:
        lm = np.asarray(stats["latency_ms"])
        stats["latency_summary"] = {
            "mean_ms": round(float(lm.mean()), 1),
            "p50_ms": round(float(np.percentile(lm, 50)), 1),
            "p95_ms": round(float(np.percentile(lm, 95)), 1),
            "max_ms": round(float(lm.max()), 1),
        }

    # Behaviour summary (cheap, derived from traj_log) -- the first thing to look
    # at when a score is surprising.
    try:
        tl = planner.traj_log
        if tl:
            hist: dict[str, int] = {}
            for e in tl:
                k = str(e.get("hugsim_command"))
                hist[k] = hist.get(k, 0) + 1
            stats["command_hist"] = hist
            ends = np.asarray([e["traj_ego"][-1] for e in tl if e.get("traj_ego")],
                              dtype=np.float64)
            if ends.size:
                stats["behavior"] = {
                    "fwd_end_mean_m": round(float(ends[:, 0].mean()), 3),
                    "lat_end_mean_m": round(float(ends[:, 1].mean()), 3),
                    "lat_end_abs_max_m": round(float(np.abs(ends[:, 1]).max()), 3),
                    "frac_lat_gt_2m": round(float((np.abs(ends[:, 1]) > 2.0).mean()), 3),
                }
    except Exception:
        log("behaviour summary failed (eval unaffected):\n" + traceback.format_exc())

    with open(os.path.join(output, "planner_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    if plan_log:
        with open(os.path.join(output, "plan_log.pkl"), "wb") as f:
            pickle.dump(plan_log, f)
    log(f"done: {stats['n_steps']} steps, {stats['n_failures']} failures, "
        f"{stats['n_hist_pad']} padded-history steps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
