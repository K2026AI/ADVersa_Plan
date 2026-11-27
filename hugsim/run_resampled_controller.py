"""Run HUGSIM with the reference and iLQR dynamics on the simulator clock.

The r27 policy produces 8 waypoints spaced 0.5 s apart. With sim dt=0.25 s,
prepend the current pose and interpolate to 17 reference states over the same
4 s horizon. Configure the actual iLQR solver with dt=0.25 s as well.
This entry patches only its own simulator process; upstream files stay intact.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache, partial
import importlib
import os
from pathlib import Path
import runpy
import sys

import numpy as np


def reference_states(plan_traj, plan_dt=0.5, sim_dt=None):
    """Convert lidar (right, forward) waypoints to timed iLQR references."""
    sim_dt = plan_dt if sim_dt is None else sim_dt
    if not all(np.isfinite(dt) and dt > 0 for dt in (plan_dt, sim_dt)):
        raise ValueError("plan_dt and sim_dt must be finite and positive")
    plan = np.asarray(plan_traj, dtype=np.float64)
    if plan.ndim != 2 or plan.shape[1] != 2 or len(plan) == 0:
        raise ValueError("plan_traj must have shape (N, 2), with N >= 1")
    if not np.isfinite(plan).all():
        raise ValueError("plan_traj contains non-finite coordinates")

    ref_fr = np.zeros((len(plan) + 1, 2), dtype=np.float64)
    ref_fr[1:] = plan[:, [1, 0]]
    ref_t = np.arange(len(ref_fr), dtype=np.float64) * plan_dt
    if not np.isclose(sim_dt, plan_dt, rtol=0, atol=1e-9):
        # A fractional final interval cannot be executed by a fixed-step solver;
        # include every complete simulator step without extrapolating the plan.
        n_steps = int(np.floor(ref_t[-1] / sim_dt + 1e-9))
        if n_steps < 1:
            raise ValueError("trajectory horizon is shorter than one simulator step")
        sample_t = np.arange(n_steps + 1, dtype=np.float64) * sim_dt
        ref_fr = np.column_stack([
            np.interp(sample_t, ref_t, ref_fr[:, 0]),
            np.interp(sample_t, ref_t, ref_fr[:, 1]),
        ])

    states = np.zeros((len(ref_fr), 5), dtype=np.float64)
    states[:, :2] = ref_fr
    delta = np.diff(ref_fr, axis=0)
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    heading = np.where(heading > np.pi / 2, heading - np.pi, heading)
    heading = np.where(heading < -np.pi / 2, heading + np.pi, heading)
    states[1:, 2] = heading
    return states


@lru_cache(maxsize=8)
def solver_for_dt(discretization_time):
    """Keep upstream costs and constraints, replacing its hardcoded 0.5 s dt."""
    lqr = importlib.import_module("sim.ilqr.lqr")
    params = replace(lqr.solver_params, discretization_time=discretization_time)
    return lqr.ILQRSolver(
        solver_params=params, warm_start_params=lqr.warm_start_params
    )


def plan2control(plan_traj, init_state, discretization_time=0.5):
    # Upstream plan2control accepts only two arguments and uses a global solver.
    # Passing an extra keyword to it would not change its dynamics.
    solutions = solver_for_dt(float(discretization_time)).solve(init_state, plan_traj)
    command = solutions[-1].input_trajectory[0]
    return command[0], command[1]


def traj2control(plan_traj, info, plan_dt=0.5, sim_dt=None):
    sim_dt = plan_dt if sim_dt is None else sim_dt
    states = reference_states(plan_traj, plan_dt=plan_dt, sim_dt=sim_dt)
    current = np.array([0.0, 0.0, 0.0, info["ego_velo"], info["ego_steer"]])
    return plan2control(states, current, discretization_time=sim_dt)


def main():
    hugsim = Path(os.environ.get("HUGSIM_ROOT", os.getcwd())).resolve()
    if Path.cwd().resolve() != hugsim:
        raise SystemExit(f"Run this entry from {hugsim}")
    sys.path.insert(0, str(hugsim))
    from omegaconf import OmegaConf
    import sim.utils.sim_utils as su

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kinematic_path", required=True)
    args, _ = parser.parse_known_args()
    sim_dt = float(OmegaConf.load(args.kinematic_path).dt)
    plan_dt = float(os.environ.get("RCP_PLAN_DT_S", "0.5"))
    history_dt = float(os.environ.get("RCP_SIM_DT_S", str(sim_dt)))
    if not np.isclose(history_dt, sim_dt, rtol=0, atol=1e-9):
        raise SystemExit("RCP_SIM_DT_S differs from kinematic.dt; agent history would use the wrong clock")
    # Validate both clocks and construct the solver before starting a rollout.
    reference_states(np.zeros((1, 2)), plan_dt, sim_dt)
    solver_for_dt(sim_dt)
    su.traj2control = partial(traj2control, plan_dt=plan_dt, sim_dt=sim_dt)
    print(
        f"[resampled-controller] protocol=resampled_v1 plan_dt={plan_dt} "
        f"sim_dt={sim_dt} solver_dt={sim_dt}; heading=atan2(right, forward)",
        flush=True,
    )
    runpy.run_path(str(hugsim / "closed_loop.py"), run_name="__main__")


if __name__ == "__main__":
    main()
