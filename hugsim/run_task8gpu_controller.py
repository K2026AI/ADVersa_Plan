"""Timed-reference HUGSIM controller with an explicit CPU solver budget."""
from dataclasses import replace
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np


def launch_agent(shell_path, cuda_id, output):
    """Use the Bash entrypoint directly; task images need no zsh installation."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    log = output / "output.txt"
    print(f"[task-controller] agent launcher=bash script={shell_path} log={log}", flush=True)
    with log.open("w") as stream:
        return subprocess.Popen(["bash", str(shell_path), str(cuda_id), str(output)],
                                stdout=stream, stderr=subprocess.STDOUT)


def main():
    root = Path(os.environ["HUGSIM_ROOT"]).resolve()
    sys.path.insert(0, str(root))
    # The compatibility wrapper enters through runpy from WA-JEPA/close_loop.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sim.ilqr import lqr
    import sim.utils.launch_ad as launch_ad
    import sim.utils.plan as plan_module
    from run_resampled_controller import main as run_closed_loop

    # closed_loop imports launch from this module after the compatibility hooks.
    launch_ad.launch = launch_agent

    # Upstream hardcodes ~/.unified_data_cache even when HD_map.path is set.
    # Point the simulator's dataset constructor at the migrated, explicit cache.
    original_dataset = plan_module.UnifiedDataset
    def cached_dataset(*args, **kwargs):
        kwargs["cache_location"] = os.environ["HD_MAP_PATH"]
        return original_dataset(*args, **kwargs)
    plan_module.UnifiedDataset = cached_dataset
    print(f"[task-controller] trajdata cache={os.environ['HD_MAP_PATH']}", flush=True)

    # Reflection shutdown can take longer than upstream's 100-second grace.
    # Wait for the client to flush its statistics/memory before releasing this GPU slot.
    def wait_for_agent(process, tolerant=100):
        try:
            code = process.wait(timeout=float(os.environ.get("RCP_AGENT_SHUTDOWN_TIMEOUT_S", "900")))
        except subprocess.TimeoutExpired:
            process.kill()
            raise RuntimeError("agent shutdown timed out")
        if code:
            raise RuntimeError(f"agent exited with status {code}")
        print("The AD algorithm completed with return code 0.", flush=True)
    launch_ad.check_alive = wait_for_agent

    iterations = int(os.environ.get("ILQR_MAX_ITERATIONS", "100"))
    seconds = float(os.environ.get("ILQR_MAX_SOLVE_TIME_S", "0"))
    if iterations < 1 or not np.isfinite(seconds) or seconds < 0:
        raise ValueError("invalid iLQR iteration/time budget")
    lqr.solver_params = replace(lqr.solver_params,
                               max_ilqr_iterations=iterations,
                               max_solve_time=seconds if seconds else None)
    seed = int(os.environ.get("RCP_EVAL_SEED", "0"))
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    print(f"[task-controller] max_iterations={iterations} max_solve_time="
          f"{seconds if seconds else 'disabled'} seed={seed}", flush=True)
    run_closed_loop()


if __name__ == "__main__":
    main()
