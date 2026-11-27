#!/usr/bin/env python3
"""Portable HUGSIM mode comparison. Run through run_task8gpu_suite.sh."""
from __future__ import annotations

import concurrent.futures
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
DATASET_COUNTS = {"nuscenes": 88, "kitti360": 113, "waymo": 108, "pandaset": 127}
# mode -> gradient TTT, text-memory reflection (all non-null modes use risk gating).
MODES = {"null": (0, 0), "risk": (0, 0), "ttt": (1, 0), "reflection": (1, 1)}
ASSET_RE = re.compile(r"([0-9_]+)/postprocess/shadow\.pth")
ACTIVE: dict[int, subprocess.Popen] = {}
ACTIVE_LOCK = threading.Lock()
CANCELLED = threading.Event()


def say(message):
    print(message, flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def signature(path, digest=False):
    p = Path(path).resolve(strict=True)
    result = {"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
    if digest:
        result["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
    return result


@dataclass
class Scenario:
    dataset: str
    name: str
    directory: str
    text: str
    max_t: float | None


def scan_scenarios(data_root, datasets, validate_assets=True):
    """Preserve scenario semantics; only normalize released asset paths."""
    from omegaconf import OmegaConf
    selected, excluded, original = [], [], {}
    for ds in datasets:
        scenario_root = Path(os.environ.get("HUGSIM_SCENARIO_ROOT", str(data_root)))
        paths = sorted((scenario_root / ds).glob("*.yaml"))
        if len(paths) != DATASET_COUNTS[ds]:
            raise ValueError(f"{ds}: expected {DATASET_COUNTS[ds]} source YAMLs, found {len(paths)}")
        original[ds] = len(paths)
        rows = []
        for path in paths:
            text = ASSET_RE.sub(r'"\1"', path.read_text())
            cfg = OmegaConf.create(text)
            if (ds == "waymo" and path.name == "scene-140045460035-hard-00.yaml"
                    and cfg.start_velo == "1R"):
                excluded.append({"dataset": ds, "scenario": path.name,
                                 "reason": "official start_velo is the nonnumeric string 1R"})
                continue
            for field in ("start_velo", "start_steer"):
                value = cfg[field]
                if isinstance(value, (str, bool)) or not math.isfinite(float(value)):
                    raise ValueError(f"{path}: {field} must be numeric, got {value!r}")
            if not isinstance(cfg.scene_name, str):
                raise ValueError(f"{path}: scene_name must be a quoted string")
            for filename in ("ground_param.pkl", "scene.pth"):
                scene_file = data_root / "scenes" / ds / cfg.scene_name / filename
                if validate_assets and not scene_file.is_file():
                    raise FileNotFoundError(f"missing 3DGS scene file: {scene_file}")
            if cfg.get("load_HD_map", False):
                cache = Path(os.environ["HD_MAP_PATH"]) / os.environ["HD_MAP_VERSION"]
                for relative in ("scenes_list.dill", f"{cfg.scene_name}/scene_metadata_dt0.10.dill",
                                 f"{cfg.scene_name}/agent_data_dt0.10.feather",
                                 f"{cfg.scene_name}/scene_index_dt0.10.pkl"):
                    if validate_assets and not (cache / relative).is_file():
                        raise FileNotFoundError(f"HD-map cache file missing: {cache / relative}")
            for actor in cfg.get("plan_list") or []:
                if not isinstance(actor[5], str):
                    raise ValueError(f"{path}: actor asset ID is not a string")
                for filename in ("gs.pth", "wlh.json"):
                    asset = data_root / "3DRealCar" / actor[5] / filename
                    if validate_assets and not asset.is_file():
                        raise FileNotFoundError(asset)
            match = re.search(r"\bmax_t:\s*([0-9.]+)", text)
            rows.append(Scenario(ds, path.name, f"{cfg.scene_name}_{cfg.mode}", text,
                                 float(match[1]) if match else None))
        selected.extend(rows)
    keys = [(r.dataset, r.directory) for r in selected]
    if len(keys) != len(set(keys)):
        raise ValueError("two scenarios resolve to the same output directory")
    return selected, excluded, original


def gpu_inventory():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free,compute_cap",
        "--format=csv,noheader,nounits"], check=True, text=True, capture_output=True)
    return [{"id": row[0].strip(), "uuid": row[1].strip(), "name": row[2].strip(),
             "total_mib": int(row[3]), "free_mib": int(row[4]), "cc": row[5].strip()}
            for row in csv.reader(result.stdout.splitlines())]


def check_runtime_executables():
    for executable in ("nvidia-smi", "bash"):
        if not shutil.which(executable):
            raise FileNotFoundError(f"required executable: {executable}")


def check_simulator_dependencies():
    """Match MoviePy's encoder choice, including imageio's bundled ffmpeg."""
    binary = os.environ.get("FFMPEG_BINARY", "ffmpeg-imageio")
    if binary == "ffmpeg-imageio":
        import imageio_ffmpeg
        binary = imageio_ffmpeg.get_ffmpeg_exe()
    elif binary == "auto-detect":
        binary = shutil.which("ffmpeg") or shutil.which("avconv")
    if not binary:
        raise FileNotFoundError("no video encoder: retain imageio-ffmpeg or set FFMPEG_BINARY")
    binary = shutil.which(binary)
    if not binary:
        raise FileNotFoundError("FFMPEG_BINARY does not resolve to an executable")
    result = subprocess.run([binary, "-version"], text=True, capture_output=True, check=True)
    os.environ["FFMPEG_BINARY"] = binary
    from moviepy import ImageSequenceClip  # noqa: F401
    say(json.dumps({"ffmpeg": binary, "ffmpeg_version": result.stdout.splitlines()[0]}))


def probe_gpu():
    """Execute all three custom kernels, including HUGSIM's nonstandard gsplat API."""
    import numpy as np
    import torch
    from gsplat.rendering import rasterization
    from simple_knn._C import distCUDA2
    import tinycudann as tcnn

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.manual_seed(0)
    points = torch.randn(256, 3, device="cuda")
    assert torch.isfinite(distCUDA2(points)).all()
    network = tcnn.NetworkWithInputEncoding(
        n_input_dims=3, n_output_dims=4,
        encoding_config={"otype": "Frequency", "n_frequencies": 2},
        network_config={"otype": "FullyFusedMLP", "activation": "ReLU",
                        "output_activation": "None", "n_neurons": 32, "n_hidden_layers": 1})
    assert torch.isfinite(network(torch.rand(128, 3, device="cuda"))).all()
    n = 128
    means = torch.randn(n, 3, device="cuda") * 0.2
    means[:, 2] += 3
    rendered, alpha, _ = rasterization(
        means=means,
        quats=torch.nn.functional.normalize(torch.randn(n, 4, device="cuda"), dim=-1),
        scales=torch.full((n, 3), 0.03, device="cuda"),
        opacities=torch.full((n,), 0.5, device="cuda"),
        colors=torch.rand(n, 16, 3, device="cuda"),
        viewmats=torch.eye(4, device="cuda")[None],
        Ks=torch.tensor([[[50., 0, 32], [0, 50., 32], [0, 0, 1]]], device="cuda"),
        width=64, height=64, smts=torch.rand(1, n, 20, device="cuda"),
        flows=torch.zeros(1, n, 3, device="cuda"), render_mode="RGB+ED+S+F",
        sh_degree=3, near_plane=0.01, far_plane=500, packed=False,
        backgrounds=torch.zeros(1, 3, device="cuda"))
    torch.cuda.synchronize()
    assert torch.isfinite(rendered).all() and torch.isfinite(alpha).all()
    assert rendered.shape[-1] == 27, "HUGSIM requires RGB+depth+20 semantic+3 flow channels"
    cc = torch.cuda.get_device_capability(0)
    say(json.dumps({"gpu": torch.cuda.get_device_name(0), "cc": list(cc),
                    "python": sys.version.split()[0], "torch": torch.__version__,
                    "cuda": torch.version.cuda, "numpy": np.__version__,
                    "np_string_compat": hasattr(np, "string_"),
                    "gsplat_channels": rendered.shape[-1]}))


def check_agent_dependencies():
    import torch
    import cv2  # noqa: F401
    from arbwam.stage2.planner.risk_dit_agent import RiskDriveJEPADiTAgent  # noqa: F401
    if any(m != "null" for m in os.environ["MODES"].split()):
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration  # noqa: F401
        from arbwam.stage2.planner.risk_dit_ttt_agent import RiskDriveJEPADiTTTTTAgent  # noqa: F401
        if os.environ.get("RCP_INJECTION_POLICY", "legacy") != "legacy":
            from tuning_agent import HugSimTuningAgent  # noqa: F401
        from arbwam.skills.corpus import AccidentCorpus
        assert AccidentCorpus.load().records, "accident annotation corpus is missing/empty"
        qwen = Path(os.environ["ARBWAM_QWEN_PATH"])
        AutoTokenizer.from_pretrained(qwen, local_files_only=True)
        index = qwen / "model.safetensors.index.json"
        weights = (set(json.loads(index.read_text())["weight_map"].values()) if index.is_file()
                   else {"model.safetensors"})
        for filename in weights:
            if not (qwen / filename).is_file():
                raise FileNotFoundError(f"Qwen weight shard missing: {qwen / filename}")
        # mmap inspects checkpoint metadata without allocating a second 16GB model.
        ck = torch.load(os.environ["RCP_STAGE1_CKPT"], map_location="cpu", weights_only=False, mmap=True)
        cfg = ck["cfg"]
        if not ck["model"]:
            raise ValueError("Stage-1 checkpoint has an empty model")
        from arbwam.stage2.engine.check_stage1_compat import checkpoint_hidden_size, configured_hidden_size
        hidden = checkpoint_hidden_size(ck["model"])
        if hidden is None or hidden != configured_hidden_size(str(qwen)):
            raise ValueError("Stage-1 checkpoint and Qwen hidden sizes differ")
        backbone = cfg["backbone"].get("weights")
        if backbone:
            path = Path(backbone)
            if not path.is_absolute():
                path = Path(os.environ["WS_ROOT"]) / path
            if not path.is_file():
                raise FileNotFoundError(f"Stage-1 backbone missing: {path}")
        # Validate the persisted input before starting eight heavyweight agents.
        if not isinstance(json.loads(Path(os.environ["RCP_SKILL_BANK_PATH"]).read_text()), dict):
            raise ValueError("input risk memory must be a JSON object")
    say(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__,
                    "cuda": torch.version.cuda}))


def simulator_env(gpu=None, site=None):
    """Only simulator children see rebuilt operators; agent imports keep their ABI."""
    env = dict(os.environ)
    site = site or env.get("SIM_OPERATOR_SITE")
    if site:
        env["PYTHONPATH"] = str(site) + os.pathsep + env.get("PYTHONPATH", "")
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    return env


def cutlass_source(tcnn_source):
    """Resolve the bundled headers without relying on a developer's /tmp link."""
    dependencies = Path(tcnn_source) / "dependencies"
    required = ("include/cutlass/cutlass.h", "include/cute/tensor.hpp",
                "tools/util/include/cutlass/util/host_tensor.h")
    for candidate in (dependencies / "cutlass", dependencies / "cutlass_real"):
        if all((candidate / relative).is_file() for relative in required):
            return candidate
    link = dependencies / "cutlass"
    detail = f" (link points to {os.readlink(link)})" if link.is_symlink() else ""
    raise FileNotFoundError(
        f"tinycudann CUTLASS headers missing/incomplete under {dependencies}{detail}; "
        "retain complete CUTLASS include/ and tools/util/include/ in cutlass or cutlass_real")


def stage_extension_source(source, target, cutlass=None):
    """Copy source and materialize CUTLASS headers inside the task's build tree."""
    source, target = Path(source), Path(target)
    ignored = shutil.ignore_patterns("build", "dist", "*.egg-info", "*.so", "*.o", "__pycache__", ".git")
    def ignore(directory, names):
        out = set(ignored(directory, names))
        if cutlass is not None and Path(directory) == source / "dependencies":
            # A broken cutlass link must not reach copytree; also avoid copying
            # the same 33 MB header bundle twice.
            out.update({"cutlass", "cutlass_real"})
        return out
    shutil.copytree(source, target, ignore=ignore)
    if cutlass is not None:
        shutil.copytree(cutlass, target / "dependencies/cutlass", ignore=ignored)


def rebuild_extensions(sim_python, inventory, build_root):
    from torch.utils.cpp_extension import CUDA_HOME
    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise RuntimeError("CUDA toolkit/nvcc missing; retain the development CUDA toolkit in the image")
    src_root = Path(os.environ["HUGSIM_DATA_ROOT"]) / "third_party_src"
    sources = [Path(os.environ.get("GSPLAT_SRC", src_root / "HUGSIM_splat-src")),
               Path(os.environ.get("SIMPLE_KNN_SRC", src_root / "simple-knn-patched")),
               Path(os.environ.get("TINYCUDANN_SRC", src_root / "tiny-cuda-nn-master"))]
    for path in sources:
        if not path.is_dir():
            raise FileNotFoundError(f"CUDA rebuild source missing: {path}")
    # Check all dependencies before spending minutes compiling the first two packages.
    cutlass = cutlass_source(sources[2])
    say(f"[build] tinycudann CUTLASS headers={cutlass}")
    arch = sorted({g["cc"] for g in inventory})
    env = dict(os.environ, TORCH_CUDA_ARCH_LIST=";".join(arch),
               TCNN_CUDA_ARCHITECTURES=";".join(a.replace(".", "") for a in arch),
               MAX_JOBS=os.environ.get("MAX_JOBS", "4"), PIP_NO_INDEX="1", BUILD_NO_CUDA="0")
    build_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="cuda-src-", dir=build_root))
    site = stage / "site"
    for source in sources:
        target = stage / source.name
        stage_extension_source(source, target, cutlass=cutlass if source == sources[2] else None)
        setup = target / "bindings/torch" if source == sources[2] else target
        say(f"[build] {source.name}, architectures={arch}, staged source={setup}")
        subprocess.run([sim_python, "-m", "pip", "install", "--no-build-isolation",
                        "--no-deps", "--no-cache-dir", "--target", str(site), str(setup)],
                       env=env, cwd=setup, check=True)
    return site


def terminate_group(process):
    # Also clean up an agent left behind after its simulator already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def trusted_result(directory, expected_mode=None):
    st = {}
    try:
        st = json.loads((directory / "planner_stats.json").read_text())
        ev = json.loads((directory / "eval.json").read_text())
        ok = (not st.get("fatal") and st.get("n_failures") == 0
              and st.get("n_steps", 0) > 0 and math.isfinite(float(ev["hdscore"])))
        if expected_mode is not None:
            ok &= st.get("task_suite_mode") == expected_mode
        return ok, ev, st
    except (OSError, ValueError, KeyError, TypeError):
        return False, {}, st


def run_scenario(scenario, mode, gpu, root, config, stop):
    out = root / f"{scenario.dataset}_ltf" / scenario.directory
    good, _, _ = trusted_result(out, mode)
    if good:
        say(f"[skip] {mode}/{scenario.name}")
        return True
    if stop.is_set() or CANCELLED.is_set():
        return False
    # All paths are generated below this mode's locked result directory.
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    from omegaconf import OmegaConf
    episode_config = config
    if mode != "null":
        cfg = OmegaConf.load(config)
        cfg.ttt_snapshot_dir = str(out / "ttt_state")
        cfg.ttt_log_path = str(out / "ttt_updates.jsonl")
        cfg.gate_log_path = str(out / "gate.jsonl")
        cfg.rerank_log_path = str(out / "rerank.jsonl")
        cfg.online_adaptation.output_dir = str(out / "memory")
        cfg.online_adaptation.memory_path = str(out / "memory/feedback.jsonl")
        episode_config = out / "agent_ttt.yaml"
        OmegaConf.save(cfg, episode_config)
    log = root / f"{scenario.dataset}_logs" / (Path(scenario.name).stem + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    # nvidia-smi indices and CUDA ordinals need not have the same ordering.
    # Use the selected device's UUID for BOTH processes to avoid that ambiguity.
    cuda_id = gpu.get("uuid", gpu["id"])
    env = dict(simulator_env(),
               CUDA_VISIBLE_DEVICES=cuda_id,
               HUGSIM_COMPAT_INNER=str(HERE / "run_task8gpu_controller.py"),
               WM_CONFIG=str(episode_config), WM_SAVE_VIZ=os.environ.get("SAVE_VIZ", "0"),
               RCP_SUITE_MODE=mode,
               RCP_AGENT_PYTHONPATH=os.environ.get("PYTHONPATH", ""),
               RCP_TTT_ENABLE=str(MODES[mode][0]), RCP_ONLINE_ADAPT_ENABLE=str(MODES[mode][1]),
               RCP_REFLECTION_OUTPUT_DIR=str(out / "memory"),
               RCP_PLAN_DT_S="0.5", RCP_SIM_DT_S="0.25", RCP_MODEL_INTERVAL_S="0.5",
               RCP_AUTOCAST_BF16="1", RCP_ARBWAM_ROOT=os.environ["RCP_ARBWAM_ROOT"],
               VJEPA_SKIP_PRETRAIN_LOAD="1", NAVSIM_DEVKIT_ROOT=os.environ["NAVSIM_ROOT"],
               AD_BASE_LD_LIBRARY_PATH=os.environ.get("LD_LIBRARY_PATH", "/usr/local/nvidia/lib64"))
    command = [os.environ["SIM_PYTHON"], "-u",
               str(Path(os.environ["WAJEPA_ROOT"]) / "close_loop/run_upstream_compat.py"),
               "--scenario_path", str(root / "scenarios" / scenario.dataset / scenario.name),
               "--base_path", str(root / f"{scenario.dataset}_base.yaml"),
               "--camera_path", str(Path(os.environ["HUGSIM_ROOT"]) / f"configs/sim/{scenario.dataset}_camera.yaml"),
               "--kinematic_path", str(Path(os.environ["HUGSIM_ROOT"]) / "configs/sim/kinematic.yaml"),
               "--ad", "ltf", "--ad_cuda", cuda_id]
    timeout = float(os.environ.get("SCENARIO_TIMEOUT_S", "1800" if mode == "null" else "14400"))
    say(f"[start] {mode}/{scenario.name} gpu={gpu['id']}")
    started = time.monotonic()
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=os.environ["HUGSIM_ROOT"], env=env,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        with ACTIVE_LOCK:
            ACTIVE[process.pid] = process
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            code = 124
            stream.write(f"\n[TIMEOUT] exceeded {timeout}s\n")
        finally:
            terminate_group(process)
            with ACTIVE_LOCK:
                ACTIVE.pop(process.pid, None)
    good, ev, stats = trusted_result(out)
    if stats.get("fatal"):
        stop.set()  # A model load failure affects every scenario: stop dispatching.
    if good and code == 0:
        stats["task_suite_mode"] = mode
        stats["task_gpu_id"] = gpu["id"]
        write_json(out / "planner_stats.json", stats)
    else:
        good = False
    say(f"[{'ok' if good else 'FAIL'}] {mode}/{scenario.name} gpu={gpu['id']} "
        f"elapsed={time.monotonic()-started:.0f}s hd={ev.get('hdscore')} log={log}")
    return good


def dispatch_scenarios(scenarios, mode, selected_gpus, run_root, config):
    stop = threading.Event()
    if os.environ.get("CANARY", "1") == "1":
        say(f"[canary] {mode}: validating one complete episode before parallel dispatch")
        if not run_scenario(scenarios[0], mode, selected_gpus[0], run_root, config, stop):
            say("[canary FAIL] parallel dispatch cancelled; inspect the episode logs")
            return False
    jobs = queue.Queue()
    for scenario in scenarios:
        jobs.put(scenario)
    def worker(gpu):
        ok = True
        while not stop.is_set() and not CANCELLED.is_set():
            try:
                scenario = jobs.get_nowait()
            except queue.Empty:
                break
            try:
                ok = run_scenario(scenario, mode, gpu, run_root, config, stop) and ok
            except Exception as exc:
                say(f"[worker FAIL] {scenario.name}: {exc}")
                stop.set()
                ok = False
        return ok
    slots = int(os.environ["NULL_PER_GPU"] if mode == "null" else os.environ["RISK_PER_GPU"])
    say(f"[mode] {mode}: {len(selected_gpus)} GPUs x {slots}, {len(scenarios)} episodes")
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected_gpus)*slots) as pool:
        futures = [pool.submit(worker, gpu) for gpu in selected_gpus for _ in range(slots)]
        results = [f.result() for f in futures]
    return all(results) and not CANCELLED.is_set()


def collect_rows(root, scenarios):
    rows = {}
    for s in scenarios:
        good, ev, stats = trusted_result(root / f"{s.dataset}_ltf" / s.directory, root.name)
        key = f"{s.dataset}/{s.directory}"
        if good:
            latency = stats.get("latency_ms") or []
            rows[key] = {"dataset": s.dataset, "hdscore": float(ev["hdscore"]),
                         "tier": next((t for t in ("easy", "medium", "hard", "extreme") if f"-{t}-" in s.name), "unknown"),
                         "metrics": {k: float(ev[k]) for k in ("nc", "dac", "ttc", "c", "pdms", "rc", "hdscore") if k in ev},
                         "steps": stats["n_steps"],
                         "n_gate_inject": stats.get("n_gate_inject", 0),
                         "adaptation_during_rollout": stats.get("adaptation_during_rollout", {}),
                         "latency_ms": sum(latency) / len(latency) if latency else None,
                         "reached_max_t": s.max_t is not None and stats["n_steps"] * 0.25 >= s.max_t,
                         "max_t": s.max_t}
    return rows


def mean_over_splits(rows, keys):
    groups = {}
    for key in keys:
        r = rows[key]
        groups.setdefault(r["dataset"], []).append(r["hdscore"])
    return sum(sum(v) / len(v) for v in groups.values()) / len(groups) if groups else None


def compare(root, modes, scenarios, excluded, original, mode_roots=None):
    mode_roots = mode_roots or {m: root / m for m in modes}
    data = {m: collect_rows(mode_roots[m], scenarios) for m in modes}
    common = set.intersection(*(set(rows) for rows in data.values()))
    flagged = {key for rows in data.values() for key, row in rows.items() if row["reached_max_t"]}
    comparable = common - flagged
    result = {"original_counts": original, "excluded_invalid": excluded,
              "n_selected_per_mode": len(scenarios), "n_common_trusted": len(common),
              "n_common_without_max_t_ambiguity": len(comparable),
              "max_t_flagged_union": sorted(flagged), "modes": {}}
    lines = ["# HUGSIM r27 task-machine comparison", "",
             "HD-Score is the unweighted mean of the included split means.",
             "Adaptation resets from the input checkpoint/memory for every episode.",
             "Raw scores include max_t-ambiguous rollouts; the common-set column excludes",
             "any episode that reached max_t in any selected mode.", "",
             "| Mode | Trusted / selected | Raw HD-Score | Common set HD-Score | Mean planner ms/step |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode, rows in data.items():
        raw = mean_over_splits(rows, rows)
        score = mean_over_splits(rows, comparable)
        lat = [r["latency_ms"] for r in rows.values() if r["latency_ms"] is not None]
        latency = sum(lat) / len(lat) if lat else None
        result["modes"][mode] = {"n_trusted": len(rows), "raw_hdscore": raw,
                                  "common_hdscore": score, "mean_episode_latency_ms": latency,
                                  "injected_steps": sum(r["n_gate_inject"] for r in rows.values()),
                                  "reflection_updates_during_rollout": sum(
                                      r["adaptation_during_rollout"].get("memory", {}).get("reflection_count", 0)
                                      for r in rows.values()),
                                  "max_t_flagged": sorted(k for k, r in rows.items() if r["reached_max_t"]),
                                  "missing_or_failed": sorted(f"{s.dataset}/{s.directory}" for s in scenarios
                                                              if f"{s.dataset}/{s.directory}" not in rows)}
        fmt = lambda value: "pending" if value is None else f"{value:.4f}"
        lines.append(f"| {mode} | {len(rows)} / {len(scenarios)} | {fmt(raw)} | {fmt(score)} | {fmt(latency)} |")
    lines += ["", f"Common trusted episodes: {len(common)}; after max_t exclusions: {len(comparable)}.",
              f"Original scenarios in selected splits: {sum(original.values())}; selected: {len(scenarios)}.",
              "", "Known invalid source scenarios:"]
    lines += [f"- {e['dataset']}/{e['scenario']}: {e['reason']}" for e in excluded] or ["- None"]
    lines += ["", "The copied WA-JEPA per-split reports retain its legacy WA-JEPA column label;",
              "all model scores in this run are r27. Published baseline numbers use another protocol.", ""]
    write_json(root / "comparison.json", result)
    (root / "COMPARISON.md").write_text("\n".join(lines))
    say(f"[comparison] {root / 'COMPARISON.md'}")
    return all(len(rows) == len(scenarios) for rows in data.values())


def compare_parallel(root, modes, scenarios, excluded, original):
    roots = {m: root / f"{m}_job" / m for m in modes}
    manifests = {m: json.loads((roots[m] / "evaluation_protocol.json").read_text()) for m in modes}
    common_fields = ("protocol", "memory_scope", "dit_layers", "pretrain", "plan_dt", "sim_dt", "solver_dt", "max_iterations",
                     "max_solve_time_s", "seed", "code_sha256", "simulator_code_sha256", "checkpoint", "scenario_sha256",
                     "kinematic", "excluded_invalid", "thread_env", "deployment_env")
    reference = manifests[modes[0]]
    expected_scenes = hashlib.sha256("".join(s.dataset+s.name+s.text for s in scenarios).encode()).hexdigest()
    if reference["scenario_sha256"] != expected_scenes:
        raise ValueError("report scenario selection differs from the evaluated selection")
    risk_reference = None
    for mode, manifest in manifests.items():
        for key in common_fields:
            if manifest.get(key) != reference.get(key):
                raise ValueError(f"cannot compare incompatible tasks: {mode}.{key}")
        if manifest["mode"] != mode or (manifest["gradient_ttt"], manifest["reflection"]) != MODES[mode]:
            raise ValueError(f"mode manifest mismatch: {mode}")
        if mode != "null":
            risk_identity = {k: manifest[k] for k in ("stage1", "input_memory", "qwen_config")}
            if risk_reference is not None and risk_reference != risk_identity:
                raise ValueError("risk tasks used different Stage-1/Qwen/input memories")
            risk_reference = risk_identity
    complete = compare(root, modes, scenarios, excluded, original, roots)
    write_json(root / "task_sources.json", {m: {"directory": str(roots[m]), "hardware": manifests[m]["hardware"]}
                                           for m in modes})
    return complete


def main(command):
    if command == "plan":
        return main_unlocked(command)
    import fcntl
    root = Path(os.environ["SUITE_ROOT"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Hold the lock during preflight/build as well as evaluation.
    with (root / ".suite.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another task owns {root}; use a distinct SUITE_ROOT") from None
        return main_unlocked(command)


def main_unlocked(command):
    from omegaconf import OmegaConf
    from tuning_config import apply_overrides, settings as tuning_settings
    # Validate tuning before any GPU work, including plan/check commands.
    tuning_settings()
    apply_overrides(OmegaConf.create({}), "risk")
    modes = os.environ["MODES"].split()
    datasets = os.environ["DATASETS"].split()
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError(f"MODES must be distinct values from {list(MODES)}")
    if not datasets or len(set(datasets)) != len(datasets) or any(d not in DATASET_COUNTS for d in datasets):
        raise ValueError(f"invalid DATASETS: {datasets}")
    root = Path(os.environ["SUITE_ROOT"]).resolve()
    data_root = Path(os.environ["HUGSIM_DATA_ROOT"]).resolve()
    source_config = Path(os.environ["RCP_ARBWAM_ROOT"]) / "arbwam/stage2/navsim_configs/agent"
    required = [os.environ[k] for k in ("WM_CHECKPOINT", "RCP_PRETRAIN_PT", "SIM_PYTHON", "WM_PYTHON")]
    required += [Path(os.environ["VJEPA_ROOT"]) / "vjepa2", source_config / "risk_drive_jepa_dit_null_agent.yaml",
                 source_config / "risk_drive_jepa_dit_ttt_agent.yaml",
                 Path(os.environ["HUGSIM_ROOT"]) / "closed_loop.py"]
    required += [HERE / name for name in (
        "run_rcp_ad.sh", "rcp_hugsim_client.py", "rcp_hugsim_planner.py",
        "run_task8gpu_controller.py", "run_resampled_controller.py")]
    required.append(Path(os.environ["WAJEPA_ROOT"]) / "close_loop/run_upstream_compat.py")
    if any(m != "null" for m in modes):
        required += [os.environ["RCP_STAGE1_CKPT"], os.environ["RCP_SKILL_BANK_PATH"],
                     Path(os.environ["ARBWAM_QWEN_PATH"]) / "config.json"]
    for path in required:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    kinematic = Path(os.environ["HUGSIM_ROOT"]) / "configs/sim/kinematic.yaml"
    if float(OmegaConf.load(kinematic).dt) != 0.25:
        raise ValueError("this protocol requires kinematic.dt=0.25")
    if (int(os.environ["ILQR_MAX_ITERATIONS"]) < 1
            or not math.isfinite(float(os.environ["ILQR_MAX_SOLVE_TIME_S"]))
            or float(os.environ["ILQR_MAX_SOLVE_TIME_S"]) < 0):
        raise ValueError("invalid CPU solver budget")
    scenarios, excluded, original = scan_scenarios(data_root, datasets, validate_assets=command != "plan")
    tiers = os.environ.get("TIERS", "easy medium hard extreme").split()
    if not tiers or len(set(tiers)) != len(tiers) or set(tiers) - {"easy", "medium", "hard", "extreme"}:
        raise ValueError(f"invalid TIERS: {tiers}")
    scenarios = [s for s in scenarios if any(f"-{tier}-" in s.name for tier in tiers)]
    names = set(os.environ.get("SCENARIOS", "").split())
    if names:
        scenarios = [s for s in scenarios if Path(s.name).stem in names]
        found = {Path(s.name).stem for s in scenarios}
        if found != names:
            raise ValueError(f"SCENARIOS missing from selection: {sorted(names-found)}")
    if not scenarios:
        raise ValueError("no scenarios selected")
    raw_ids = os.environ.get("GPU_IDS", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    ids = [g.strip() for g in raw_ids.split(",")] if raw_ids else None
    if ids is not None and (len(set(ids)) != len(ids) or any(not re.fullmatch(r"\d+|GPU-[A-Za-z0-9-]+", g) for g in ids)):
        raise ValueError("GPU_IDS must contain distinct NVIDIA physical indices or GPU UUIDs")
    say(f"[plan] GPUs={ids or 'auto: all exposed devices'}, modes={modes}, selected={len(scenarios)}, original={sum(original.values())}")
    say(f"[plan] null={os.environ['NULL_PER_GPU']}/GPU; risk/ttt/reflection={os.environ['RISK_PER_GPU']}/GPU")
    say(f"[plan] plan_dt=0.5 sim_dt=solver_dt=0.25; CPU iterations={os.environ['ILQR_MAX_ITERATIONS']} "
        f"time_limit={os.environ['ILQR_MAX_SOLVE_TIME_S']} (0=disabled); root={root}")
    for e in excluded:
        say(f"[exclude] {e}")
    if command == "plan":
        return 0
    if command in {"report", "parallel-report"}:
        compare_fn = compare_parallel if command == "parallel-report" else compare
        return 0 if compare_fn(root, modes, scenarios, excluded, original) else 1
    check_runtime_executables()
    sim_check = subprocess.run([os.environ["SIM_PYTHON"], str(__file__), "sim-deps"],
                               env=simulator_env(), text=True, capture_output=True)
    if sim_check.returncode:
        raise RuntimeError(sim_check.stdout + sim_check.stderr)
    sim_metadata = json.loads(sim_check.stdout.strip().splitlines()[-1])
    os.environ["FFMPEG_BINARY"] = sim_metadata["ffmpeg"]
    say(f"[runtime] agent launcher=bash; ffmpeg={sim_metadata['ffmpeg']}")
    inventory = gpu_inventory()
    if ids is None:
        ids = [g["uuid"] for g in inventory]
    selected_gpus = []
    for gpu_id in ids:
        gpu = next((g for g in inventory if gpu_id in (g["id"], g["uuid"])), None)
        if gpu is None:
            raise ValueError(f"selected GPU {gpu_id} not visible in nvidia-smi")
        selected_gpus.append(gpu)
    if len(selected_gpus) != int(os.environ["EXPECT_GPUS"]):
        raise ValueError("GPU count differs from EXPECT_GPUS; set EXPECT_GPUS explicitly for a smaller test")
    if len({g["uuid"] for g in selected_gpus}) != len(selected_gpus):
        raise ValueError("GPU_IDS names the same physical GPU more than once")
    for mode in modes:
        slots = int(os.environ["NULL_PER_GPU"] if mode == "null" else os.environ["RISK_PER_GPU"])
        if slots < 1:
            raise ValueError("per-GPU concurrency must be positive")
        need = (14 * slots + 4 if mode == "null" else 40 * slots + 4) * 1024
        for gpu in selected_gpus:
            if command == "run" and gpu["free_mib"] < need:
                raise ValueError(f"GPU {gpu['id']} has {gpu['free_mib']} MiB free; mode {mode} requests ~{need} MiB")
    agent_check = subprocess.run([os.environ["WM_PYTHON"], str(__file__), "agent-deps"],
                                 text=True, capture_output=True)
    if agent_check.returncode:
        raise RuntimeError(agent_check.stdout + agent_check.stderr)
    say(agent_check.stdout.strip())
    agent_metadata = json.loads(agent_check.stdout.strip().splitlines()[-1])
    sim_python = os.environ["SIM_PYTHON"]
    for key in ("TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR"):
        if os.environ.get(key):
            Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    policy = os.environ["REBUILD_EXTENSIONS"]
    if policy not in {"auto", "never", "always"}:
        raise ValueError("REBUILD_EXTENSIONS must be auto, never or always")
    rebuilt = False
    probes = []
    runtime = root / "cuda_build/runtime.json"
    if runtime.is_file():
        cached = json.loads(runtime.read_text())
        if (cached.get("architectures") == sorted({g["cc"] for g in selected_gpus})
                and Path(cached["site"]).is_dir()):
            os.environ["SIM_OPERATOR_SITE"] = cached["site"]
    for gpu in selected_gpus:
        # Establish torch+driver compatibility before considering an extension rebuild.
        env = simulator_env(gpu)
        subprocess.run([sim_python, "-c", "import torch; assert torch.cuda.is_available(); "
                        "x=torch.ones(8,device='cuda'); torch.cuda.synchronize(); print(x.sum().item())"],
                       env=env, check=True)
        subprocess.run([os.environ["WM_PYTHON"], "-c", "import torch; assert torch.cuda.is_available(); "
                        "assert torch.cuda.is_bf16_supported(); x=torch.ones(8,device='cuda'); "
                        "torch.cuda.synchronize(); print(x.sum().item())"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"]), check=True)
        result = subprocess.run([sim_python, str(__file__), "probe"], env=env, text=True, capture_output=True)
        if (policy == "always" and not rebuilt) or result.returncode:
            say(result.stdout + result.stderr)
            if policy == "never" or rebuilt:
                raise RuntimeError(f"GPU {gpu['id']}: extension execution failed")
            site = rebuild_extensions(sim_python, selected_gpus, root / "cuda_build")
            os.environ["SIM_OPERATOR_SITE"] = str(site)
            env = simulator_env(gpu)
            rebuilt = True
            result = subprocess.run([sim_python, str(__file__), "probe"], env=env, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        say(f"[operators gpu={gpu['id']}] {result.stdout.strip()}")
        metadata = json.loads(result.stdout.strip().splitlines()[-1])
        if not metadata["np_string_compat"]:
            raise RuntimeError("np.string_ compatibility shim missing in simulator environment; retain zz_np_string_compat.pth")
        probes.append(metadata)
    if rebuilt:
        write_json(runtime, {"architectures": sorted({g["cc"] for g in selected_gpus}),
                             "site": os.environ["SIM_OPERATOR_SITE"]})
    if command == "check":
        say("[check] dependencies and real CUDA operator calls passed on every selected GPU")
        return 0

    if command == "run":
        cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name")), "unknown")
        write_json(root / "machine.json", {"cpu": cpu, "gpus": selected_gpus, "operator_probes": probes,
                                           "simulator_dependencies": sim_metadata,
                                           "thread_env": {k: os.environ[k] for k in
                                                          ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}})
        code_paths = [HERE / p for p in ("task8gpu_suite.py", "run_task8gpu_suite.sh",
                      "run_task8gpu_controller.py", "run_resampled_controller.py",
                      "rcp_hugsim_client.py", "rcp_hugsim_planner.py", "run_rcp_ad.sh",
                      "tuning_config.py", "tuning_generator.py", "tuning_agent.py")]
        code_paths += list((Path(os.environ["RCP_ARBWAM_ROOT"]) / "arbwam/stage2/planner").glob("*.py"))
        code_paths += list((Path(os.environ["RCP_ARBWAM_ROOT"]) / "arbwam/stage2/engine").glob("*.py"))
        code_paths += [Path(os.environ["WAJEPA_ROOT"]) / "close_loop/run_upstream_compat.py",
                       Path(os.environ["HUGSIM_ROOT"]) / "sim/ilqr/lqr.py",
                       Path(os.environ["HUGSIM_ROOT"]) / "sim/ilqr/lqr_solver.py"]
        code_paths.append(HERE / "protocol_resume.py")
        code_hash = hashlib.sha256(b"".join(p.read_bytes() for p in sorted(code_paths))).hexdigest()
        from protocol_resume import check_resume, simulator_identity
        status = 0
        for mode in modes:
            run_root = root / mode
            run_root.mkdir(exist_ok=True)
            src = source_config / ("risk_drive_jepa_dit_null_agent.yaml" if mode == "null"
                                   else "risk_drive_jepa_dit_ttt_agent.yaml")
            cfg = OmegaConf.load(src)
            cfg.dit_layers = int(os.environ["RCP_DIT_LAYERS"])
            if mode != "null":
                cfg.ttt.enable = bool(MODES[mode][0])
                cfg.online_adaptation.enable = bool(MODES[mode][1])
                cfg.online_adaptation.asynchronous = False
                cfg.online_adaptation.memory_path = None
                cfg.online_adaptation.output_dir = None
            apply_overrides(cfg, mode)
            normalized_tuning_cfg = OmegaConf.to_container(cfg, resolve=True)
            if mode != "null":
                normalized_tuning_cfg["gate_min_rise"] = 0.0
            config = run_root / "agent.yaml"
            # Keep ttt in its name: legacy client's mode-dependent watchdog uses it.
            if mode != "null":
                config = run_root / "agent_ttt.yaml"
            manifest = {"protocol": "task8gpu_v1", "mode": mode, "gradient_ttt": MODES[mode][0],
                        "reflection": MODES[mode][1], "memory_scope": "independent_episode",
                        "dit_layers": int(os.environ["RCP_DIT_LAYERS"]),
                        "tuning": tuning_settings(),
                        "tuning_overrides": json.loads(os.environ.get("RCP_TUNING_CONFIG_JSON", "{}")),
                        "pretrain": signature(os.environ["RCP_PRETRAIN_PT"]),
                        "plan_dt": 0.5, "sim_dt": 0.25, "solver_dt": 0.25,
                        "max_iterations": int(os.environ["ILQR_MAX_ITERATIONS"]),
                        "max_solve_time_s": float(os.environ["ILQR_MAX_SOLVE_TIME_S"]),
                        "seed": int(os.environ["RCP_EVAL_SEED"]), "code_sha256": code_hash,
                        "simulator_code_sha256": simulator_identity(os.environ["HUGSIM_ROOT"]),
                        "deployment_env": {k: os.environ.get(k, "") for k in
                                           ("DIT_DEPLOY_ETA", "DIT_SAMPLING_NOISE_FLOOR", "RCP_GATE_MIN_RISE")},
                        "checkpoint": signature(os.environ["WM_CHECKPOINT"]),
                        "config_sha256": hashlib.sha256(OmegaConf.to_yaml(cfg).encode()).hexdigest(),
                        "config_without_threshold_sha256": hashlib.sha256(json.dumps(
                            normalized_tuning_cfg, sort_keys=True).encode()).hexdigest(),
                        "scenario_sha256": hashlib.sha256("".join(s.dataset+s.name+s.text for s in scenarios).encode()).hexdigest(),
                        "kinematic": signature(kinematic, True), "excluded_invalid": excluded,
                        "hardware": {"cpu": cpu, "gpus": [{k: g[k] for k in ("id", "uuid", "name", "cc")} for g in selected_gpus]},
                        "runtime": {"agent": agent_metadata, "simulator": probes,
                                    "simulator_dependencies": sim_metadata},
                        "thread_env": {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
            if mode != "null":
                manifest.update(stage1=signature(os.environ["RCP_STAGE1_CKPT"]),
                                input_memory=signature(os.environ["RCP_SKILL_BANK_PATH"], True),
                                qwen_config=signature(Path(os.environ["ARBWAM_QWEN_PATH"]) / "config.json", True))
            mf = run_root / "evaluation_protocol.json"
            if mf.is_file():
                check_resume(mf, manifest, scenarios, trusted_result)
            if not mf.exists() and any(run_root.glob("*_ltf/*/eval.json")):
                raise ValueError("existing results lack this suite's protocol manifest")
            write_json(mf, manifest)
            OmegaConf.save(cfg, config)
            for s in scenarios:
                path = run_root / "scenarios" / s.dataset / s.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(s.text)
            for ds in datasets:
                base = {"realcar_path": str(data_root / "3DRealCar"), "model_base": str(data_root / "scenes" / ds),
                        "uniad_path": str(HERE / "run_rcp_ad.sh"), "vad_path": str(HERE / "run_rcp_ad.sh"),
                        "ltf_path": str(HERE / "run_rcp_ad.sh"), "output_dir": str(run_root / (ds+"_")),
                        "HD_map": {"path": os.environ["HD_MAP_PATH"], "version": os.environ["HD_MAP_VERSION"]}}
                OmegaConf.save(OmegaConf.create(base), run_root / f"{ds}_base.yaml")
            if not dispatch_scenarios(scenarios, mode, selected_gpus, run_root, config):
                status = 1
            agg = Path(os.environ["WAJEPA_ROOT"]) / "close_loop/aggregate_results.py"
            for ds in datasets:
                result = subprocess.run([os.environ["WM_PYTHON"], str(agg), "--dataset", ds,
                                         "--results-root", str(run_root / f"{ds}_ltf"),
                                         "--log-dir", str(run_root / f"{ds}_logs"),
                                         "--scenario-dir", str(run_root / "scenarios" / ds),
                                         "--config", str(config), "--checkpoint", os.environ["WM_CHECKPOINT"]])
                if result.returncode:
                    status = 1
            subprocess.run([os.environ["WM_PYTHON"], str(agg), "--combined", "--out-dir", str(run_root)])
            rows = collect_rows(run_root, scenarios)
            write_json(run_root / "max_t_audit.json", {"affected": {k: r for k, r in rows.items() if r["max_t"] is not None},
                                                       "reached_max_t": [k for k, r in rows.items() if r["reached_max_t"]]})
            if mode != "null" and signature(os.environ["RCP_SKILL_BANK_PATH"], True) != manifest["input_memory"]:
                raise RuntimeError("input memory changed during this run")
            compare(root, modes, scenarios, excluded, original)
        if not compare(root, modes, scenarios, excluded, original):
            status = 1
        return status


def interrupt(signum, frame):
    CANCELLED.set()
    with ACTIVE_LOCK:
        processes = list(ACTIVE.values())
    for process in processes:
        terminate_group(process)
    raise KeyboardInterrupt


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) == 2 else "help"
    if command == "probe":
        probe_gpu()
    elif command == "agent-deps":
        check_agent_dependencies()
    elif command == "sim-deps":
        check_simulator_dependencies()
    elif command in {"plan", "check", "run", "report", "parallel-report"}:
        signal.signal(signal.SIGINT, interrupt)
        signal.signal(signal.SIGTERM, interrupt)
        try:
            raise SystemExit(main(command))
        except KeyboardInterrupt:
            raise SystemExit(130)
    else:
        say("Usage: bash run_task8gpu_suite.sh [plan|check|run|report]\n"
            "MODES='null risk ttt reflection'.\n"
            "See README.md for setup, CUDA rebuilding and result interpretation.")
        raise SystemExit(0 if command in {"help", "-h", "--help"} else 2)
