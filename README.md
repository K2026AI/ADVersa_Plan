# ADVersa-Plan

Inference code for **Abductive Real-Crash Elicitation for Egocentric Safe Planning**.

ADVersa-Plan grounds planning in real-crash evidence, imagines scene-conditioned risks with a frozen CMVP model, and adapts preventive planning through reflection, test-time training (TTT), and Crash Memory updates.

This release provides inference and evaluation on **NAVSIM v1, NAVSIM v2, NAVSIM Hard, and HUGSIM**. Offline training scripts and optimizer states are not included. Online TTT remains part of inference.

## Deployment modes

| Mode | Behavior | Required model assets |
|---|---|---|
| **Null** | Uses the planner's learned null-risk condition without reflection or online adaptation | Planner checkpoint only |
| **Reflection** | Enables risk imagination/injection, reflection, gradient TTT, and online prevention-memory updates | Planner, CMVP, driving backbone, initial Crash Memory, annotation corpus, and public Qwen3-VL-8B-Instruct |

Null does not load CMVP, Qwen, Crash Memory, or the accident annotation corpus. Both modes require the selected benchmark's public data and scoring dependencies. The complete planner checkpoint already contains its visual encoder; a separate planner pretraining checkpoint is unnecessary.

## Repository and model bundles

**GitHub contains code and directory placeholders only.** The `weights/` and `assets/` payloads are hosted separately in [wwwlileilei/ADVersaPlan on ModelScope](https://modelscope.cn/models/wwwlileilei/ADVersaPlan/files). Upload is performed separately by the maintainer; the following download commands require the bundle to be present. A code-only clone cannot perform inference until the required weights are restored.

Clone the code:

```bash
git clone https://github.com/670160532lileilei-wq/ADVersa_Plan.git
cd ADVersa_Plan
```

Download the bundle into the repository root and restore its assets:

```bash
pip install modelscope==1.30.0
modelscope download --model wwwlileilei/ADVersaPlan --local_dir . --include 'weights/*' 'assets/assets.zip'
python tools/extract_assets.py
```

The extractor checks all asset hashes and handles the server directory prefix inside the original ZIP. It restores the following layout:

```text
ADVersa_Plan/
├── README.md
├── requirements.txt
├── configs/
│   ├── paths.example.sh
│   ├── hugsim_reflection.json
│   ├── asset_checksums.json
│   └── public_qwen_identity.json
├── scripts/                    # eight benchmark/mode entrypoints
├── tools/                      # evaluation and asset preparation utilities
├── src/arbwam/                 # NAVSIM runtime
├── hugsim_runtime/arbwam/      # HUGSIM planner runtime
├── hugsim/                     # simulator client and controller
├── third_party/                # bundled, pinned runtime dependencies
├── weights/
│   ├── planner_r50.ckpt         # filename may change; see selection rules below
│   ├── cmvp.pt
│   └── vjepa2_vitl_driving.pt
└── assets/
    ├── crash_memory/risk_memory_r2.json
    ├── crash_annotations/
    │   ├── CAP-DATA/*.json
    │   └── DADA2000/*.json
    └── ego_risk_trajectories/
        ├── manifest.json
        ├── excluded.json
        └── <sid>/{camera_poses.txt,trajectory_tum.txt,intrinsic.txt}
```

Git does not store empty directories, so each placeholder contains a `.gitkeep` file. The `.gitignore` prevents downloaded weights and asset payloads from entering Git history.

The model bundle contains the validated 16-layer planner, CMVP, and the driving V-JEPA backbone. `planner_r50.ckpt` is the original r27 release checkpoint renamed by the maintainer; its SHA256 is unchanged. The filename does not select a model architecture or change inference behavior. Inference exports preserve the model tensors and omit offline optimizer/scheduler state. CMVP retains the language-model state present in its checkpoint and still requires the public Qwen repository for initialization, tokenizer, and generation head.

All NAVSIM and HUGSIM entrypoints and the asset checker use the same planner selection rules: an explicit `PLANNER_CKPT` takes precedence; otherwise use `weights/planner.ckpt` if present, or the single `*.ckpt` file in `weights/`. Multiple candidates require an explicit choice; version numbers are never used to pick a checkpoint. Any filename or external location can be selected with `export PLANNER_CKPT=/absolute/path/to/checkpoint.ckpt`. The checksum inventory uses `weights/planner.ckpt` as the logical planner entry and verifies the selected file's content.

Check the downloaded bundle before running:

```bash
python tools/check_assets.py null
python tools/check_assets.py reflection
python tools/check_assets.py all --sha256
```

The final command checks every model/asset file against the published checksum inventory; it reads approximately 19 GB. Pose files are supporting release data and are not needed for planner inference.

### Maintainer upload

From the repository root, upload the existing `assets/assets.zip` and all non-hidden files under `weights/`, preserving their relative paths and filenames:

```bash
pip install modelscope==1.30.0
python tools/upload_modelscope.py --dry-run
python tools/upload_modelscope.py
```

The script defaults to `wwwlileilei/ADVersaPlan` on the `master` branch. It prompts for the access token without displaying it, or reads `MODELSCOPE_API_TOKEN`; tokens are never embedded in this repository. The ModelScope SDK may cache login credentials locally. Files are uploaded individually with retries, and their remote sizes and SHA256 hashes are checked. Rerunning skips complete files with matching hashes; an interrupted individual file may need to upload again. The script uploads the original ZIP without modifying it and excludes `.gitkeep`. It does not upload source code or public Qwen/NAVSIM datasets.

## Planner environment

Use Linux and Python 3.12. The supported planner environment uses PyTorch 2.8.0/CUDA 12.8, torchvision 0.23.0, Transformers 4.57.1, and PEFT 0.17.1. Use a compatible NVIDIA driver; CUDA 12.8 or newer supports the Blackwell generation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The NAVSIM launchers default to **eight independent streams on eight 48 GB GPUs**, one process per GPU. Supplying fewer GPU IDs executes those eight streams in waves. HUGSIM additionally needs its simulator environment described below.

Launch through `scripts/`; each entrypoint selects the appropriate bundled devkit and sets its import paths. Do not combine NAVSIM v1 and v2 imports inside one Python process.

## Public datasets and Qwen

Download public assets from their official sources. They are not redistributed in the GitHub repository or the project-specific model bundle.

| Asset | Source | Preparation |
|---|---|---|
| NAVSIM v1/v2 and nuPlan maps | [NAVSIM installation](https://github.com/autonomousvision/navsim/blob/main/docs/install.md) | Download the test split and maps using `download_test` and `download_maps`. NAVSIM v1 upstream code is on the [v1.1 branch](https://github.com/autonomousvision/navsim/tree/v1.1); use the bundled scorer here. |
| NAVSIM Hard | [NAVSIM downloads](https://github.com/autonomousvision/navsim/tree/main/download) | Run `download_navhard_two_stage`; retain both original OpenScene test data and synthetic scenes. |
| Qwen | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Download the complete **VL Instruct** repository, including tokenizer/configuration and all model shards. |
| MM-AU | [Project](https://github.com/jeffreychou777/LOTVS-MM-AU), [dataset](https://huggingface.co/datasets/JeffreyChou/MM-AU) | Source of CMVP accident videos; raw videos are not required for inference. |
| HUGSIM | [Project](https://github.com/hyzhou404/HUGSIM), [scene and vehicle assets](https://huggingface.co/datasets/XDimLab/HUGSIM) | Prepare scenes, 3DRealCar assets, and the nuScenes map cache. |
| VGGT-Omega | [Project](https://github.com/facebookresearch/vggt-omega), [model](https://huggingface.co/facebook/VGGT-Omega) | Source of the supplied pose estimates; not an inference dependency. |

```bash
export DATA_ROOT=/absolute/path/to/public_assets
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$DATA_ROOT/LLL_DATA/Qwen8b"
```

`configs/public_qwen_identity.json` records the identity of the public Qwen files used by this release. The original local download did not retain a repository revision; the hashes identify the expected files.

Use the following public-data layout:

```text
$DATA_ROOT/
├── openscene-v1.1/
│   ├── meta_datas/test/*.pkl
│   ├── sensor_blobs/test/
│   └── maps/
│       ├── nuplan-maps-v1.0.json
│       └── <map-location>/<version>/map.gpkg
├── LLL_DATA/
│   ├── Qwen8b/
│   ├── Navsim_Hard/navhard_two_stage/
│   │   ├── synthetic_scene_pickles/
│   │   └── sensor_blobs/
│   └── MMAU/<type>/<video_id>/images/   # optional original video frames
├── arbwam_data/stage2/exp/
│   ├── metric_cache_navtest/
│   ├── metric_cache_navsim_v2_navtest/
│   └── metric_cache_navhard_official_cf5f869bbd26/
└── HugSim/
    ├── scenes/{nuscenes,kitti360,waymo,pandaset}/
    ├── 3DRealCar/
    └── nusc_map_cache/
```

Upstream NAVSIM names the metadata directory `navsim_logs`; expose it as `meta_datas` in your writable asset root if necessary. The scripts do not write into public dataset mounts. No training split is required.

You can configure paths with `configs/paths.example.sh` or export them directly:

```bash
export DATA_ROOT=/absolute/path/to/public_assets
export OPENSCENE_SRC="$DATA_ROOT/openscene-v1.1"
export HARD_ROOT="$DATA_ROOT/LLL_DATA/Navsim_Hard/navhard_two_stage"
export ARBWAM_QWEN_PATH="$DATA_ROOT/LLL_DATA/Qwen8b"
export GPU_IDS=0,1,2,3,4,5,6,7
```

`PLANNER_CKPT`, `STAGE1_CKPT`, `SKILL_BANK_PATH`, and `CRASH_ANNO_ROOT` optionally override the project-asset locations. By default they point to the restored repository folders. Inference uses local files with Hugging Face offline mode enabled; finish downloads first.

## NAVSIM evaluation

Generate metric caches using the matching devkit:

```bash
bash scripts/v1_null.sh cache
bash scripts/v2_null.sh cache
bash scripts/hard_null.sh cache
```

`CACHE_WORKERS=16` controls the default CPU worker count. `cache --dry-run` prints the resolved cache-generation configuration. Do not use a v1 cache with the v2 scorer. `METRIC_CACHE` overrides the default cache location for one invocation.

If a copied cache contains stale absolute paths, create a relocated metadata index without modifying the original cache:

```bash
python tools/reindex_cache.py /path/to/cache /path/to/new_index
METRIC_CACHE=/path/to/new_index bash scripts/hard_reflection.sh check
```

Each evaluation creates a writable map-link directory in its output folder. Hard's reactive scorer receives the current map root explicitly, avoiding stale map paths embedded in older caches.

### Eight entrypoints

| Benchmark | Null | Reflection + TTT + memory updates |
|---|---|---|
| NAVSIM v1 | `bash scripts/v1_null.sh full` | `bash scripts/v1_reflection.sh full` |
| NAVSIM v2 | `bash scripts/v2_null.sh full` | `bash scripts/v2_reflection.sh full` |
| NAVSIM Hard | `bash scripts/hard_null.sh full` | `bash scripts/hard_reflection.sh full` |
| HUGSIM | `bash scripts/hugsim_null.sh run` | `bash scripts/hugsim_reflection.sh run` |

For NAVSIM, `check` verifies data, maps, checkpoint prerequisites, and token/cache coverage before inference:

```bash
export GPU_IDS=0,1,2,3,4,5,6,7
export GATE_MIN_RISE=-999
bash scripts/v1_reflection.sh check
bash scripts/v1_reflection.sh full
bash scripts/v2_reflection.sh full
bash scripts/hard_reflection.sh full
```

Each invocation uses a fresh output directory. `--output /fresh/path` selects it explicitly. Full evaluation requires **12,146** scenes for each NAVSIM test split, and all **225 Hard mapping groups: 450 original + 5,462 synthetic = 5,912 scenes**. Missing, duplicate, invalid, or non-finite results are rejected. Hard uses the original two-stage aggregation; its final score is not the simple mean of all scene rows.

`--shards 8` is the full-run default. `GPU_IDS=0` runs the same eight streams sequentially on one GPU. V1 partitions sorted tokens round-robin, v2 partitions the ordered log list round-robin, and Hard partitions complete mapping groups round-robin. The scorers preserve their original within-stream ordering. Changing shard count or observation order changes online adaptation and defines a different experiment. Model seeds and `PYTHONHASHSEED=0` are fixed by the launchers.

### Reflection, TTT, and memory behavior

NAVSIM reflection defaults to `gate_min_rise=-999`, `ttt.enable=true`, `online_adaptation.enable=true`, synchronous reflection, five diffusion steps, and the 16-layer r27 planner. Deployment diffusion noise is disabled, and score-targeted token restrictions are unset.

Opening the risk-rise gate allows risk processing; retrieval eligibility, policy applicability, map/kinematic verification, and TTT rollback still govern the final decision. A rejected defensive candidate can correctly leave the null trajectory unchanged. Online updates use the original planning proxies and observed context, not official per-scene benchmark scores as learning targets.

Each stream starts from the original **799-entry** initial Crash Memory. Reflection creates prevention-only children while retaining crash causal/risk evidence, updates proxy outcomes, and quarantines repeatedly rejected children. Newly created entries can be retrieved again later in that stream. TTT adapts the planner-owned runtime adapter and rolls back failed updates; CMVP and Qwen remain frozen.

Mutable banks, feedback, and adapter snapshots are written to each stream's output directory. The distributed initial bank and checkpoints remain unchanged. NAVSIM evaluation starts fresh streams and does not silently resume a partially adapted run.

Outputs include `score_rows.csv`, `results.json`, `manifest.json`, `activity.json`, per-stream `gate.jsonl` and `ttt.jsonl`, memory publications, adapter snapshots, and saved final trajectories. `activity.json` reports actual risk forwards, changed trajectories, retained/rolled-back TTT steps, memory creation, and memory reuse. A full reflection run fails its activity check if risk injection, retained TTT updates, or new prevention-memory creation never occurs.

## HUGSIM setup and evaluation

HUGSIM uses its original adapter and the isolated runtime under `hugsim_runtime/arbwam`. Reflection selects `HugSimTuningAgent`; null selects `RiskDriveJEPADiTAgent`. Both use the same r27 planner checkpoint as NAVSIM. The HUGSIM adapter constructs observations from simulator images and ego state, so its runtime is kept separate from NAVSIM's map-dependent prevention agent.

The released HUGSIM reflection profile uses `RCP_INJECTION_POLICY=threshold`, `RCP_GENERATOR_PROFILE=base_greedy`, `RCP_GATE_MIN_RISE=3.2`, and the TTT/memory settings in `configs/hugsim_reflection.json`. `GATE_MIN_RISE` controls NAVSIM only; it does not change the HUGSIM threshold. HUGSIM adaptation resets per episode.

Download the public HUGSIM assets, preserving:

```text
$DATA_ROOT/HugSim/scenes/<dataset>/<scene>/scene.pth
$DATA_ROOT/HugSim/scenes/<dataset>/<scene>/ground_param.pkl
$DATA_ROOT/HugSim/3DRealCar/<asset_id>/gs.pth
$DATA_ROOT/HugSim/3DRealCar/<asset_id>/wlh.json
```

NuScenes scenarios requiring HD maps also need the upstream HUGSIM/trajdata map cache under `$DATA_ROOT/HugSim/nusc_map_cache/nusc_trainval`, including scene and agent metadata. Set `HD_MAP_PATH` and `HD_MAP_VERSION` to override it.

Create a separate Python 3.12 simulator environment:

```bash
python3.12 -m venv .venv_sim
.venv_sim/bin/pip install --no-deps -r hugsim/requirements-simulator.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv_sim/bin/pip install -e third_party/HUGSIM/sim
SIM_SITE=$(.venv_sim/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp hugsim/compat/_np_string_compat.py hugsim/compat/zz_np_string_compat.pth "$SIM_SITE/"
export SIM_PYTHON="$PWD/.venv_sim/bin/python"
export WM_PYTHON="$PWD/.venv/bin/python"
```

`hugsim/requirements-simulator.txt` is the archived complete index-package version set. `--no-deps` restores that set: its NumPy 2.5.4 exceeds nuscenes-devkit 1.2.0's declared NumPy `<2` requirement and uses the included original compatibility shim. The original trajdata 1.4.0 source is bundled under `third_party/trajdata` and selected by the launcher. Rebuilding a new environment with other versions changes the software environment.

Custom gsplat, simple-knn, and tiny-cuda-nn sources are bundled under `third_party/hugsim_extensions`. Install a CUDA compiler toolkit appropriate for your GPU; the launcher rebuilds the native operators during `check`. Compiled binaries are not distributed. The checks cover simulator imports, MoviePy/ffmpeg, data assets, planner/Qwen/CMVP compatibility, and native CUDA kernels.

```bash
export EXPECT_GPUS=8
bash scripts/hugsim_null.sh plan
bash scripts/hugsim_reflection.sh plan
REBUILD_EXTENSIONS=1 bash scripts/hugsim_reflection.sh check
bash scripts/hugsim_null.sh run
bash scripts/hugsim_reflection.sh run
```

`plan` prepares the scenario selection without loading GPU models or requiring scene-model downloads; project checkpoint prerequisites still apply. `check` and `run` require all selected public assets and the simulator environment. `GPU_IDS=0 EXPECT_GPUS=1` selects one GPU. Defaults are `NULL_PER_GPU=2` and `RISK_PER_GPU=1`. Simulator and planner processes are assigned the same physical GPU UUID.

`SUITE_ROOT` or `PARALLEL_ROOT` controls output location. Use a fresh directory for a changed protocol. `report` summarizes saved episodes; resuming an existing run requires matching code, configuration, and hardware characteristics. Private historical migration rules are not part of this release.

The bundled definitions contain **436 scenarios**: nuScenes 88, KITTI-360 113, Waymo 108, and PandaSet 127. One Waymo definition, `scene-140045460035-hard-00.yaml`, has nonnumeric `start_velo=1R`; the original protocol explicitly excludes it. The effective evaluable suite is **435**, and reports record the exclusion. The original simulator compatibility handling and controller timing are preserved: planning interval 0.5 s, simulator/solver step 0.25 s.

## Crash annotations and ego-risk trajectories

The separate asset bundle includes:

- **Initial Crash Memory:** `assets/crash_memory/risk_memory_r2.json`, 799 entries, preserving the initial bank used by this release rather than a final test-adapted bank.
- **Structured accident annotations:** 6,652 original JSON files, including scene description, fine-grained causal process, prevention description, summary, and target/intent information where present. CAP-DATA contributes 5,722 files and DADA2000 contributes 930.
- **Ego-risk trajectories:** 1,684 unique sequences with `camera_poses.txt`, `trajectory_tum.txt`, and `intrinsic.txt`. Their `manifest.json` links each sequence to its annotation and records geometry quality, accident type, and hashes.

Trajectory inclusion requires the original geometry `keep=True`, an actual accident flag, an explicit ego-car collision type, an ego target with the `collide` label, and both pose/trajectory files. All **1,684 trajectory–annotation pairs** have complete scene, cause, prevention, and summary text. This is a conservative annotation-based selection, not a claim of new manual video relabeling. VGGT translations have unknown absolute scale; use the original median-step normalization rather than treating raw translations as calibrated meters.

The complete annotation corpus and initial memory also include third-person accidents. Of the 6,652 source JSON files, 77 have incomplete original structure; they are preserved verbatim and are not among the 1,684 complete paired records. The initial bank has 4,629 unique evidence IDs, one without a parseable source annotation. Do not describe the entire memory or annotation corpus as ego-only. Filtering that initial bank further changes the evaluated system; the strict ego-only restriction applies to the exported trajectory subset.

Original CMVP video frames follow `LLL_DATA/MMAU/<type>/<video_id>/images/`. In the source workspace they are located under `/home/tione/workspace/lileilei_v/LLL_DATA/MMAU/`; public users should use their own `$DATA_ROOT/LLL_DATA/MMAU/`. Raw MM-AU videos and gaze assets come from the public dataset links above. Local paths retained inside original annotation metadata are provenance, not required runtime paths.

## Recorded benchmark results

The following source-run results identify this checkpoint/configuration:

| Benchmark | Score ×100 | Evaluated scenes | Changed trajectories | Retained TTT steps | New prevention children |
|---|---:|---:|---:|---:|---:|
| NAVSIM v1, partial source run | 91.8467 | 12,125 / 12,146 | 6,501 | 2,533 | 586 |
| NAVSIM v2 | 90.9673 | 12,146 | 6,249 | 2,510 | 555 |
| NAVSIM Hard | 40.8605 | 5,912 | 2,569 | 1,249 | 366 |

The historical v1 mount missed 21 scenes; its result is not a complete 91.9 benchmark score. The full evaluation entrypoints require complete coverage. HUGSIM's recorded reflection profile contains 7,560 risk injections, 3,153 TTT steps, and 285 memory applications across 435 episodes; these are mechanism counts, not a newly computed closed-loop score.

For adaptive reproduction, preserve the checkpoint, public Qwen files, initial bank, scorer, partition, observation order, and software settings. Replaying an arbitrary late-stream scene with fresh adaptation state need not reproduce its historical adapted trajectory.

## Attribution and licenses

The bundled runtime builds on [NAVSIM](https://github.com/autonomousvision/navsim), Drive-JEPA, [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [nuPlan](https://github.com/motional/nuplan-devkit), [HUGSIM](https://github.com/hyzhou404/HUGSIM), WA-JEPA, and [trajdata](https://github.com/NVlabs/trajdata). HUGSIM uses trajdata for scene/state loading and vector-map access; the supplied crash trajectories and Crash Memory are project assets with the provenance described above. Original third-party license and notice files remain with their sources. Native operator dependencies retain their own licenses. Third-party sources may contain upstream training interfaces; ADVersa-Plan offline training entrypoints are not provided.

Qwen, MM-AU, HUGSIM assets, and VGGT-Omega remain subject to their respective upstream terms. A project-specific code/weight/data license has not yet been declared; public repository visibility does not replace an explicit license grant.
