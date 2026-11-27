# ADVersa-Plan

**Abductive Real-Crash Elicitation for Egocentric Safe Planning**

[📦 Model Zoo](https://modelscope.cn/models/wwwlileilei/ADVersaPlan/files) · [📊 Results](#results) · [🚗 Evaluation](#evaluation)

## Abstract

Learning defensive driving from synthetic failures can miss real-world crash causality, leading to ineffective reflection or excessive braking in benign situations. **ADVersa-Plan** grounds safety reflection in real crash evidence. It pairs accident causes, scene context, and prevention descriptions in a planning-guided Crash Memory, retrieves scene-compatible causal hypotheses, and injects imagined risks into the planner to elicit preventive responses. Abductive revision traces ineffective interventions back to their memory entries and refines the prevention advice. During inference, memory evolution and test-time adaptation continue across scenarios. Experiments on NAVSIM and HUGSIM demonstrate improved safe planning and interpretable links between crash causes and preventive actions.

This repository releases **inference code, checkpoints, and evaluation for NAVSIM v1/v2, NAVSIM Hard, and HUGSIM**. Offline training is not included; online reflection, TTT, and memory updates are supported.

**Contents:** [Method](#method) · [Qualitative Results](#qualitative-results) · [Results](#results) · [Model Zoo](#model-zoo) · [Installation](#installation) · [Data Preparation](#data-preparation) · [Evaluation](#evaluation) · [Repository Structure](#repository-structure)

## Method

![ADVersa-Plan framework, Figure 2 of the paper](media/method.png)

1. **Ground crash causality:** retrieve scene-compatible cause, context, and prevention entries from Crash Memory.
2. **Imagine and verify risk:** frozen CMVP predicts risk tokens for the DiT planner; grounding, risk gating, and trajectory verification govern their use.
3. **Reflect and adapt:** revise prevention advice from planning feedback and update a test-time adapter using accepted preventive trajectories.

The figure shows the complete paper framework, including offline optimization. The released scripts expose its inference paths:

| Mode | Inference behavior | Required project assets |
|---|---|---|
| **Null** | Direct planning with the learned null-risk condition | Planner checkpoint only |
| **Reflection** | Risk imagination/injection, reflection, TTT, and memory updates | Planner, CMVP, driving backbone, initial Crash Memory, annotations, and public Qwen3-VL-8B-Instruct |

## Qualitative Results

![Planning and causal interpretation examples, Figure 4 of the paper](media/qualitative.png)

**Top:** NAVSIM Hard trajectory comparisons with WA-JEPA and DriveVA. **Bottom:** HUGSIM examples connecting retrieved accident causes and prevention advice to safer plans. Click the image to inspect the original-resolution crop.

## Results

The following values are from **Tables 1–2 of the paper**. Metrics are reported on a 0–100 scale; higher is better. `1C` denotes one front camera.

### NAVSIM v2 — navtest

Selected comparisons from Table 1; the complete table is available below.

| Method | Sensors | NC | DAC | EP | TTC | HC | EC | EPDMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Drive-JEPA | 1C | 98.4 | 98.6 | 88.4 | 97.8 | 97.9 | 84.8 | 87.8 |
| CoWorld-VLA | 1C | 99.1 | 97.0 | 87.9 | 98.5 | 98.2 | 86.2 | 90.0 |
| Discrete-WAM | 1C | 98.5 | 98.2 | 90.5 | 97.9 | 98.3 | 78.1 | 90.4 |
| WA-JEPA | 4C | 99.4 | 98.2 | 87.8 | 98.9 | 98.3 | 88.1 | 91.7 |
| **ADVersa-Plan** | **1C** | **99.1** | **98.7** | **88.3** | **98.8** | **98.3** | **78.7** | **90.8** |

### NAVSIM Hard — two-stage evaluation

Selected comparisons from Table 2. `S.` is the stage score; **EPDMS combines S1 and S2**, rather than averaging all scenario rows.

| Method | Sensors | Stage | NC | DAC | EP | TTC | HC | EC | S. | EPDMS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DriveVA | 1C | S1 | 96.9 | 91.8 | 82.5 | 95.6 | 97.6 | 51.1 | 76.4 | 31.9 |
| DriveVA | 1C | S2 | 83.4 | 75.9 | 84.0 | 79.4 | 96.3 | 31.9 | 41.9 | — |
| SUV | 1C | S1 | 96.9 | 94.2 | 84.1 | 95.6 | 97.8 | 79.6 | 82.3 | 36.9 |
| SUV | 1C | S2 | 82.7 | 74.2 | 86.0 | 78.9 | 95.9 | 69.1 | 43.9 | — |
| WA-JEPA | 4C | S1 | 98.4 | 91.5 | 82.9 | 97.7 | 97.8 | 81.3 | 81.9 | 37.7 |
| WA-JEPA | 4C | S2 | 86.5 | 77.2 | 83.7 | 82.5 | 96.4 | 67.4 | 47.0 | — |
| **ADVersa-Plan** | **1C** | **S1** | **97.3** | **95.8** | **85.2** | **96.0** | **97.8** | **69.3** | **83.0** | **39.1** |
| **ADVersa-Plan** | **1C** | **S2** | **84.1** | **78.5** | **87.3** | **81.0** | **96.5** | **60.8** | **46.9** | — |

<details>
<summary>Full paper tables: NAVSIM v2 and NAVSIM Hard</summary>

![Table 1: complete NAVSIM v2 results](media/navsim_v2.png)

![Table 2: complete NAVSIM Hard results](media/navsim_hard.png)

</details>

<details>
<summary>Released online configuration and reproduction records</summary>

The released NAVSIM reflection profile uses a relaxed risk-rise gate (`GATE_MIN_RISE=-999`). Its recorded results are separate from the paper tables:

| Benchmark | EPDMS ×100 | Scenes | Changed trajectories | Retained TTT steps | New prevention entries |
|---|---:|---:|---:|---:|---:|
| NAVSIM v2 | 90.9673 | 12,146 | 6,249 | 2,510 | 555 |
| NAVSIM Hard | 40.8605 | 5,912 | 2,569 | 1,249 | 366 |

The historical v1 record is 91.8467 PDMS on 12,125/12,146 scenes, so it is not a full-split result. The released scripts require complete coverage. Preserve the initial memory, eight streams, observation order, and software configuration when reproducing online adaptation.

</details>

## Model Zoo

Download project assets from [wwwlileilei/ADVersaPlan on ModelScope](https://modelscope.cn/models/wwwlileilei/ADVersaPlan/files). GitHub stores code and asset-directory placeholders only.

| File | Role | Approx. size |
|---|---|---:|
| `weights/planner_r50.ckpt` | Shared planner for all four benchmarks | 1.24 GiB |
| `weights/cmvp.pt` | Frozen crash-memory/video model for reflection | 15.36 GiB |
| `weights/vjepa2_vitl_driving.pt` | Driving visual backbone for reflection | 1.13 GiB |
| `assets/assets.zip` | Initial memory, structured annotations, ego-risk trajectories | 25.3 MiB |

```bash
git clone https://github.com/670160532lileilei-wq/ADVersa_Plan.git
cd ADVersa_Plan
pip install modelscope==1.30.0
modelscope download --model wwwlileilei/ADVersaPlan --local_dir . --include 'weights/*' 'assets/assets.zip'
python tools/extract_assets.py
python tools/check_assets.py all --sha256
```

`extract_assets.py` handles the original ZIP's directory prefix and verifies every extracted asset. Null inference needs only the planner; use `python tools/check_assets.py null` to check that mode.

The renamed `planner_r50.ckpt` is byte-identical to the validated r27 release checkpoint. Filenames do not determine architecture or training rounds: launchers use `PLANNER_CKPT` if set, otherwise `weights/planner.ckpt`, otherwise the single `*.ckpt` in `weights/`. Set `PLANNER_CKPT` explicitly when multiple candidates exist.

## Installation

Linux, Python 3.12, PyTorch 2.8/CUDA 12.8, and a compatible NVIDIA driver:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Use the `scripts/` entrypoints to select the bundled devkit. NAVSIM defaults to **eight streams on eight 48 GB GPUs**; `GPU_IDS=0` runs those streams sequentially on one GPU. HUGSIM additionally needs the simulator environment below.

## Data Preparation

Prepare public data separately; no training split is required for evaluation.

| Resource | Download / preparation |
|---|---|
| NAVSIM v1/v2 and maps | [Official instructions](https://github.com/autonomousvision/navsim/blob/main/docs/install.md): test logs, sensor blobs, and nuPlan maps |
| NAVSIM Hard | [Official downloads](https://github.com/autonomousvision/navsim/tree/main/download): `download_navhard_two_stage`, plus the original test data |
| Qwen3-VL-8B-Instruct | [Official model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct): complete model/tokenizer files; reflection only |
| HUGSIM | [Simulator](https://github.com/hyzhou404/HUGSIM), [scene and vehicle assets](https://huggingface.co/datasets/XDimLab/HUGSIM), and nuScenes map cache |
| MM-AU | [Project](https://github.com/jeffreychou777/LOTVS-MM-AU), [videos](https://huggingface.co/datasets/JeffreyChou/MM-AU): CMVP source data; optional for inference |
| VGGT-Omega | [Project](https://github.com/facebookresearch/vggt-omega): source of released pose estimates; not an inference dependency |

```bash
export DATA_ROOT=/absolute/path/to/public_assets
export OPENSCENE_SRC="$DATA_ROOT/openscene-v1.1"
export HARD_ROOT="$DATA_ROOT/LLL_DATA/Navsim_Hard/navhard_two_stage"
export ARBWAM_QWEN_PATH="$DATA_ROOT/LLL_DATA/Qwen8b"
export GPU_IDS=0,1,2,3,4,5,6,7
pip install huggingface_hub==0.36.2
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir "$ARBWAM_QWEN_PATH"
```

```text
$DATA_ROOT/
├── openscene-v1.1/
│   ├── meta_datas/test/*.pkl
│   ├── sensor_blobs/test/
│   └── maps/{nuplan-maps-v1.0.json,<location>/<version>/map.gpkg}
├── LLL_DATA/
│   ├── Qwen8b/
│   ├── Navsim_Hard/navhard_two_stage/{synthetic_scene_pickles,sensor_blobs}/
│   └── MMAU/<type>/<video_id>/images/       # optional source video frames
├── arbwam_data/stage2/exp/
│   ├── metric_cache_navtest/
│   ├── metric_cache_navsim_v2_navtest/
│   └── metric_cache_navhard_official_cf5f869bbd26/
└── HugSim/
    ├── scenes/{nuscenes,kitti360,waymo,pandaset}/
    ├── 3DRealCar/
    └── nusc_map_cache/nusc_trainval/
```

Expose upstream `navsim_logs` as `meta_datas` if needed. Path overrides are illustrated in `configs/paths.example.sh`. Reflection runs offline, so download Qwen before evaluation; `configs/public_qwen_identity.json` records the expected public files.

## Evaluation

Build the matching metric caches once, or point `METRIC_CACHE` to an existing compatible cache:

```bash
bash scripts/v1_null.sh cache
bash scripts/v2_null.sh cache
bash scripts/hard_null.sh cache
```

| Benchmark | Null | Reflection + TTT + memory updates |
|---|---|---|
| NAVSIM v1 | `bash scripts/v1_null.sh full` | `bash scripts/v1_reflection.sh full` |
| NAVSIM v2 | `bash scripts/v2_null.sh full` | `bash scripts/v2_reflection.sh full` |
| NAVSIM Hard | `bash scripts/hard_null.sh full` | `bash scripts/hard_reflection.sh full` |
| HUGSIM | `bash scripts/hugsim_null.sh run` | `bash scripts/hugsim_reflection.sh run` |

Replace `full` with `check` for NAVSIM preflight. Full runs require 12,146 navtest scenes or all 5,912 Hard scenes (450 original + 5,462 synthetic). The default `--shards 8` preserves eight adaptation streams; changing shard count or scene order changes the experiment. Each invocation starts fresh output/state under `outputs/`; `--output /fresh/path` overrides the NAVSIM destination.

NAVSIM reflection defaults to `GATE_MIN_RISE=-999`, five diffusion steps, and enabled TTT/memory adaptation. Retrieval, policy checks, verification, and rollback still determine whether the final plan changes. Updates use planning proxies and observed context. Each stream starts from the 799-entry bank; updates are saved separately from distributed assets. Inspect `results.json`, `activity.json`, and per-stream logs for scores, actual risk injection, retained TTT updates, and memory creation/reuse. Reflection runs reject an entirely inactive risk/TTT/memory-creation path.

<details>
<summary>Relocating an existing NAVSIM metric cache</summary>

Keep v1 and v2 caches separate. If metadata contains stale absolute paths, create a new index:

```bash
python tools/reindex_cache.py /path/to/cache /path/to/new_index
METRIC_CACHE=/path/to/new_index bash scripts/hard_reflection.sh check
```

The launcher supplies the current map root to Hard scoring. `CACHE_WORKERS` controls cache-generation workers.

</details>

<details>
<summary>HUGSIM simulator installation and evaluation</summary>

Create its separate Python 3.12 environment and install a CUDA compiler toolkit for the native rendering operators:

```bash
python3.12 -m venv .venv_sim
.venv_sim/bin/pip install --no-deps -r hugsim/requirements-simulator.txt --extra-index-url https://download.pytorch.org/whl/cu128
.venv_sim/bin/pip install -e third_party/HUGSIM/sim
SIM_SITE=$(.venv_sim/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp hugsim/compat/_np_string_compat.py hugsim/compat/zz_np_string_compat.pth "$SIM_SITE/"
export SIM_PYTHON="$PWD/.venv_sim/bin/python"
export WM_PYTHON="$PWD/.venv/bin/python"
export EXPECT_GPUS=8
bash scripts/hugsim_reflection.sh plan
REBUILD_EXTENSIONS=1 bash scripts/hugsim_reflection.sh check
bash scripts/hugsim_reflection.sh run
```

The pinned simulator package set includes NumPy 2.x with an upstream nuscenes-devkit version declaring NumPy <2; retain `--no-deps` and the supplied compatibility shim. Native gsplat, simple-knn, and tiny-cuda-nn sources are bundled and built by `check`.

Each public scene directory needs `scene.pth` and `ground_param.pkl`; each `3DRealCar/<asset_id>/` needs `gs.pth` and `wlh.json`. NuScenes needs the trajdata map/scene cache at `$DATA_ROOT/HugSim/nusc_map_cache/nusc_trainval` (`HD_MAP_PATH` overrides the cache root).

HUGSIM uses the same planner with a separate simulator adapter. Its reflection profile is `threshold` / `base_greedy`, `RCP_GATE_MIN_RISE=3.2`, with settings in `configs/hugsim_reflection.json`; NAVSIM's `GATE_MIN_RISE` does not affect it. Adaptation resets per episode. `GPU_IDS=0 EXPECT_GPUS=1` selects one GPU; `SUITE_ROOT` selects the output directory. Resume requires the same protocol.

The released suite evaluates **435 of 436 definitions**: it explicitly excludes Waymo `scene-140045460035-hard-00.yaml` because upstream `start_velo=1R` is nonnumeric. This coverage differs from the paper's stated 436-scenario protocol. `plan` lists scenarios, `check` verifies dependencies/assets, and `report` summarizes saved results.

</details>

## Repository Structure

```text
ADVersa_Plan/
├── README.md
├── media/                       # figures and tables extracted from the paper
├── requirements.txt
├── configs/                     # paths, reflection settings, asset checksums
├── scripts/                     # eight benchmark/mode entrypoints
├── tools/                       # evaluation, download checks, extraction, upload
├── src/arbwam/                  # NAVSIM inference runtime
├── hugsim_runtime/arbwam/       # HUGSIM planner runtime
├── hugsim/                      # simulator client, controller, environment
├── third_party/                # pinned upstream dependencies and licenses
├── weights/
│   ├── planner_r50.ckpt
│   ├── cmvp.pt
│   └── vjepa2_vitl_driving.pt
└── assets/
    ├── crash_memory/risk_memory_r2.json
    ├── crash_annotations/{CAP-DATA,DADA2000}/*.json
    └── ego_risk_trajectories/
        ├── manifest.json
        ├── excluded.json
        └── <sid>/{camera_poses.txt,trajectory_tum.txt,intrinsic.txt}
```

The asset bundle contains **799 initial memory entries**, **6,652 structured accident annotations**, and **1,684 ego-collision trajectory sequences**. The trajectory subset requires valid geometry and explicit ego-collision annotations, with complete cause/prevention records. VGGT motion has unknown absolute scale; use median-step normalization. The original annotation corpus and initial bank also contain third-person accidents; the ego-only selection applies to the exported trajectories. Raw MM-AU frames are prepared separately at `$DATA_ROOT/LLL_DATA/MMAU/<type>/<video_id>/images/`.

Maintainers can run `python tools/upload_modelscope.py` to upload the existing ZIP and weights; it prompts privately for a token, retries failures, and verifies remote hashes. Use `--dry-run` to inspect the upload list.

## Acknowledgements

ADVersa-Plan builds on [NAVSIM](https://github.com/autonomousvision/navsim), Drive-JEPA, [V-JEPA 2](https://github.com/facebookresearch/vjepa2), [nuPlan](https://github.com/motional/nuplan-devkit), [HUGSIM](https://github.com/hyzhou404/HUGSIM), and WA-JEPA. HUGSIM uses [trajdata](https://github.com/NVlabs/trajdata) for scene and map access. We thank these projects and the authors of Qwen, MM-AU, and VGGT-Omega for their public resources. Original dependency licenses remain in the repository; follow each model and dataset's terms. A project-specific code/weight/data license has not yet been declared.
