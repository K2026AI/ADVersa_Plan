import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from hydra.utils import instantiate
from navsim.common.dataloader import SceneLoader, MetricCacheLoader
from navsim.common.dataclasses import SensorConfig

from make_shards import dump_yaml, partition_filters


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('benchmark', choices=['v1', 'v2', 'hard'])
    parser.add_argument('profile', choices=['null', 'reflection'])
    parser.add_argument('action', choices=['full', 'check', 'cache'], nargs='?', default='full')
    parser.add_argument('--shards', type=int, default=int(os.environ.get('SHARDS', '8')))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['ADVERSA_ROOT'])
    kit = Path(os.environ['NAVSIM_DEVKIT_ROOT'])
    data = Path(os.environ['OPENSCENE_SRC'])
    hard = Path(os.environ['HARD_ROOT'])
    gpu_ids = os.environ['GPU_IDS'].split(',')
    if len(set(gpu_ids)) != len(gpu_ids) or any(not gpu.isdecimal() for gpu in gpu_ids):
        raise ValueError('GPU_IDS must contain distinct numeric device IDs')
    if args.shards < 1:
        raise ValueError('shards must be positive')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = (args.output or root / 'outputs' / f'{args.benchmark}_{args.profile}_{args.action}_{timestamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    config_root = out / 'config'
    filters_dir = config_root / 'train_test_split/scene_filter'
    filters_dir.mkdir(parents=True)
    maps = out / 'maps'
    maps.mkdir()
    (maps / '.maplocks').mkdir()
    for path in (data / 'maps').iterdir():
        if not path.name.startswith('.'):
            (maps / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    map_metadata = json.loads((maps / 'nuplan-maps-v1.0.json').read_text())
    for location in ['sg-one-north', 'us-ma-boston', 'us-nv-las-vegas-strip', 'us-pa-pittsburgh-hazelwood']:
        map_file = maps / location / map_metadata[location]['version'] / 'map.gpkg'
        with map_file.open('rb') as stream:
            if stream.read(16) != b'SQLite format 3\x00':
                raise ValueError(f'invalid map: {map_file}')
    os.environ.update(NUPLAN_MAPS_ROOT=str(maps), NUPLAN_MAP_VERSION='nuplan-maps-v1.0',
                      OPENSCENE_DATA_ROOT=str(data), NAVSIM_EXP_ROOT=str(out / 'scores'),
                      MPLCONFIGDIR=str(out / 'matplotlib'))
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_db
    get_maps_db(str(maps), 'nuplan-maps-v1.0')
    cache_names = {'v1': 'metric_cache_navtest', 'v2': 'metric_cache_navsim_v2_navtest',
                   'hard': 'metric_cache_navhard_official_cf5f869bbd26'}
    cache = Path(os.environ.get('METRIC_CACHE', str(Path(os.environ['DATA_ROOT']) / 'arbwam_data/stage2/exp' / cache_names[args.benchmark])))
    split_name = 'navhard_two_stage' if args.benchmark == 'hard' else 'navtest'
    common = kit / 'navsim/planning/script/config/common/train_test_split'
    base = yaml.safe_load((common / 'scene_filter' / f'{split_name}.yaml').read_text())
    split = yaml.safe_load((common / f'{split_name}.yaml').read_text())
    dataset_args = [f'navsim_log_path={data}/meta_datas/test']
    if args.benchmark == 'v1':
        dataset_args += [f'sensor_blobs_path={data}/sensor_blobs/test']
    else:
        dataset_args += [f'original_sensor_path={data}/sensor_blobs/test',
                         f'synthetic_sensor_path={hard}/sensor_blobs',
                         f'synthetic_scenes_path={hard}/synthetic_scene_pickles']
    if args.action == 'cache':
        cache_argument = f'cache.cache_path={cache}' if args.benchmark == 'v1' else f'metric_cache_path={cache}'
        cache_dataset_args = dataset_args[:1] if args.benchmark == 'v1' else dataset_args
        command = [sys.executable, str(kit / 'navsim/planning/script/run_metric_caching.py'),
                   f'train_test_split={split_name}', cache_argument,
                   'worker=single_machine_thread_pool',
                   f'worker.max_workers={os.environ.get("CACHE_WORKERS", "16")}',
                   'worker.use_process_pool=true', *cache_dataset_args]
        if args.dry_run:
            command += ['--cfg', 'job', '--resolve']
        write_json(out / 'command.json', command)
        subprocess.run(command, check=True, cwd=kit)
        return
    if args.dry_run:
        raise ValueError('--dry-run is supported for cache preparation; use check for evaluation preflight')
    if args.profile == 'reflection':
        for name in ['STAGE1_CKPT', 'SKILL_BANK_PATH']:
            if not Path(os.environ[name]).is_file():
                raise FileNotFoundError(os.environ[name])
        qwen = Path(os.environ['ARBWAM_QWEN_PATH'])
        index = json.loads((qwen / 'model.safetensors.index.json').read_text())
        for filename in set(index['weight_map'].values()):
            if not (qwen / filename).is_file():
                raise FileNotFoundError(qwen / filename)
    expected_all = set(base.get('tokens') or [])
    if args.benchmark != 'hard' and len(expected_all) != 12146:
        raise ValueError(f'official navtest filter must contain 12146 tokens, found {len(expected_all)}')
    expected_by_shard = []
    if args.benchmark == 'hard':
        groups = split['reactive_all_mapping']
        if len(groups) != 225 or len({token for group in groups for token in group[:2]}) != 450:
            raise ValueError('official Hard mapping must contain 225 groups and 450 original scenes')
        if len({token for group in groups for pair in group[2] for token in pair}) != 5462:
            raise ValueError('official Hard mapping must contain 5462 synthetic scenes')
        if args.shards > len(groups):
            raise ValueError('number of Hard groups must be at least the shard count')
        for shard in range(args.shards):
            assigned = groups[shard::args.shards]
            selected = copy.deepcopy(base)
            selected['tokens'] = [token for group in assigned for token in group[:2]]
            synthetic = [token for group in assigned for pair in group[2] for token in pair]
            selected['synthetic_scene_tokens'] = synthetic
            selected['reactive_synthetic_initial_tokens'] = synthetic
            name = f'navhard_two_stage_shard_{shard}_{args.shards}'
            shard_split = {'defaults': [{'scene_filter': name}], 'data_split': split['data_split'],
                           'reactive_all_mapping': assigned}
            (config_root / 'train_test_split' / f'{name}.yaml').write_text(dump_yaml(shard_split))
            (filters_dir / f'{name}.yaml').write_text(dump_yaml(selected))
            expected_by_shard.append(selected['tokens'] + synthetic)
    else:
        loader_args = {'data_path': data / 'meta_datas/test', 'scene_filter': instantiate(base),
                       'sensor_config': SensorConfig.build_no_sensors()}
        loader_args['sensor_blobs_path' if args.benchmark == 'v1' else 'original_sensor_path'] = data / 'sensor_blobs/test'
        loader = SceneLoader(**loader_args)
        actual_tokens = set(loader.tokens)
        if expected_all != actual_tokens:
            write_json(out / 'coverage_failure.json', {'expected': len(expected_all), 'actual': len(actual_tokens),
                       'missing': sorted(expected_all - actual_tokens), 'extra': sorted(actual_tokens - expected_all)})
            raise ValueError(f'incomplete dataset: expected {len(expected_all)}, found {len(actual_tokens)}; see {out}')
        token_logs = {token: frames[0]['log_name'] for token, frames in loader.scene_frames_dicts.items()}
        if args.benchmark == 'v1':
            tokens = sorted(actual_tokens)
            partitions = partition_filters(base, tokens, token_logs, args.shards)
        else:
            partitions = []
            for shard in range(args.shards):
                selected = copy.deepcopy(base)
                selected['log_names'] = base['log_names'][shard::args.shards]
                tokens = sorted(token for token in actual_tokens if token_logs[token] in selected['log_names'])
                selected['tokens'] = tokens
                partitions.append(selected)
        for shard, selected in enumerate(partitions):
            name = f'navtest_shard_{shard}_{args.shards}'
            (filters_dir / f'{name}.yaml').write_text(dump_yaml(selected))
            expected_by_shard.append(selected['tokens'])
    expected = {token for tokens in expected_by_shard for token in tokens}
    if len(expected) != sum(map(len, expected_by_shard)) or any(not tokens for tokens in expected_by_shard):
        raise ValueError('empty or overlapping shard')
    cache_loader = MetricCacheLoader(cache)
    missing = expected - set(cache_loader.tokens)
    if missing:
        raise ValueError(f'metric cache is missing {len(missing)} tokens: {sorted(missing)[:5]}')
    for token in expected:
        if not Path(cache_loader.metric_cache_paths[token]).is_file():
            raise FileNotFoundError(cache_loader.metric_cache_paths[token])
    manifest = {'benchmark': args.benchmark, 'profile': args.profile, 'action': args.action,
                'shards': args.shards, 'gpus': gpu_ids, 'expected_tokens': sorted(expected),
                'agent_source': os.environ['ARBWAM_EVAL_SRC'], 'python': sys.version,
                'input_sha256': {'planner': sha(os.environ['PLANNER_CKPT'])}}
    if args.profile == 'reflection':
        manifest['input_sha256']['memory'] = sha(os.environ['SKILL_BANK_PATH'])
        manifest['input_sha256']['cmvp'] = sha(os.environ['STAGE1_CKPT'])
    write_json(out / 'manifest.json', manifest)
    print(f'[prepared] {len(expected)} scenes, {args.shards} independent streams: {out}', flush=True)
    if args.action == 'check':
        return
    scorer = kit / 'navsim/planning/script' / ('run_pdm_score_one_stage.py' if args.benchmark == 'v2' else 'run_pdm_score.py')
    agent_name = 'risk_drive_jepa_dit_ttt_agent' if args.profile == 'reflection' else 'risk_drive_jepa_dit_null_agent'

    def run_shard(shard):
        folder = out / f'shard_{shard}_{args.shards}'
        folder.mkdir()
        name = f'{split_name}_shard_{shard}_{args.shards}'
        overrides = [f'train_test_split={name if args.benchmark == "hard" else split_name}',
                     f'hydra.searchpath=[file://{config_root},file://{os.environ["ARBWAM_EVAL_SRC"]}/arbwam/stage2/navsim_configs,pkg://navsim.planning.script.config.common]',
                     f'agent={agent_name}', f'agent.checkpoint_path={os.environ["PLANNER_CKPT"]}',
                     'agent.pretrain_pt_path=null', 'agent.dit_layers=16',
                     f'metric_cache_path={cache}', f'experiment_name=shard_{shard}_{args.shards}', *dataset_args]
        if args.benchmark != 'hard':
            overrides += [f'train_test_split/scene_filter={name}']
        if args.benchmark == 'v1':
            overrides += ['worker=single_machine_thread_pool', 'worker.max_workers=1', 'worker.use_process_pool=false']
        else:
            overrides += ['worker=sequential', f'++traffic_agents_policy.reactive.map_root_override={maps}']
        if args.profile == 'reflection':
            overrides += [f'agent.stage1_ckpt={os.environ["STAGE1_CKPT"]}',
                          f'agent.skill_bank_path={os.environ["SKILL_BANK_PATH"]}',
                          f'agent.gate_min_rise={os.environ.get("GATE_MIN_RISE", "-999")}',
                          'agent.ttt.enable=true', 'agent.online_adaptation.enable=true',
                          'agent.online_adaptation.asynchronous=false',
                          f'agent.online_adaptation.output_dir={folder}/memory',
                          f'agent.gate_log_path={folder}/gate.jsonl',
                          f'agent.ttt_log_path={folder}/ttt.jsonl',
                          f'agent.ttt_snapshot_dir={folder}/adapter']
        command = [sys.executable, str(root / 'tools/score_boot.py'), '--script', str(scorer),
                   '--profile', args.profile, '--audit-dir', str(folder / 'trajectories'), *overrides]
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu_ids[shard % len(gpu_ids)],
                       'TRAJECTORY_ROUNDS_DIR': str(folder / 'trajectory_rounds')}
        write_json(folder / 'command.json', command)
        print(f'[start] shard {shard}: {folder}/console.log', flush=True)
        with (folder / 'console.log').open('w') as stream:
            subprocess.run(command, env=environment, cwd=kit, stdout=stream, stderr=subprocess.STDOUT, check=True)
        candidates = list((out / 'scores').glob(f'**/shard_{shard}_{args.shards}/*/*.csv'))
        if len(candidates) != 1:
            raise ValueError(f'expected one score CSV, found {candidates}')
        frame = pd.read_csv(candidates[0], dtype=str)
        rows = frame[frame.token.isin(expected_by_shard[shard])]
        if set(rows.token) != set(expected_by_shard[shard]) or rows.token.duplicated().any():
            raise ValueError('score token coverage mismatch')
        if not rows.valid.str.lower().isin(['true', '1']).all():
            raise ValueError('official scorer produced invalid scenes')
        score = pd.to_numeric(rows.score, errors='raise')
        if not np.isfinite(score).all():
            raise ValueError('non-finite score')
        print(f'[done] shard {shard}: {len(rows)} valid scenes', flush=True)
        return candidates[0], rows

    results = []
    for start in range(0, args.shards, len(gpu_ids)):
        with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
            results.extend(pool.map(run_shard, range(start, min(start + len(gpu_ids), args.shards))))
    rows = pd.concat([result[1] for result in results], ignore_index=True)
    rows.to_csv(out / 'score_rows.csv', index=False)
    summary = {'benchmark': args.benchmark, 'profile': args.profile, 'samples': len(rows),
               'full_coverage': args.action == 'full', 'score': float(pd.to_numeric(rows.score).mean())}
    if args.benchmark == 'hard':
        from aggregate_navhard_sharded_scores import aggregate
        aggregated = aggregate([result[0] for result in results], config_root / 'train_test_split',
                               args.shards, args.profile, out / 'hard_summary.csv', False)
        summary['score'] = float(aggregated.loc[aggregated.token == 'extended_pdm_score_combined', 'score'].iloc[0])
    if args.profile == 'reflection':
        from diagnostics import summarize
        activity = summarize(out)
        write_json(out / 'activity.json', activity)
        summary['activity'] = activity
        if not activity['exact_token_coverage'] or activity['counts'].get('targeted_skips', 0):
            raise ValueError('reflection diagnostics must cover every evaluated token')
        if args.action == 'full' and not activity['all_required_mechanisms_active']:
            write_json(out / 'results.json', summary)
            raise ValueError('full run completed scoring but failed the mechanism activity check; see activity.json')
    write_json(out / 'results.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
