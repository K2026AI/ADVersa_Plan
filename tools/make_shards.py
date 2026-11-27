"""Generate sharded scene-filter configs for multi-machine parallel runs.

Slices the base filter's log_names round-robin into N shards and writes
<base>_shard_<i>_<n>.yaml next to the base yaml. Tokens list (if any) is kept
intact in every shard: filtering is AND(log in shard, token in list), so the
union over shards equals the full split with no overlap.

Usage:
  python arbwam/stage2/scripts/make_shards.py --base navtest --nshards 8
  python arbwam/stage2/scripts/make_shards.py --base navtrain --nshards 16
"""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

import os

FILTER_DIR = Path(os.environ.get("NAVSIM_FILTER_DIR", str(
    Path(os.environ.get("WS_ROOT", "/home/tione/workspace/lileilei_v")) /
    "JEPA/Drive-JEPA-master/navsim_v1/navsim/planning/script/config/common/train_test_split/scene_filter")))


class QuotedStringDumper(yaml.SafeDumper):
    pass


def _quoted_string(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style="'")


QuotedStringDumper.add_representer(str, _quoted_string)


def dump_yaml(data: object) -> str:
    return yaml.dump(data, Dumper=QuotedStringDumper, default_flow_style=False, sort_keys=False)


def partition_filters(base, tokens, token_logs, nshards):
    """Balanced, disjoint streams; cap the base ONCE before partitioning."""
    tokens = sorted(set(tokens))
    if nshards < 1 or len(tokens) < nshards:
        raise ValueError(f"need at least {nshards} evaluable scenes, got {len(tokens)}")
    result = []
    for shard in range(nshards):
        assigned = tokens[shard::nshards]
        result.append({**base, "tokens": assigned, "max_scenes": None,
                       "log_names": sorted({token_logs[token] for token in assigned})})
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base filter name, e.g. navtest")
    ap.add_argument("--nshards", type=int, required=True)
    ap.add_argument("--split", choices=("navtrain", "navtest"))
    ap.add_argument("--metric-cache")
    args = ap.parse_args()

    base = yaml.safe_load((FILTER_DIR / f"{args.base}.yaml").read_text())
    if args.split or args.metric_cache:
        if not (args.split and args.metric_cache):
            raise ValueError("--split and --metric-cache must be supplied together")
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
        from navsim.common.dataclasses import SensorConfig
        from navsim.common.dataloader import SceneLoader, MetricCacheLoader
        common = Path(os.environ["NAVSIM_COMMON_CONFIG"])
        with initialize_config_dir(config_dir=str(common / "train_test_split"), version_base=None):
            cfg = compose(config_name=args.split, overrides=[f"scene_filter={args.base}"])
        root = Path(os.environ["OPENSCENE_DATA_ROOT"])
        loader = SceneLoader(data_path=root / "navsim_logs" / cfg.data_split,
                             sensor_blobs_path=root / "sensor_blobs" / cfg.data_split,
                             scene_filter=instantiate(cfg.scene_filter),
                             sensor_config=SensorConfig.build_no_sensors())
        tokens = set(loader.tokens) & set(MetricCacheLoader(Path(args.metric_cache)).tokens)
        token_logs = {token: frames[0]["log_name"] for token, frames in loader.scene_frames_dicts.items()}
        partitions = partition_filters(base, tokens, token_logs, args.nshards)
        manifest = {"split": args.split, "scene_filter": args.base, "shards": args.nshards,
                    "expected": len(tokens), "partition": "sorted token round-robin",
                    "adaptation": "independent stream per shard", "streams": []}
        for i, cfg in enumerate(partitions):
            path = FILTER_DIR / f"{args.base}_shard_{i}_{args.nshards}.yaml"
            path.write_text(dump_yaml(cfg))
            manifest["streams"].append({"shard": i, "count": len(cfg["tokens"]),
                "tokens_sha256": hashlib.sha256(json.dumps(cfg["tokens"]).encode()).hexdigest()})
        (FILTER_DIR / f"{args.base}_shards_{args.nshards}.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps(manifest))
        return
    logs = base.get("log_names") or []
    if args.nshards < 1 or len(logs) < args.nshards:
        raise ValueError(f"{args.base}.yaml has too few log_names to shard")

    for i in range(args.nshards):
        cfg = dict(base)
        cfg["log_names"] = logs[i::args.nshards]
        out = FILTER_DIR / f"{args.base}_shard_{i}_{args.nshards}.yaml"
        out.write_text(dump_yaml(cfg))
        print(f"{out.name}: {len(cfg['log_names'])} logs")
    print(f"union check: {sum(len(logs[i::args.nshards]) for i in range(args.nshards))}"
          f" == {len(logs)} logs total")


if __name__ == "__main__":
    main()
