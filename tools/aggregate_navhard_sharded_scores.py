#!/usr/bin/env python3
"""Aggregate official NAVSIM-v2.2 NavHard shard CSVs."""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml


SUMMARY_TOKENS = [
    "extended_pdm_score_stage_one",
    "extended_pdm_score_stage_two",
    "extended_pdm_score_combined",
]


def _expand_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matched = [Path(path) for path in glob.glob(pattern)]
        paths.extend(matched or [Path(pattern)])
    return [path for path in paths if path.exists() and path.suffix == ".csv"]


def _shard_from_path(path: Path) -> tuple[int, int]:
    matches = re.findall(r"shard_(\d+)_(\d+)", str(path))
    if not matches:
        raise ValueError(f"cannot infer shard id from path: {path}")
    shard, nshards = matches[-1]
    return int(shard), int(nshards)


def _split_mapping(
    split_dir: Path, shard: int, nshards: int
) -> tuple[int, list[str], list[str]]:
    path = split_dir / f"navhard_two_stage_shard_{shard}_{nshards}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"split config not found: {path}")

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    mapping = config.get("reactive_all_mapping") if isinstance(config, dict) else None
    if not isinstance(mapping, list) or not mapping:
        raise ValueError(f"no reactive_all_mapping entries found in {path}")
    if not all(isinstance(group, list) and len(group) == 3 for group in mapping):
        raise ValueError(f"invalid reactive_all_mapping group in {path}")

    original = [str(token) for group in mapping for token in group[:2]]
    pairs = [pair for group in mapping for pair in group[2]]
    if not all(isinstance(pair, list) and len(pair) == 2 for pair in pairs):
        raise ValueError(f"invalid reactive second-stage pair in {path}")
    synthetic = [str(token) for pair in pairs for token in pair]
    if len(set(original)) != len(original) or len(set(synthetic)) != len(synthetic):
        raise ValueError(f"duplicate mapping token in {path}")
    if set(original) & set(synthetic):
        raise ValueError(f"token reused across mapping stages in {path}")
    return len(mapping), original, synthetic


def _bool_value(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _summary_score_columns(rows: list[pd.Series]) -> list[str]:
    frame = pd.DataFrame(rows)
    columns: list[str] = []
    for column in frame.columns:
        if column.startswith("Unnamed") or column in {"token", "valid"}:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.notna().any():
            columns.append(column)
    return columns


def _weighted_nanmean(
    rows: list[pd.Series], weights: list[int], columns: list[str]
) -> pd.Series:
    frame = pd.DataFrame(rows)[columns].apply(pd.to_numeric, errors="coerce")
    weight = pd.Series(weights, index=frame.index, dtype=float)
    present = frame.notna()
    numerator = frame.mul(weight, axis=0).sum(axis=0, skipna=True, min_count=1)
    denominator = present.astype(float).mul(weight, axis=0).sum(axis=0)
    return numerator.divide(denominator.where(denominator > 0))


def _safe_read_csv(path) -> pd.DataFrame:
    """Read a NavSim score CSV without segfaulting on hex tokens.

    Some 16-char hex tokens (e.g. 79e5694685065280) are valid scientific
    notation.  pandas' C float parser overflows on them and SIGSEGVs the whole
    process with no traceback, so every column is read as text and the numeric
    ones are converted explicitly.
    """
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    # token is a hex string; valid/frame_type/log_name are non-numeric text.
    # Coercing valid ("True"/"False") with to_numeric would turn it into NaN,
    # which _bool_value then reads as False -> every scored row wrongly rejected.
    _non_numeric = {"token", "valid", "frame_type", "log_name"}
    for column in frame.columns:
        if column in _non_numeric:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def aggregate(
    paths: list[Path],
    split_dir: Path,
    nshards: int,
    mode: str,
    out_path: Path | None,
    allow_invalid_combined: bool,
) -> pd.DataFrame:
    if not paths:
        raise AssertionError("no CSV files matched")

    by_shard: dict[int, list[Path]] = {}
    for path in paths:
        shard, path_nshards = _shard_from_path(path)
        if path_nshards != nshards:
            raise AssertionError(
                f"{path} belongs to {path_nshards} shards, expected {nshards}"
            )
        by_shard.setdefault(shard, []).append(path)

    missing_shards = sorted(set(range(nshards)) - set(by_shard))
    if missing_shards:
        raise AssertionError(f"missing CSV for shards: {missing_shards}")
    selected_paths = {
        shard: max(shard_paths, key=lambda path: path.stat().st_mtime)
        for shard, shard_paths in by_shard.items()
    }

    summary_rows: dict[str, list[pd.Series]] = {token: [] for token in SUMMARY_TOKENS}
    summary_valid: dict[str, bool] = {token: True for token in SUMMARY_TOKENS}
    group_weights: list[int] = []
    mapped_frames: list[pd.DataFrame] = []
    total_groups = 0
    total_original = 0
    total_synthetic = 0
    total_data_rows = 0

    for shard in range(nshards):
        path = selected_paths[shard]
        frame = _safe_read_csv(path)
        frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed")]
        if "token" not in frame.columns or "valid" not in frame.columns:
            raise AssertionError(f"{path} has no token/valid column")

        groups, original, synthetic = _split_mapping(split_dir, shard, nshards)
        mapped_tokens = set(original) | set(synthetic)
        rows_by_token = {row["token"]: row for _, row in frame.iterrows()}
        missing_summary = [token for token in SUMMARY_TOKENS if token not in rows_by_token]
        if missing_summary:
            raise AssertionError(f"{path} missing official summary rows: {missing_summary}")

        data = frame[~frame["token"].isin(SUMMARY_TOKENS)].drop_duplicates("token")
        mapped_data = data[data["token"].isin(mapped_tokens)].copy()
        missing_mapping = sorted(mapped_tokens - set(mapped_data["token"]))
        if missing_mapping:
            raise AssertionError(
                f"{path} misses {len(missing_mapping)} official mapping tokens; "
                f"examples={missing_mapping[:5]}"
            )
        if not all(_bool_value(value) for value in data["valid"]):
            failed = data.loc[~data["valid"].map(_bool_value), "token"].tolist()
            raise AssertionError(f"{path} has invalid official token rows: {failed[:5]}")

        for token in SUMMARY_TOKENS:
            row = rows_by_token[token]
            summary_rows[token].append(row)
            summary_valid[token] = summary_valid[token] and _bool_value(row["valid"])

        group_weights.append(groups)
        mapped_frames.append(mapped_data)
        total_groups += groups
        total_original += len(original)
        total_synthetic += len(synthetic)
        total_data_rows += len(data)
        print(
            f"{path}: shard={shard}/{nshards} groups={groups} "
            f"original={len(original)} synthetic={len(synthetic)} data_rows={len(data)} "
            f"combined_valid={_bool_value(rows_by_token['extended_pdm_score_combined']['valid'])}"
        )

    if not summary_valid["extended_pdm_score_combined"] and not allow_invalid_combined:
        raise AssertionError(
            "at least one shard has extended_pdm_score_combined valid=False; "
            "the official EPDMS aggregation failed"
        )

    all_mapped = pd.concat(mapped_frames, ignore_index=True)
    duplicated = all_mapped[all_mapped.duplicated("token", keep=False)]
    if len(duplicated):
        examples = sorted(duplicated["token"].astype(str).unique())[:5]
        raise AssertionError(f"duplicate mapped rows across shards: {examples}")

    all_rows = [row for token in SUMMARY_TOKENS for row in summary_rows[token]]
    score_columns = _summary_score_columns(all_rows)
    final_scores = [
        _weighted_nanmean(summary_rows[token], group_weights, score_columns)
        for token in SUMMARY_TOKENS
    ]
    final = pd.DataFrame(final_scores)
    final.insert(0, "mode", mode)
    final.insert(1, "token", SUMMARY_TOKENS)
    final.insert(2, "valid", [summary_valid[token] for token in SUMMARY_TOKENS])
    final.insert(3, "n_groups", total_groups)
    final.insert(4, "n_original_mapping_tokens", total_original)
    final.insert(5, "n_synthetic_mapping_tokens", total_synthetic)
    final.insert(6, "n_data_rows", total_data_rows)

    if final["score"].isna().any():
        failed_tokens = final.loc[final["score"].isna(), "token"].tolist()
        raise AssertionError(f"official summary score is NaN for: {failed_tokens}")

    print(f"\n=== {mode} OFFICIAL NAVHARD GLOBAL ===")
    print(
        final[["mode", "token", "valid", "n_groups", "n_data_rows", "score"]]
        .round(6)
        .to_string(index=False)
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(out_path, index=False)
        print(f"\nwrote {out_path}")
    return final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="+", help="Official shard CSV paths")
    parser.add_argument("--mode", default="unknown")
    parser.add_argument("--nshards", type=int, required=True)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--out", default=None)
    parser.add_argument("--allow-invalid-combined", action="store_true")
    args = parser.parse_args()

    aggregate(
        paths=_expand_paths(args.csv),
        split_dir=Path(args.split_dir),
        nshards=args.nshards,
        mode=args.mode,
        out_path=Path(args.out) if args.out else None,
        allow_invalid_combined=args.allow_invalid_combined,
    )


if __name__ == "__main__":
    main()
