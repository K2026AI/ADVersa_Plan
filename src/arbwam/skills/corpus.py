"""Grounded accident-cause corpus loader (Accident-0 self-evolving pipeline).

Loads the enriched fine-grained annotations under LLL_DATA/accident_cause_anno
(CAP-DATA + DADA2000). ONLY records with a non-null `annotation` block are kept
— these carry the grounded structure the new risk-skill representations need:

    key_targets[*].{category, bbox, intentions}   (actor x behaviour x region)
    fine_grained_text.{scene_description, causal_process_description,
                       prevention_description, one_sentence_summary}
    basic_info.{scene, linear, weather, light, accident_type,
                short_cause_ground_truth}

Sequence id follows the manifest convention: sid = f"{meta.type}_{meta.video_id}"
(verified to hit manifest kept sids). This module is pure IO + normalisation —
no torch, no model — so it can be validated on the dev machine instantly and is
shared by all three RiskSkillBank implementations (instance / prototype / codebook).
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ANNO_ROOT = Path(os.environ.get("CRASH_ANNO_ROOT", "assets/crash_annotations"))
EGO_IDS = {"ego_vehicle", "ego-car", "ego", "ego_car"}
_BBOX_RE = re.compile(r"[-+]?\d*\.?\d+")


def parse_bbox(s: "str | None") -> "tuple[float, float, float, float] | None":
    """'<0.5296,0.6083,0.5852,0.6764>' -> (x0, y0, x1, y1); None if unparseable."""
    if not s:
        return None
    nums = _BBOX_RE.findall(s)
    if len(nums) < 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in nums[:4])
    return (x0, y0, x1, y1)


def bbox_center(b: "tuple | None") -> "tuple[float, float] | None":
    if b is None:
        return None
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))


@dataclass
class CorpusRecord:
    """One grounded accident annotation, normalised."""
    sid: str
    dataset: str                       # CAP-DATA | DADA2000
    file: str                          # source json path (str)
    # --- structured grounding ---
    key_targets: list                  # [{id, category, bbox, center, intentions}]
    primary_actor: str                 # dominant non-ego category (lower, singular-ish)
    primary_intention: str             # dominant non-ego intention
    intentions: list                   # all non-ego intentions (dedup, ordered)
    ego_intention: "str | None"
    # --- context ---
    scene: str; linear: str; weather: str; light: str
    accident_type: str
    short_cause: str
    # --- fine-grained text ---
    scene_desc: str
    causal: str
    prevention: str
    summary: str

    @property
    def context(self) -> dict:
        return {"scene": self.scene, "linear": self.linear,
                "weather": self.weather, "light": self.light}

    def actor_intention_key(self) -> "tuple[str, str, str]":
        return (self.primary_actor, self.primary_intention, self.scene or "any")


def _norm_actor(cat: str) -> str:
    c = (cat or "").strip().lower()
    return {"vehicles": "vehicle", "riders": "rider", "person": "pedestrian",
            "persons": "pedestrian", "people": "pedestrian"}.get(c, c or "road user")


def _normalise(anno: dict, meta: dict, path: Path) -> "CorpusRecord | None":
    bi = anno.get("basic_info", {}) or {}
    fg = anno.get("fine_grained_text", {}) or {}
    kts_raw = anno.get("key_targets", []) or []

    kts, intents = [], []
    ego_intention = None
    for kt in kts_raw:
        cid = str(kt.get("id", "")).lower()
        cat = _norm_actor(kt.get("category", ""))
        b = parse_bbox(kt.get("bbox"))
        its = [str(x).strip().lower() for x in (kt.get("intentions") or []) if x]
        entry = {"id": kt.get("id", ""), "category": cat, "bbox": b,
                 "center": bbox_center(b), "intentions": its}
        if cid in EGO_IDS:
            ego_intention = ego_intention or (its[0] if its else None)
            entry["ego"] = True
        else:
            entry["ego"] = False
            # 'collide' is the accident outcome, not the precursor behaviour;
            # keep it but prefer a non-collide intention as the primary signal.
            intents.extend(its)
        kts.append(entry)

    non_ego = [k for k in kts if not k["ego"]]
    actor_counts = Counter(k["category"] for k in non_ego if k["category"])
    primary_actor = actor_counts.most_common(1)[0][0] if actor_counts else "road user"
    non_collide = [i for i in intents if i != "collide"]
    intent_counts = Counter(non_collide or intents)
    primary_intention = intent_counts.most_common(1)[0][0] if intent_counts else "collide"

    rec = CorpusRecord(
        sid=f"{meta.get('type')}_{meta.get('video_id')}",
        dataset=str(meta.get("dataset", "")),
        file=str(path),
        key_targets=kts,
        primary_actor=primary_actor,
        primary_intention=primary_intention,
        intentions=list(dict.fromkeys(intents)),
        ego_intention=ego_intention,
        scene=str(bi.get("scene", "") or "").strip().lower(),
        linear=str(bi.get("linear", "") or "").strip().lower(),
        weather=str(bi.get("weather", "") or "").strip().lower(),
        light=str(bi.get("light", "") or "").strip().lower(),
        accident_type=str(bi.get("accident_type", "") or "").strip(),
        short_cause=str(bi.get("short_cause_ground_truth", "") or "").strip(),
        scene_desc=str(fg.get("scene_description", "") or "").strip(),
        causal=str(fg.get("causal_process_description", "") or "").strip(),
        prevention=str(fg.get("prevention_description", "") or "").strip(),
        summary=str(fg.get("one_sentence_summary", "") or "").strip(),
    )
    return rec


class AccidentCorpus:
    """Loaded set of grounded (non-null) accident records + fast indices."""

    def __init__(self, records: list):
        self.records = records
        self.by_sid = {r.sid: r for r in records}
        self.by_actor_intention = defaultdict(list)
        self.by_actor = defaultdict(list)
        self.by_intention = defaultdict(list)
        for r in records:
            self.by_actor_intention[(r.primary_actor, r.primary_intention)].append(r)
            self.by_actor[r.primary_actor].append(r)
            for it in (r.intentions or [r.primary_intention]):
                self.by_intention[it].append(r)

    def __len__(self) -> int:
        return len(self.records)

    @classmethod
    def load(cls, anno_root: "str | Path" = DEFAULT_ANNO_ROOT,
             keep_sids: "set | None" = None, verbose: bool = False) -> "AccidentCorpus":
        """Load all non-null annotations; optionally restrict to keep_sids
        (e.g. manifest kept sequences) so the corpus aligns with training data."""
        root = Path(anno_root or DEFAULT_ANNO_ROOT)
        records, n_files, n_null, n_dropped = [], 0, 0, 0
        for f in sorted(root.glob("*/*.json")):
            n_files += 1
            try:
                d = json.loads(f.read_text())
            except (json.JSONDecodeError, OSError):
                n_dropped += 1
                continue
            if d.get("annotation") is None:
                n_null += 1
                continue
            rec = _normalise(d["annotation"], d.get("meta", {}), f)
            if rec is None or rec.sid.startswith("None"):
                n_dropped += 1
                continue
            if keep_sids is not None and rec.sid not in keep_sids:
                continue
            records.append(rec)
        if verbose:
            print(f"[corpus] {n_files} files: {len(records)} kept, "
                  f"{n_null} null, {n_dropped} dropped"
                  + (f", filtered to {len(keep_sids)} keep_sids" if keep_sids else ""))
        return cls(records)

    # ----------------------------------------------------------- vocab helpers
    def actor_vocab(self) -> list:
        return sorted({r.primary_actor for r in self.records})

    def intention_vocab(self) -> list:
        c = Counter(it for r in self.records for it in (r.intentions or []))
        return [k for k, _ in c.most_common()]

    def actor_intention_vocab(self, min_count: int = 1) -> list:
        c = Counter((r.primary_actor, r.primary_intention) for r in self.records)
        return [k for k, n in c.most_common() if n >= min_count]

    def stats(self) -> dict:
        return {"n_records": len(self.records),
                "n_actors": len(self.actor_vocab()),
                "n_intentions": len(self.intention_vocab()),
                "n_actor_intention": len(self.actor_intention_vocab()),
                "datasets": dict(Counter(r.dataset for r in self.records))}

    # ----------------------------------------------------- deterministic prior
    def fallback_propose(self, state: "dict | None" = None) -> "tuple[str, str]":
        """Ego-state-conditioned (actor, intention) guess used when no visual
        abductor (Qwen) is available, including offline builds.

        Mirrors card_selector.rule_fallback's intent but returns a grounded
        (actor, intention) drawn from the corpus's own frequent pairs, so it is
        always a valid key into every bank."""
        state = state or {}
        speed = float(state.get("speed_mps", 0.0))
        cmd = str(state.get("driving_command", "unknown"))
        pairs = self.actor_intention_vocab()          # frequency-ordered
        if not pairs:
            return ("vehicle", "move straight")
        if cmd in ("left", "right"):
            want = {"turn left", "turn right", "cross", "cut in"}
        elif speed > 12.0:
            want = {"move straight", "lose control", "overtake", "decelerate"}
        elif speed < 2.0:
            want = {"cross", "reverse", "stop", "park"}
        else:
            want = {"decelerate", "change to left lane", "change to right lane", "cut in"}
        for actor, intention in pairs:
            if intention in want:
                return (actor, intention)
        return pairs[0]



def load_keep_sids(manifest: "str | Path" = "arbwam_data/manifest.parquet") -> set:
    """Sids kept by the Stage-1 manifest (for aligning corpus to training data)."""
    import pandas as pd
    df = pd.read_parquet(manifest)
    return set(df[df.keep].sid) if "keep" in df.columns else set(df.sid)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--anno-root", dest="anno_root", default=str(DEFAULT_ANNO_ROOT))
    ap.add_argument("--manifest", default="arbwam_data/manifest.parquet")
    ap.add_argument("--align-manifest", action="store_true")
    args = ap.parse_args()
    keep = load_keep_sids(args.manifest) if args.align_manifest else None
    corpus = AccidentCorpus.load(args.anno_root, keep_sids=keep, verbose=True)
    print(json.dumps(corpus.stats(), indent=2))
    print("top actor x intention:")
    for k in corpus.actor_intention_vocab(min_count=20)[:20]:
        print(f"  {len(corpus.by_actor_intention[k]):5d}  {k[0]:12s} / {k[1]}")
