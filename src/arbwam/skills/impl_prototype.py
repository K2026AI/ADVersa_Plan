"""Implementation B — mined prototype bank (`provider="prototype"`).

The 6653 records are clustered into ~40 prototypes keyed by (actor, intention).
Each prototype carries an aggregated grounded description (region prior, canonical
causal + prevention text, context stats) and its own lineage. This is the easiest
form to train and tune: a small, stable, human-readable population.

Abduction picks the prototype for the observation's (actor, intention). The
canonical text can be distilled once by Qwen (reusing build_skill_bank's QwenText),
or built deterministically from the members' fields for a fast offline bank.

Agent3 edits a prototype's text or derives a sub-prototype when a coarse key
splits into distinguishable failure modes; version+1 each time.
"""

from __future__ import annotations

import copy
import hashlib
from itertools import zip_longest
from collections import Counter, defaultdict
from pathlib import Path

from arbwam.skills.base import (
    Cond, Grounded, RiskSkill, RiskSkillBank, SkillSpec, update_spec_statistics,
)
from arbwam.skills.corpus import AccidentCorpus


def _agg_region(records) -> "tuple | None":
    cs = [kt["center"] for r in records for kt in r.key_targets
          if not kt.get("ego") and kt.get("center")]
    if not cs:
        return None
    return (sum(c[0] for c in cs) / len(cs), sum(c[1] for c in cs) / len(cs))


def _pick_text(records, field: str) -> str:
    """Representative text = the longest non-empty field among members (proxy
    for the most complete description); replaced by Qwen distillation when run."""
    cand = [getattr(r, field) for r in records if getattr(r, field)]
    return max(cand, key=len) if cand else ""


def build_condition(proto: dict) -> str:
    """Compose the condition string a prototype contributes to the planner.

    Single source of truth for "what text does Stage-1 actually read", so an
    Agent3 mutation can never land in a field the planner ignores:

      1. a distilled ``canonical`` wins outright — it is self-contained;
      2. otherwise ``causal`` + ``prevention`` are composed, because those are
         the two fields both the offline ``Reflector`` and the online
         ``OnlineBankAdaptor`` rewrite;
      3. otherwise fall back to the deterministic grounded rendering.

    Returns "" only when the prototype carries no text at all.
    """
    canonical = (proto.get("canonical") or "").strip()
    if canonical:
        return canonical
    causal = (proto.get("causal") or "").strip()
    prevention = ""  # Prevention is a separate defense-agent input, not risk conditioning.
    parts = [causal]
    if prevention and prevention not in causal:
        parts.append(f"Prevention: {prevention}")
    composed = " ".join(p for p in parts if p).strip()
    if composed:
        return composed
    return Grounded(
        actor=proto.get("actor", ""), intention=proto.get("intention", ""),
        region=tuple(proto["region"]) if proto.get("region") else None,
        causal=causal, prevention=prevention,
        context=proto.get("context", {}),
    ).to_text()


class PrototypeSkill(RiskSkill):
    def __init__(self, proto: dict):
        self.p = proto
        self.id = proto["id"]
        self.lineage = proto.get("lineage") or {"parent": "corpus", "version": 0,
                                                 "fitness_log": []}
        self.set_skill_spec(
            proto.get("skill_spec"),
            legacy={
                "actor": self.p.get("actor", ""),
                "intention": self.p.get("intention", ""),
                "region": self.p.get("region"),
                "context": self.p.get("context", {}),
                "causal": self.p.get("causal", ""),
                "prevention": self.p.get("prevention", ""),
                "risk_evolution": self.p.get("canonical", ""),
            },
        )
        self.p["skill_spec"] = self.skill_spec.to_dict()

    def ground(self, scene=None) -> Grounded:
        return Grounded(
            actor=self.p["actor"], intention=self.p["intention"],
            region=tuple(self.p["region"]) if self.p.get("region") else None,
            causal=self.p.get("causal", ""), prevention=self.p.get("prevention", ""),
            context=self.p.get("context", {}))

    def to_condition(self, scene=None) -> Cond:
        return Cond(text=self.condition_text())

    def condition_text(self) -> str:
        """The ONE string the planner's SkillAgent actually receives.

        ``canonical`` alone used to be the whole story, but Agent3 also reflects
        on ``causal``/``prevention`` — and writing only those made every
        reflection invisible to the planner.  A non-empty ``canonical`` still
        wins outright (it is a distilled, self-contained description); when it
        is empty we compose causal + prevention so the reflected fields reach
        the planner.  ``build_condition`` is the single place that decides this,
        and every mutation path must go through it.
        """
        return build_condition(self.p)

    def describe(self) -> dict:
        return {"id": self.id, "provider": "prototype", **self.p}


class PrototypeBank(RiskSkillBank):
    provider = "prototype"

    def __init__(self, prototypes: list, abductor=None, version=0, metadata=None):
        self.prototypes = prototypes
        self.abductor = abductor
        self.version = int(version)
        self.metadata = metadata or {}
        for proto in self.prototypes:
            if not proto.get("skill_spec"):
                proto["skill_spec"] = SkillSpec.from_legacy(
                    actor=proto.get("actor", ""),
                    intention=proto.get("intention", ""),
                    region=proto.get("region"),
                    context=proto.get("context", {}),
                    causal=proto.get("causal", ""),
                    prevention=proto.get("prevention", ""),
                    risk_evolution=proto.get("canonical", ""),
                ).to_dict()
        self._by_key = {}
        self._by_actor = {}
        for p in prototypes:
            self._by_key.setdefault((p["actor"], p["intention"]), []).append(p)
            self._by_actor.setdefault(p["actor"], []).append(p)

    # ------------------------------------------------------------------- build
    @classmethod
    def from_corpus(cls, corpus: AccidentCorpus, min_count: int = 20,
                    llm=None, abductor=None, multi_granular=False,
                    fine_min_count=1, max_prototypes=768) -> "PrototypeBank":
        """Mine ~40 prototypes: every (actor, intention) with >= min_count members.
        If llm (QwenText) given, distill canonical text; else use longest member."""
        keys = corpus.actor_intention_vocab(min_count=min_count)
        if max_prototypes < len(keys) or fine_min_count < 1:
            raise ValueError("capacity must preserve all coarse roots; fine_min_count must be positive")
        protos = []
        for i, (actor, intention) in enumerate(keys):
            members = corpus.by_actor_intention[(actor, intention)]
            ctx_scene = Counter(r.scene for r in members if r.scene).most_common(1)
            proto = {
                "id": f"proto:{i:02d}", "actor": actor, "intention": intention,
                "n_members": len(members),
                "region": list(_agg_region(members)) if _agg_region(members) else None,
                "causal": _pick_text(members, "causal"),
                "prevention": _pick_text(members, "prevention"),
                "canonical": "",
                "context": {"scene": ctx_scene[0][0] if ctx_scene else ""},
                "lineage": {"parent": "corpus", "version": 0, "fitness_log": []},
                "granularity": "coarse", "evidence_count": len(members),
                "evidence_sids": sorted({r.sid for r in members}),
            }
            proto["skill_spec"] = SkillSpec.from_legacy(
                actor=actor, intention=intention, region=proto["region"],
                context=proto["context"], causal=proto["causal"],
                prevention=proto["prevention"],
            ).to_dict()
            if llm is not None:
                proto["canonical"] = _distill(llm, members, actor, intention)
                proto["skill_spec"]["procedure"] = [proto["canonical"]]
            protos.append(proto)
        if multi_granular:
            groups = defaultdict(list)
            for rec in corpus.records:
                groups[(rec.primary_actor, rec.primary_intention,
                        record_region(rec), rec.scene, rec.linear,
                        rec.weather, rec.light, rec.short_cause)].append(rec)
            parents = {(p["actor"], p["intention"]): p["id"] for p in protos}
            buckets = defaultdict(list)
            for key, members in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
                if len(members) >= fine_min_count and key[0] and key[1]:
                    buckets[key[:2]].append((key, members))
            # Allocate capacity across causal families before adding more modes
            # of the dominant actor. Every entry still has real source records.
            ordered = [item for layer in zip_longest(*(buckets[k] for k in sorted(buckets)))
                       for item in layer if item is not None]
            for key, members in ordered:
                if len(members) < fine_min_count or len(protos) >= max_prototypes:
                    continue
                actor, intention, region, scene, topology, weather, light, precursor = key
                # A group whose records carry no causal text at all cannot be
                # distilled and has no grounded evidence to reason from; keeping
                # it would emit an ungrounded memory entry. Its coarse root still
                # covers the same (actor, intention).
                if not any(m.causal for m in members):
                    continue
                uid = hashlib.sha256(repr(key).encode()).hexdigest()[:12]
                proto = {
                    "id": f"risk:{uid}", "actor": actor, "intention": intention,
                    "n_members": len(members), "evidence_count": len(members),
                    "evidence_sids": sorted({r.sid for r in members}),
                    "region": list(_agg_region(members)) if _agg_region(members) else None,
                    "region_label": region, "granularity": "fine",
                    "context": {"scene": scene, "linear": topology,
                                "weather": weather, "light": light},
                    "road_topology": topology, "behavior_precursor": precursor,
                    "causal_phase": "precursor_to_conflict",
                    "causal": _pick_text(members, "causal"),
                    "prevention": _pick_text(members, "prevention"), "canonical": "",
                    "lineage": {"parent": parents.get((actor, intention), "corpus"),
                                "version": 0, "fitness_log": []},
                }
                if llm is not None:
                    proto["canonical"] = _distill(llm, members, actor, intention)
                protos.append(proto)
        return cls(protos, abductor=abductor, metadata={
            "name": "risk memory", "multi_granular": multi_granular,
            "corpus_records": len(corpus), "evidence_source": "real_crash_annotations",
            "distilled": llm is not None,
            "qwen_path": str(getattr(llm, "path", "")),
        })

    def _resolve(self, actor: str, intention: str, **query) -> dict:
        if not self.prototypes:
            raise KeyError("risk memory is empty")
        if (actor, intention) in self._by_key:
            candidates = [p for p in self._by_key[(actor, intention)]
                          if not p.get("quarantined") and self._specificity(p, query) >= 0]
            if not candidates:
                raise KeyError(f"no causally compatible risk memory: {actor}/{intention}")
            return max(candidates, key=lambda p: (self._specificity(p, query), self._priority(p)))
        raise KeyError(f"no risk memory for actor/intention: {actor}/{intention}")

    @staticmethod
    def _specificity(proto, query):
        score = 0
        region = query.get("region")
        if isinstance(region, (tuple, list)):
            region = region_label(region)
        expected = proto.get("region_label")
        if expected and not region and proto.get("granularity") == "fine":
            return -1
        if expected and region:
            if expected != region:
                return -1
            score += 1
        context = query.get("context") or {}
        if proto.get("granularity") == "fine":
            # A specific memory must not supply facts missing from observation.
            # Coarse grounded roots remain the fallback for uncertain scenes.
            required = (proto.get("context") or {})
            if any(value and not context.get(field) for field, value in required.items()):
                return -1
            if proto.get("behavior_precursor") and not query.get("behavior_precursor"):
                return -1
        for field in ("scene", "linear", "weather", "light"):
            value = context.get(field)
            stored = (proto.get("context") or {}).get(field)
            if value and stored and proto.get("granularity") == "fine":
                if str(value).lower() != str(stored).lower():
                    return -1
                score += 1
        for field in ("causal_phase", "behavior_precursor", "road_topology"):
            if query.get(field) and proto.get(field):
                if query[field] != proto[field]:
                    return -1
                score += 1
        return score

    @staticmethod
    def _priority(proto: dict) -> tuple:
        """Prefer tested helpful memories, while deterministically exploring a
        newly-derived child once before returning to an established parent."""
        stat = (proto.get("skill_spec") or {}).get("statistics", {})
        succ = int(stat.get("success_count", 0))
        fail = int(stat.get("failure_count", 0))
        use = max(int(stat.get("use_count", 0)), 1)
        outcomes = succ + fail
        quality = (
            float(stat.get("metric_sums", {}).get("pdms_delta", 0.0))
            + float(stat.get("metric_sums", {}).get("epdms_delta", 0.0))
        ) / use
        version = int((proto.get("lineage") or {}).get("version", 0))
        derived = int(bool(proto.get("derived_from")))
        if outcomes == 0:
            return (2.0 + 0.1 * derived, version, int(proto.get("n_members", 0)))
        return (quality + succ / outcomes, version, int(proto.get("n_members", 0)))

    def _reindex(self) -> None:
        self._by_key = {}
        self._by_actor = {}
        for proto in self.prototypes:
            self._by_key.setdefault((proto["actor"], proto["intention"]), []).append(proto)
            self._by_actor.setdefault(proto["actor"], []).append(proto)

    @staticmethod
    def hypothesis_fingerprint(proto):
        text = " ".join((build_condition(proto) + "\n" + proto.get("prevention", "")).lower().split())
        return hashlib.sha256(text.encode()).hexdigest()

    # ------------------------------------------------------- Agent1: abduce
    def abduce(self, scene_feats, state) -> PrototypeSkill:
        if self.abductor is not None:
            proposal = self.abductor(scene_feats, state)
        else:
            proposal = AccidentCorpusProxy().propose(state, self.prototypes)
        return self.skill_for(proposal[0], proposal[1])

    def skill_for(self, actor: str, intention: str, **kw) -> PrototypeSkill:
        return PrototypeSkill(self._resolve(actor, intention, **kw))

    # ------------------------------------------------- Agent3: reflect_update
    def reflect_update(self, fitness_records: list) -> "PrototypeBank":
        derived = []
        for fr in fitness_records:
            key = (fr.get("actor", ""), fr.get("intention", ""))
            proto = None
            if fr.get("id"):
                proto = next((p for p in self.prototypes if p["id"] == fr["id"]), None)
            if proto is None and key in self._by_key:
                proto = self._resolve(*key)
            if proto is None:
                continue
            proto["lineage"]["fitness_log"].append(
                {k: v for k, v in fr.items() if k not in ("actor", "intention", "id")})
            proto["skill_spec"] = update_spec_statistics(
                proto.get("skill_spec"), fr
            ).to_dict()
            if proto.get("derived_from") and int(fr.get("n", 0)) >= 12:
                delta = fr.get("pdms_delta")
                if delta is not None and float(delta) < -0.002:
                    proto["quarantined"] = True
                    proto["quarantine_reason"] = "negative_official_pdms_feedback"
            # If a reflected replacement text is supplied, adopt it (Agent3 LLM).
            # A distilled canonical forks a child so the parent stays as the
            # frozen A/B arm of the ablation; otherwise the rewrite lands in
            # place on causal/prevention, which build_condition() reads.
            new_canonical = (fr.get("new_canonical") or "").strip()
            if not new_canonical and fr.get("new_causal"):
                new_canonical = build_condition({"causal": fr["new_causal"],
                    "prevention": fr.get("new_prevention", proto.get("prevention", ""))})
            if new_canonical:
                child = copy.deepcopy(proto)
                child["id"] = self._child_id(
                    proto["id"], {p["id"] for p in self.prototypes + derived}
                )
                child["derived_from"] = proto["id"]
                child["canonical"] = new_canonical
                child["lineage"] = {
                    "parent": proto["id"],
                    "version": int(proto["lineage"].get("version", 0)) + 1,
                    "fitness_log": [],
                }
                spec = SkillSpec.from_dict(child["skill_spec"])
                spec.procedure = [new_canonical]
                spec.statistics = type(spec.statistics)()
                child["skill_spec"] = spec.to_dict()
                if fr.get("new_prevention"):
                    child["prevention"] = fr["new_prevention"]
                    child_spec = SkillSpec.from_dict(child["skill_spec"])
                    child_spec.verifier[-1:] = [fr["new_prevention"]]
                    child["skill_spec"] = child_spec.to_dict()
                child.pop("quarantined", None)
                child.pop("quarantine_reason", None)
                child["feedback_source"] = "official_training_split"
                fingerprint = self.hypothesis_fingerprint(child)
                if not any(self.hypothesis_fingerprint(p) == fingerprint
                           for p in self.prototypes + derived):
                    derived.append(child)
        if derived:
            self.prototypes.extend(derived)
            self._reindex()
        if fitness_records:
            self.version += 1
        return self

    def _child_id(self, parent_id: str, occupied: "set[str] | None" = None) -> str:
        prefix = f"{parent_id}.v"
        occupied = occupied or {p["id"] for p in self.prototypes}
        versions = [
            int(skill_id[len(prefix):])
            for skill_id in occupied
            if skill_id.startswith(prefix) and skill_id[len(prefix):].isdigit()
        ]
        return f"{prefix}{max(versions, default=0) + 1}"

    # ------------------------------------------------------------- persistence
    def save(self, path):
        self._write_json(path, {
            "schema_version": self.schema_version, "provider": self.provider,
            "memory_schema_version": 3, "version": self.version,
            "metadata": self.metadata, "prototypes": self.prototypes})

    @classmethod
    def load(cls, path, abductor=None) -> "PrototypeBank":
        payload = cls._read_json(path)
        return cls(payload["prototypes"], abductor=abductor,
                   version=payload.get("version", 0), metadata=payload.get("metadata"))


def region_label(center):
    if not center:
        return "ahead"
    x, y = center
    if x < 0.4:
        return "near-left" if y > 0.65 else "left"
    if x > 0.6:
        return "near-right" if y > 0.65 else "right"
    return "ahead"


def record_region(record):
    centers = [target["center"] for target in record.key_targets
               if not target.get("ego") and target.get("center")]
    return region_label(centers[0] if centers else None)


class AccidentCorpusProxy:
    """Deterministic fallback proposer over prototype keys (no corpus needed)."""
    def propose(self, state, prototypes):
        state = state or {}
        speed = float(state.get("speed_mps", 0.0))
        cmd = str(state.get("driving_command", "unknown"))
        if cmd in ("left", "right"):
            want = {"turn left", "turn right", "cross", "cut in"}
        elif speed > 12.0:
            want = {"move straight", "lose control", "overtake"}
        elif speed < 2.0:
            want = {"cross", "reverse", "stop", "park"}
        else:
            want = {"decelerate", "change to left lane", "change to right lane", "cut in"}
        ranked = sorted(prototypes, key=lambda p: -p["n_members"])
        for p in ranked:
            if p["intention"] in want:
                return (p["actor"], p["intention"])
        return (ranked[0]["actor"], ranked[0]["intention"])


_DISTILL_PROMPT = (
    "These are real causal descriptions of driving accidents sharing the pattern "
    "'{actor} that {intention}'. Write the canonical 2-3 sentence description of "
    "how this risk emerges and evolves, present tense, generic actors. Examples:\n\n"
    "{examples}\n\nOutput only the description.")


def distill_prompt(members, actor, intention) -> str:
    # Spread examples across unique causal accounts, not the first ten files.
    examples = sorted({m.causal for m in members if m.causal})
    stride = max(1, len(examples) // 10)
    ex = examples[::stride][:10]
    if not ex:
        return ""
    joined = "\n\n".join(f"- {e}" for e in ex)
    return _DISTILL_PROMPT.format(actor=actor, intention=intention, examples=joined)


def _distill(llm, members, actor, intention) -> str:
    prompt = distill_prompt(members, actor, intention)
    return llm.chat(prompt, max_new=256) if prompt else ""
