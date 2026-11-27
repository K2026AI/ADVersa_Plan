"""Implementation A — grounded abductive instance bank (`provider="instance"`).

The bank IS the corpus: every non-null accident record is a retrievable memory.
Abduction = pick the (actor, intention) the observation most likely instantiates,
retrieve the most representative real record for that key, and ground it into the
current scene. This is the most literal reading of *Abductive Reflection* and the
most open-vocabulary of the three forms.

Agent1 (abduce):
    (actor, intention) <- visual abductor (Qwen) if provided, else corpus prior
    record             <- representative member of that key (rotated by usage)
    RiskSkill wraps the record; to_condition() renders grounded hypothesis text.

Agent3 (reflect_update):
    per-key fitness -> edit the representative choice, add/merge memory entries,
    or demote a key that keeps mis-firing. Every change bumps lineage.version.

No torch at import; `abductor` is an injected callable for offline operation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from arbwam.skills.base import (
    Cond, Grounded, RiskSkill, RiskSkillBank, SkillSpec, update_spec_statistics,
)
from arbwam.skills.corpus import AccidentCorpus, CorpusRecord


def _region_of(rec: CorpusRecord) -> "tuple | None":
    """Spatial prior = center of the most salient non-ego key target."""
    for kt in rec.key_targets:
        if not kt.get("ego") and kt.get("center"):
            return kt["center"]
    for kt in rec.key_targets:
        if kt.get("center"):
            return kt["center"]
    return None


class InstanceSkill(RiskSkill):
    def __init__(self, rec: CorpusRecord, key: tuple, lineage: "dict | None" = None,
                 hypothesis: "str | None" = None,
                 skill_spec: "dict | SkillSpec | None" = None):
        self.rec = rec
        self.key = key                       # (actor, intention[, scene])
        self.id = f"inst:{rec.sid}"
        self._hypothesis = hypothesis        # LLM-grounded text if available
        if lineage is None:
            self._init_lineage(parent="corpus", version=0)
        else:
            self.lineage = lineage
        self.set_skill_spec(
            skill_spec,
            legacy={
                "actor": self.rec.primary_actor,
                "intention": self.rec.primary_intention,
                "region": _region_of(self.rec),
                "context": self.rec.context,
                "causal": self.rec.causal or self.rec.summary,
                "prevention": self.rec.prevention,
            },
        )

    def ground(self, scene=None) -> Grounded:
        return Grounded(
            actor=self.rec.primary_actor,
            intention=self.rec.primary_intention,
            region=_region_of(self.rec),
            causal=self.rec.causal or self.rec.summary,
            prevention=self.rec.prevention,
            context=self.rec.context,
        )

    def to_condition(self, scene=None) -> Cond:
        if self._hypothesis:
            return Cond(text=self._hypothesis)
        return Cond(text=self.ground().to_text())

    def describe(self) -> dict:
        return {
            "id": self.id, "provider": "instance", "key": list(self.key),
            "actor": self.rec.primary_actor, "intention": self.rec.primary_intention,
            "scene": self.rec.scene, "causal": self.rec.causal,
            "prevention": self.rec.prevention, "summary": self.rec.summary,
            "region": _region_of(self.rec), "sid": self.rec.sid,
            "lineage": self.lineage,
            "skill_spec": self.skill_spec.to_dict(),
        }


class InstanceBank(RiskSkillBank):
    provider = "instance"

    def __init__(self, corpus: AccidentCorpus, abductor=None,
                 key_state: "dict | None" = None):
        """abductor(scene_feats, state) -> (actor, intention[, region]) or None.
        key_state persists per-key lineage + rotation across save/load."""
        self.corpus = corpus
        self.abductor = abductor
        # per-key ranked member sids + a rotation cursor + lineage
        self.key_state = key_state or {}
        if not self.key_state:
            self._build_index()
        else:
            self._normalize_key_state_specs()

    # ------------------------------------------------------------------ index
    def _build_index(self):
        by_key = defaultdict(list)
        for r in self.corpus.records:
            by_key[(r.primary_actor, r.primary_intention)].append(r.sid)
        for key, sids in by_key.items():
            # rank representatives by fine-grained text completeness (richer first)
            sids.sort(key=lambda s: -len(self.corpus.by_sid[s].causal or ""))
            rep = self.corpus.by_sid[sids[0]]
            self.key_state[self._kstr(key)] = {
                "members": sids, "cursor": 0,
                "lineage": {"parent": "corpus", "version": 0, "fitness_log": []},
                "skill_spec": SkillSpec.from_legacy(
                    actor=rep.primary_actor,
                    intention=rep.primary_intention,
                    region=_region_of(rep),
                    context=rep.context,
                    causal=rep.causal or rep.summary,
                    prevention=rep.prevention,
                ).to_dict(),
            }

    def _normalize_key_state_specs(self):
        """Backfill S for banks written before the unified contract existed."""
        for ks, st in self.key_state.items():
            if st.get("skill_spec"):
                continue
            members = st.get("members") or []
            if not members:
                continue
            rec = self.corpus.by_sid.get(members[st.get("cursor", 0) % len(members)])
            if rec is None:
                continue
            st["skill_spec"] = SkillSpec.from_legacy(
                actor=rec.primary_actor,
                intention=rec.primary_intention,
                region=_region_of(rec),
                context=rec.context,
                causal=rec.causal or rec.summary,
                prevention=rec.prevention,
            ).to_dict()

    @staticmethod
    def _kstr(key) -> str:
        return f"{key[0]}||{key[1]}"

    @staticmethod
    def _kparse(ks: str) -> tuple:
        a, i = ks.split("||", 1)
        return (a, i)

    def _resolve_key(self, actor: str, intention: str) -> str:
        exact = self._kstr((actor, intention))
        if exact in self.key_state:
            return exact
        # back off to same actor, then to the most populous key
        same_actor = [k for k in self.key_state if k.startswith(actor + "||")]
        if same_actor:
            return max(same_actor, key=lambda k: len(self.key_state[k]["members"]))
        return max(self.key_state, key=lambda k: len(self.key_state[k]["members"]))

    # ------------------------------------------------------- Agent1: abduce
    def abduce(self, scene_feats, state) -> InstanceSkill:
        if self.abductor is not None:
            proposal = self.abductor(scene_feats, state)
        else:
            proposal = self.corpus.fallback_propose(state)
        actor, intention = proposal[0], proposal[1]
        hypothesis = proposal[3] if len(proposal) > 3 else None
        return self.skill_for(actor, intention, hypothesis=hypothesis)

    def skill_for(self, actor: str, intention: str, hypothesis: "str | None" = None,
                  **kw) -> InstanceSkill:
        """Materialize the skill for a proposed (actor, intention) key."""
        ks = self._resolve_key(actor, intention)
        st = self.key_state[ks]
        members = st["members"]
        sid = members[st["cursor"] % len(members)]
        rec = self.corpus.by_sid[sid]
        return InstanceSkill(rec, key=self._kparse(ks), lineage=dict(st["lineage"]),
                             hypothesis=hypothesis, skill_spec=st.get("skill_spec"))

    # ------------------------------------------------- Agent3: reflect_update
    def reflect_update(self, fitness_records: list) -> "InstanceBank":
        """fitness_records: [{key|actor+intention, ignite_rate, gate_accept_rate,
        pdms_delta, epdms_delta, n, ...}]. Demote representatives that keep
        failing (rotate cursor), promote keys that help (log), version+1."""
        for fr in fitness_records:
            ks = fr.get("key") or self._kstr((fr.get("actor", ""), fr.get("intention", "")))
            if ks not in self.key_state:
                continue
            st = self.key_state[ks]
            lin = st["lineage"]
            lin["fitness_log"].append({k: v for k, v in fr.items()
                                       if k not in ("actor", "intention", "key")})
            st["skill_spec"] = update_spec_statistics(
                st.get("skill_spec"), fr
            ).to_dict()
            pdms_delta = fr.get("pdms_delta")
            epdms_delta = fr.get("epdms_delta")
            observed = [x for x in (pdms_delta, epdms_delta) if x is not None]
            helped = bool(observed) and all(x > 0.0 for x in observed)
            ignited = fr.get("ignite_rate", 1.0) >= 0.2
            if not (helped and ignited) and len(st["members"]) > 1:
                st["cursor"] = (st["cursor"] + 1) % len(st["members"])  # try next rep
                lin["version"] += 1
        return self

    # ------------------------------------------------------------- persistence
    def save(self, path):
        self._write_json(path, {
            "schema_version": self.schema_version, "provider": self.provider,
            "n_records": len(self.corpus), "key_state": self.key_state,
        })

    @classmethod
    def load(cls, path, corpus: "AccidentCorpus | None" = None,
             abductor=None) -> "InstanceBank":
        payload = cls._read_json(path)
        if corpus is None:
            corpus = AccidentCorpus.load()
        return cls(corpus, abductor=abductor, key_state=payload.get("key_state") or {})
