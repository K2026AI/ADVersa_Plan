"""Implementation C — learnable risk codebook (`provider="codebook"`).

Each (actor, intention) key owns a learnable condition vector of shape
(n_skill, d) that is fed DIRECTLY to Stage-1's SkillAgent via the cond_embed
bypass (no Qwen text forward). Every code also carries a human-readable *text
shadow* (initialised from the corpus prototype text) so Agent3 can reflect in
language and so the code stays interpretable / auditable.

Abduction maps observation -> key -> code index. The code vectors update through
the planner's slow LoRA channel during joint training; Agent3 rewrites the text
shadow and can trigger a slow-channel nudge when a code keeps under-igniting.

This is the only bank that returns Cond(embed=...); the other two return
Cond(text=...). Downstream depends only on Cond, so all three are swappable.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from arbwam.skills.base import (
    Cond, Grounded, RiskSkill, RiskSkillBank, SkillSpec, update_spec_statistics,
)
from arbwam.skills.corpus import AccidentCorpus


class CodebookSkill(RiskSkill):
    def __init__(self, idx: int, key: tuple, vec: torch.Tensor, shadow: dict,
                 lineage: dict, skill_spec: "dict | SkillSpec | None" = None):
        self.idx = idx
        self.key = key
        self._vec = vec                      # (n_skill, d)
        self._shadow = shadow
        self.id = f"code:{idx:03d}"
        self.lineage = lineage
        self.set_skill_spec(
            skill_spec or shadow.get("skill_spec"),
            legacy={
                "actor": key[0],
                "intention": key[1],
                "region": shadow.get("region"),
                "context": shadow.get("context", {}),
                "causal": shadow.get("causal", ""),
                "prevention": shadow.get("prevention", ""),
                "risk_evolution": shadow.get("canonical", ""),
            },
        )

    def to_condition(self, scene=None) -> Cond:
        return Cond(embed=self._vec)

    def ground(self, scene=None) -> Grounded:
        s = self._shadow
        return Grounded(actor=self.key[0], intention=self.key[1],
                        region=tuple(s["region"]) if s.get("region") else None,
                        causal=s.get("causal", ""), prevention=s.get("prevention", ""),
                        context=s.get("context", {}))

    def describe(self) -> dict:
        return {"id": self.id, "provider": "codebook", "idx": self.idx,
                "key": list(self.key), **self._shadow,
                "skill_spec": self.skill_spec.to_dict(), "lineage": self.lineage}


class CodebookBank(RiskSkillBank, nn.Module):
    provider = "codebook"

    def __init__(self, keys: list, shadows: list, n_skill: int = 4, d: int = 256,
                 abductor=None, codebook_state: "dict | None" = None,
                 lineages: "list | None" = None):
        nn.Module.__init__(self)
        self.keys = [tuple(k) for k in keys]
        self.shadows = shadows
        for i, (key, shadow) in enumerate(zip(self.keys, self.shadows)):
            if not shadow.get("skill_spec"):
                shadow["skill_spec"] = SkillSpec.from_legacy(
                    actor=key[0], intention=key[1], region=shadow.get("region"),
                    context=shadow.get("context", {}), causal=shadow.get("causal", ""),
                    prevention=shadow.get("prevention", ""),
                    risk_evolution=shadow.get("canonical", ""),
                ).to_dict()
        self.n_skill, self.d = n_skill, d
        self.abductor = abductor
        self._key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self._by_actor = {}
        for i, k in enumerate(self.keys):
            self._by_actor.setdefault(k[0], []).append(i)
        self.codebook = nn.Parameter(torch.randn(len(keys), n_skill * d) * 0.02)
        if codebook_state is not None:
            self.codebook.data.copy_(torch.tensor(codebook_state, dtype=self.codebook.dtype))
        self.lineages = lineages or [
            {"parent": "corpus", "version": 0, "fitness_log": []} for _ in keys]

    # ------------------------------------------------------------------- build
    @classmethod
    def from_corpus(cls, corpus: AccidentCorpus, min_count: int = 20,
                    n_skill: int = 4, d: int = 256, abductor=None) -> "CodebookBank":
        from arbwam.skills.impl_prototype import PrototypeBank
        protos = PrototypeBank.from_corpus(corpus, min_count=min_count).prototypes
        keys = [(p["actor"], p["intention"]) for p in protos]
        shadows = [{"causal": p["causal"], "prevention": p["prevention"],
                    "region": p["region"], "context": p["context"],
                    "canonical": p.get("canonical", ""), "n_members": p["n_members"],
                    "skill_spec": p.get("skill_spec")}
                   for p in protos]
        return cls(keys, shadows, n_skill=n_skill, d=d, abductor=abductor)

    def _vec(self, idx: int) -> torch.Tensor:
        return self.codebook[idx].view(self.n_skill, self.d)

    def _resolve_idx(self, actor: str, intention: str) -> int:
        if (actor, intention) in self._key_to_idx:
            return self._key_to_idx[(actor, intention)]
        if actor in self._by_actor:
            return max(self._by_actor[actor],
                       key=lambda i: self.shadows[i].get("n_members", 0))
        return max(range(len(self.keys)),
                   key=lambda i: self.shadows[i].get("n_members", 0))

    # ------------------------------------------------------- Agent1: abduce
    def abduce(self, scene_feats, state) -> CodebookSkill:
        if self.abductor is not None:
            proposal = self.abductor(scene_feats, state)
            actor, intention = proposal[0], proposal[1]
        else:
            from arbwam.skills.impl_prototype import AccidentCorpusProxy
            protos = [{"actor": k[0], "intention": k[1],
                       "n_members": self.shadows[i].get("n_members", 0)}
                      for i, k in enumerate(self.keys)]
            actor, intention = AccidentCorpusProxy().propose(state, protos)
        return self.skill_for(actor, intention)

    def skill_for(self, actor: str, intention: str, **kw) -> CodebookSkill:
        idx = self._resolve_idx(actor, intention)
        return CodebookSkill(idx, self.keys[idx], self._vec(idx),
                             self.shadows[idx], self.lineages[idx],
                             self.shadows[idx].get("skill_spec"))

    # ------------------------------------------------- Agent3: reflect_update
    def reflect_update(self, fitness_records: list) -> "CodebookBank":
        for fr in fitness_records:
            key = (fr.get("actor", ""), fr.get("intention", ""))
            idx = self._key_to_idx.get(key)
            if idx is None and fr.get("idx") is not None:
                idx = int(fr["idx"])
            if idx is None:
                continue
            lin = self.lineages[idx]
            lin["fitness_log"].append(
                {k: v for k, v in fr.items() if k not in ("actor", "intention", "idx")})
            self.shadows[idx]["skill_spec"] = update_spec_statistics(
                self.shadows[idx].get("skill_spec"), fr
            ).to_dict()
            if fr.get("new_canonical"):
                self.shadows[idx]["canonical"] = fr["new_canonical"]
                spec = SkillSpec.from_dict(self.shadows[idx]["skill_spec"])
                spec.procedure = [fr["new_canonical"]]
                self.shadows[idx]["skill_spec"] = spec.to_dict()
                lin["version"] += 1
            # under-ignition -> small slow-channel nudge toward re-init scale
            if fr.get("ignite_rate", 1.0) < 0.05:
                with torch.no_grad():
                    self.codebook[idx].mul_(0.9).add_(torch.randn_like(self.codebook[idx]) * 0.01)
                lin["version"] += 1
        return self

    # ------------------------------------------------------------- persistence
    def save(self, path):
        self._write_json(path, {
            "schema_version": self.schema_version, "provider": self.provider,
            "keys": [list(k) for k in self.keys], "shadows": self.shadows,
            "n_skill": self.n_skill, "d": self.d,
            "codebook": self.codebook.detach().cpu().tolist(),
            "lineages": self.lineages})

    @classmethod
    def load(cls, path, abductor=None) -> "CodebookBank":
        p = cls._read_json(path)
        return cls(p["keys"], p["shadows"], n_skill=p["n_skill"], d=p["d"],
                   abductor=abductor, codebook_state=p["codebook"],
                   lineages=p.get("lineages"))
