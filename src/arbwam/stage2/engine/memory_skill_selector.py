"""Dynamic memory-backed skill selection for Stage-2 runtime.

The legacy online path selected one of 25 static cards.  This selector separates
abduction from memory retrieval:

1. RiskGenerator proposes an open actor/intention/region/reason hypothesis.
2. A persisted RiskSkillBank retrieves the current memory/prototype for that key.
3. The retrieved skill is grounded with the current scene proposal before it is
   encoded by Stage-1.

The bank is therefore the mutable skill population.  Agent3 can rotate, rewrite,
or statistically demote memories between rounds; runtime no longer reads the
fixed SKILL_CARDS catalog.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from arbwam.skills.base import RiskSkillBank
from arbwam.skills.risk_memory_store import RiskMemoryStore
from arbwam.skills.corpus import AccidentCorpus
from arbwam.stage2.engine.risk_generator import RiskGenerator


_REGION_TEXT = {
    "left": "left side of the visible roadway",
    "right": "right side of the visible roadway",
    "ahead": "ahead of the ego vehicle",
    "near-left": "near-left foreground",
    "near-right": "near-right foreground",
}


def render_scene_condition(skill, proposal: dict, live_proto: dict | None = None) -> str:
    """Compose memory procedure + current visual grounding for Stage-1.

    ``live_proto`` lets the caller inject the freshly-mutated prototype after an
    online bank evolution, so the text reflects this round's reflection rather
    than whatever ``skill.p`` happened to hold when the skill object was built.
    """
    if live_proto is not None:
        try:
            from arbwam.skills.impl_prototype import build_condition
            base = build_condition(live_proto)
        except Exception:
            base = ""
    else:
        base = ""
    if not base:
        try:
            base = skill.to_condition().text or ""
        except Exception:
            base = ""
    if not base:
        try:
            base = skill.ground().to_text()
        except Exception:
            base = ""
    region = _REGION_TEXT.get(str(proposal.get("region", "ahead")), "ahead")
    reason = str(proposal.get("reason", "")).strip()
    parts = [
        base,
        f"Current-scene grounding: likely conflict object at {region}.",
    ]
    if reason:
        parts.append(f"Visual abduction: {reason}.")
    return " ".join(p for p in parts if p)


def _skill_runtime_stats(skill) -> dict:
    spec = skill.describe().get("skill_spec", {}) or {}
    stat = spec.get("statistics", {}) or {}
    succ = int(stat.get("success_count", 0) or 0)
    fail = int(stat.get("failure_count", 0) or 0)
    feedback_n = succ + fail
    use_count = int(stat.get("use_count", 0) or 0)
    metric_sums = stat.get("metric_sums", {}) or {}

    def mean_metric(name: str):
        if feedback_n <= 0 or name not in metric_sums:
            return None
        return float(metric_sums[name]) / max(feedback_n, 1)

    return {
        "use_count": use_count,
        "feedback_count": feedback_n,
        "success_rate": (succ / feedback_n if feedback_n else None),
        "mean_pdms_delta": mean_metric("pdms_delta"),
        "mean_epdms_delta": mean_metric("epdms_delta"),
    }


def _eligibility_from_stats(
    stats: dict,
    *,
    min_feedback: int,
    min_success_rate: float,
    min_mean_delta: float,
) -> tuple[bool, str]:
    if int(stats.get("feedback_count") or 0) < min_feedback:
        return True, "insufficient_feedback"
    sr = stats.get("success_rate")
    if sr is not None and float(sr) < min_success_rate:
        return False, f"low_success_rate:{sr:.3f}"
    for key in ("mean_pdms_delta", "mean_epdms_delta"):
        value = stats.get(key)
        if value is not None and float(value) < min_mean_delta:
            return False, f"negative_{key}:{float(value):+.4f}"
    return True, "verified"


def skill_runtime_verdict(
    skill,
    *,
    min_feedback: int = 12,
    min_success_rate: float = 0.4,
    min_mean_delta: float = -0.002,
) -> tuple[dict, bool, str]:
    """Return cumulative official-feedback stats and whether a skill may run."""
    stats = _skill_runtime_stats(skill)
    eligible, reason = _eligibility_from_stats(
        stats,
        min_feedback=min_feedback,
        min_success_rate=min_success_rate,
        min_mean_delta=min_mean_delta,
    )
    return stats, eligible, reason


class MemorySkillSelector:
    """Qwen abduction over a persisted, evolvable RiskSkillBank."""

    def __init__(self, bank_path: str, stage1_state: dict | None = None,
                 corpus=None, device: str = "cuda", min_count: int = 1,
                 skill_min_feedback: int = 12,
                 skill_min_success_rate: float = 0.4,
                 skill_min_mean_delta: float = -0.002,
                 memory_store=None, shared_skill_agent=None):
        self.bank_path = str(bank_path)
        payload = json.loads(Path(bank_path).read_text())
        self.provider = payload.get("provider", "instance")
        self.corpus = corpus or AccidentCorpus.load()
        if self.provider == "instance":
            from arbwam.skills.impl_instance import InstanceBank
            self.bank = InstanceBank.load(bank_path, corpus=self.corpus)
        else:
            self.bank = RiskSkillBank.dispatch_load(bank_path)
        self.memory_store = memory_store or RiskMemoryStore(self.bank)
        # Grounding ablation (Exp5): GROUNDING=clip swaps the Qwen abductor for a
        # CLIP image<->text top-1 selector over the same (actor,intention) vocab.
        import os as _os
        if _os.environ.get("GROUNDING", "qwen").lower() == "clip":
            from arbwam.stage2.engine.clip_generator import ClipGenerator
            self.generator = ClipGenerator(
                self.corpus, device=device, min_count=min_count,
                clip_arch=_os.environ.get("CLIP_ARCH", "ViT-L-14"),
                clip_pretrained=_os.environ.get("CLIP_PRETRAINED", "openai"),
            )
        else:
            self.generator = RiskGenerator(
                self.corpus, stage1_ckpt=stage1_state, device=device, min_count=min_count,
                shared_skill_agent=shared_skill_agent,
            )
        self.skill_min_feedback = int(skill_min_feedback)
        self.skill_min_success_rate = float(skill_min_success_rate)
        self.skill_min_mean_delta = float(skill_min_mean_delta)
        self.last = None
        # Invalidation state: an online adaptor mutates the bank in place, so
        # this selector must be able to notice and re-resolve skills rather
        # than keep handing the planner text derived from the pre-mutation
        # version. ``bank_version`` is bumped by the adaptor on every applied
        # mutation; ``stamp`` guards against a same-version content change.
        self._bank_version = -1
        self._condition_stamp = {}

    # ------------------------------------------------------ bank invalidation
    def current_condition(self, skill_id: str, default: str = "") -> str:
        """Re-resolve a skill's condition text, bypassing any cache.

        Online evolution writes new causal/canonical text into the bank; a
        cached string would keep feeding the planner the stale description.
        Keyed by the resolved prototype id so the lookup stays cheap.
        """
        store = getattr(self, "memory_store", None)
        if store is not None:
            with store.read() as (bank, version):
                self.bank = bank
                self.set_bank_version(version)
                return self._current_condition(skill_id, default)
        return self._current_condition(skill_id, default)

    def _current_condition(self, skill_id, default):
        proto = self._find_prototype(skill_id)
        if proto is None:
            return default
        try:
            from arbwam.skills.impl_prototype import build_condition
            return build_condition(proto)
        except Exception:
            return default

    def _find_prototype(self, skill_id: str):
        for proto in getattr(self.bank, "prototypes", []) or []:
            if proto.get("id") == skill_id:
                return proto
        return None

    def set_bank_version(self, version: int) -> bool:
        """Record the adaptor's bank version; returns True when it advanced."""
        version = int(version)
        advanced = version != getattr(self, "_bank_version", -1)
        if advanced:
            self._bank_version = version
            self.last = None
            self._condition_stamp = {}
        return advanced

    def invalidate(self) -> None:
        """Drop derived caches after an external mutation."""
        self.last = None
        self._condition_stamp.clear()

    @property
    def skills(self):
        store = getattr(self, "memory_store", None)
        if store is not None:
            with store.read() as (bank, _):
                self.bank = bank
        if hasattr(self.bank, "prototypes"):
            return self.bank.prototypes
        if hasattr(self.bank, "keys"):
            return [list(k) for k in self.bank.keys]
        return list(getattr(self.bank, "key_state", {}).keys())

    @torch.no_grad()
    def select(self, scene_feats, state: dict, token: str) -> dict:
        proposal = self.generator.generate(scene_feats, state, token=token)
        proposal["abduction_audit"] = self.generator.last_audit
        return self.materialize(proposal)

    def materialize(self, proposal: dict) -> dict:
        """Resolve an already-generated open proposal; CPU-testable and reusable."""
        store = getattr(self, "memory_store", None)
        if store is not None:
            with store.read() as (bank, version):
                self.bank = bank
                self.set_bank_version(version)
                return self._materialize(proposal)
        return self._materialize(proposal)

    def _materialize(self, proposal):
        try:
            skill = self.bank.skill_for(
                proposal["actor"], proposal["intention"],
                region=proposal.get("region"), hypothesis=proposal.get("reason"),
                context=proposal.get("context"),
                behavior_precursor=proposal.get("behavior_precursor"),
            )
        except KeyError:
            result = {**proposal, "skill_id": "", "condition_text": "",
                      "eligible": False, "memory_reject_reason": "no_compatible_memory",
                      "memory_stats": {}, "memory_provider": self.provider,
                      "bank_version": getattr(self, "_bank_version", 0)}
            self.last = result
            return result
        stats, eligible, reject_reason = skill_runtime_verdict(
            skill,
            min_feedback=getattr(self, "skill_min_feedback", 12),
            min_success_rate=getattr(self, "skill_min_success_rate", 0.4),
            min_mean_delta=getattr(self, "skill_min_mean_delta", -0.002),
        )
        cond = render_scene_condition(skill, proposal, live_proto=self._find_prototype(skill.id))
        result = {
            "skill_id": skill.id,
            "actor": proposal["actor"],
            "intention": proposal["intention"],
            "region": proposal.get("region", "ahead"),
            "reason": proposal.get("reason", ""),
            "context": proposal.get("context", {}),
            "behavior_precursor": proposal.get("behavior_precursor", ""),
            "source": proposal.get("source", "qwen"),
            "confidence": proposal.get("confidence", 0.0),
            "mean_logprob": proposal.get("mean_logprob"),
            "abduction_audit": proposal.get("abduction_audit", {}),
            "condition_text": cond,
            "skill_spec": skill.describe().get("skill_spec", {}),
            "memory_provider": self.provider,
            "eligible": eligible,
            "memory_reject_reason": "" if eligible else reject_reason,
            "memory_stats": stats,
            "bank_version": getattr(self, "_bank_version", 0),
        }
        self.last = result
        return result
