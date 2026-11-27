"""Evidence-gated ARA reflection and versioned runtime risk memory evolution.

Proxy feedback is not an observed crash or an official PDM score. Reflection
proposes a hypothesis, preserves its source, and never overwrites seed memory.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from arbwam.skills.impl_prototype import PrototypeSkill, build_condition
from arbwam.skills.risk_memory_store import RiskMemoryStore
from arbwam.stage2.engine.feedback_collector import FeedbackCollector, FAILURE_OUTCOMES


@dataclass
class BankDelta:
    key: str
    action: str
    old_causal: str = ""
    new_causal: str = ""
    old_prevention: str = ""
    new_prevention: str = ""
    new_canonical: str = ""
    old_condition: str = ""
    reason: str = ""
    reflect_confidence: float = 0.0
    skill_id: str = ""


@dataclass
class AdaptationResult:
    success: bool
    delta: Optional[BankDelta]
    reason: str
    applied_version: int = 0


class OnlineBankAdaptor:
    def __init__(self, initial_bank_path, collector: FeedbackCollector, llm=None,
                 reflection_interval_seconds=30.0, max_reflections_per_round=3,
                 safe_verify_samples=10, min_reflect_confidence=0.3,
                 output_dir=None, memory_store=None, max_memory_entries=1024):
        self.collector = collector
        self.llm = llm
        self.reflection_interval = float(reflection_interval_seconds)
        self.max_reflections = int(max_reflections_per_round)
        self.safe_verify_samples = int(safe_verify_samples)
        self.min_reflect_confidence = float(min_reflect_confidence)
        self.output_dir = Path(output_dir) if output_dir else None
        self.store = memory_store or RiskMemoryStore.load(initial_bank_path, output_dir)
        if self.output_dir and self.store.output_dir is None:
            self.store.output_dir = self.output_dir
            self.store.save(self.output_dir / f"risk_memory_v{self.store.version}.json")
            self.store.save(self.output_dir / "risk_memory_live.json")
        self.max_memory_entries = int(max_memory_entries)
        self._pass_lock = threading.Lock()
        self._last_reflect_time = 0.0
        self._reflection_count = 0
        self._apply_history = []
        self._pending = {}

    def get_current_bank(self):
        with self.store.read() as (bank, _):
            return bank

    def get_version(self):
        return self.store.version

    def save_current_bank(self, path):
        self.store.save(path)

    def get_status(self):
        return {"version": self.store.version,
                "reflection_count": self._reflection_count,
                "last_reflect_time": self._last_reflect_time,
                "buffer_summary": self.collector.summary(),
                "apply_history_n": len(self._apply_history)}

    def check_and_maybe_update(self, force=False):
        if not self._pass_lock.acquire(blocking=False):
            return []
        try:
            for trigger in self.collector.consume_triggers():
                self._pending[(trigger["key"], trigger.get("skill_id", ""))] = trigger
            if not force and time.monotonic() - self._last_reflect_time < self.reflection_interval:
                return []
            results = []
            # Throttled events stay queued; the cap is per burst, not per run.
            for ident in list(self._pending)[:self.max_reflections]:
                trigger = self._pending.pop(ident)
                self._last_reflect_time = time.monotonic()
                try:
                    result = self._process_trigger(trigger)
                except Exception as exc:
                    result = AdaptationResult(False, None, f"reflection_error:{exc}")
                results.append(result)
                self._reflection_count += int(result.success)
            return results
        finally:
            self._pass_lock.release()

    def _process_trigger(self, trigger):
        bank, version = self.store.candidate()
        actor, intention = trigger["key"].split("||", 1)
        if getattr(bank, "provider", None) != "prototype":
            return AdaptationResult(False, None, "online reflection requires prototype memory")
        proto = next((p for p in bank.prototypes if p["id"] == trigger.get("skill_id")), None)
        if proto is None:
            try:
                proto = bank.skill_for(actor, intention).p
            except KeyError:
                return AdaptationResult(False, None, "memory_not_found")
        skill = PrototypeSkill(proto)
        recent = self.collector.get_recent(actor, intention, n=30, skill_id=skill.id)
        judged = [r for r in recent if r.outcome != "unknown"]
        if len(judged) < self.safe_verify_samples:
            return AdaptationResult(False, None, "insufficient_proxy_evidence")
        if not any(r.outcome in FAILURE_OUTCOMES for r in judged):
            return AdaptationResult(False, None, "no_failure_evidence")
        if self.llm is None:
            return AdaptationResult(False, None, "reflection_llm_unavailable")
        # A derived hypothesis that repeatedly degrades is removed from retrieval;
        # its grounded parent remains available as the rollback arm.
        failures = sum(r.outcome in FAILURE_OUTCOMES for r in judged)
        if proto.get("derived_from") and failures / len(judged) > self.collector.failure_threshold:
            proto["quarantined"] = True
            proto["quarantine_reason"] = "negative_inference_proxy_feedback"
            if self.store.publish(bank, version, reason=f"quarantine:{skill.id}",
                                  feedback_source="inference_proxy"):
                return AdaptationResult(True, None, "hypothesis_quarantined", self.store.version)
            return AdaptationResult(False, None, "version_conflict")
        response = self.llm.chat(self._build_reflect_prompt(skill, judged), max_new_tokens=512)
        parsed = self._parse_reflection(response)
        confidence = float(parsed.get("confidence", 0) or 0)
        delta = BankDelta(
            key=trigger["key"], action="add", skill_id=skill.id,
            old_causal=proto.get("causal", ""),
            old_prevention=proto.get("prevention", ""),
            old_condition=skill.to_condition().text or "",
            new_causal=str(parsed.get("new_causal") or "").strip(),
            new_canonical=str(parsed.get("new_canonical") or "").strip(),
            new_prevention=str(parsed.get("new_prevention") or proto.get("prevention", "")).strip(),
            reflect_confidence=confidence,
            reason=",".join(trigger["trigger_reasons"]),
        )
        if not self._safe_verify(delta, judged):
            return AdaptationResult(False, delta, "invalid_or_unsupported_rewrite")
        if len(bank.prototypes) >= self.max_memory_entries:
            return AdaptationResult(False, delta, "runtime_memory_capacity_reached")
        child = copy.deepcopy(proto)
        child["id"] = bank._child_id(proto["id"])
        child["derived_from"] = proto["id"]
        child["lineage"] = {"parent": proto["id"], "version": version + 1,
                            "fitness_log": [], "feedback_source": "inference_proxy"}
        self._write_fields(PrototypeSkill(child), delta)
        child["feedback_source"] = "inference_proxy"
        child["hypothesis_status"] = "proxy_supported_not_observed_crash"
        child["reflection_confidence"] = confidence
        child["proxy_evidence_tokens"] = [r.token for r in judged]
        # Only cues shared by ALL supporting observations constrain retrieval.
        # Never promote an LLM-invented context to an observed fact.
        observations = [r.scene_context or {} for r in judged]
        common = {}
        for field in ("scene", "linear", "weather", "light"):
            values = [(o.get("context") or {}).get(field) for o in observations]
            if values and values[0] and all(v == values[0] for v in values):
                common[field] = values[0]
        if proto.get("granularity") != "fine":
            child["context"] = common  # discard parent's majority-context prior
        else:
            child["context"] = {**child.get("context", {}), **common}
        for source, dest in (("region", "region_label"),
                             ("behavior_precursor", "behavior_precursor")):
            values = [o.get(source) for o in observations]
            if values and values[0] and all(v == values[0] for v in values):
                child[dest] = values[0]
        if common or child.get("region_label") or child.get("behavior_precursor"):
            child["granularity"] = "fine"
        child["observed_context_constraint"] = common
        fingerprint = bank.hypothesis_fingerprint(child)
        if any(bank.hypothesis_fingerprint(p) == fingerprint for p in bank.prototypes):
            return AdaptationResult(False, delta, "duplicate_hypothesis")
        from arbwam.skills.base import SkillSpec
        spec = SkillSpec.from_dict(child["skill_spec"])
        spec.trigger["context"] = dict(child.get("context", {}))
        spec.statistics = type(spec.statistics)()
        child["skill_spec"] = spec.to_dict()
        bank.prototypes.append(child)
        bank._reindex()
        if not self.store.publish(bank, version, reason=f"{skill.id}:{delta.reason}",
                                  feedback_source="inference_proxy"):
            return AdaptationResult(False, delta, "version_conflict")
        self._apply_history.append({"version": self.store.version, "key": delta.key})
        return AdaptationResult(True, delta, "proxy_supported_hypothesis_added", self.store.version)

    @staticmethod
    def _build_reflect_prompt(skill, recent):
        evidence = [{"token": r.token, "outcome": r.outcome,
                     "clearance_m": r.min_clearance, "progress_ratio": r.progress_ratio,
                     "confidence": r.confidence, "scene_context": r.scene_context}
                    for r in recent[-10:]]
        return (
            "Perform risk-causality-compatible abductive reflection. The following labels "
            "are planner/world-model PROXIES, not observed crashes or official scores. "
            "Do not invent unseen actors, road geometry, outcomes or real-crash evidence. "
            "Keep the same actor and intention; refine precursor cues, conflict timing and "
            "defensive prevention within the current real-crash memory.\n"
            f"Current risk memory: {json.dumps(skill.describe(), default=str)}\n"
            f"Recent proxy evidence: {json.dumps(evidence)}\n"
            "Return JSON only: new_causal (2 sentences), new_prevention (1 sentence), "
            "optional new_canonical (complete causal account), confidence (0 to 1)."
        )

    @staticmethod
    def _parse_reflection(text):
        decoder = json.JSONDecoder()
        for start, char in enumerate(text):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text[start:])
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
        return {}

    def _safe_verify(self, delta, recent):
        if not math.isfinite(delta.reflect_confidence) or not (
                self.min_reflect_confidence <= delta.reflect_confidence <= 1):
            return False
        text = delta.new_canonical or delta.new_causal
        if len(text) < 30 or len(text) > 2000 or text == delta.old_condition:
            return False
        if text == delta.old_causal and delta.new_prevention == delta.old_prevention:
            return False
        return len(recent) >= self.safe_verify_samples

    @staticmethod
    def _write_fields(skill, delta):
        payload = getattr(skill, "p", None)
        if not isinstance(payload, dict):
            return False
        if delta.new_causal:
            payload["causal"] = delta.new_causal
        payload["canonical"] = delta.new_canonical or ""
        if delta.new_prevention:
            payload["prevention"] = delta.new_prevention
        from arbwam.skills.base import SkillSpec
        spec = SkillSpec.from_dict(payload["skill_spec"])
        spec.procedure = [build_condition(payload)]
        if delta.new_prevention:
            spec.verifier = [delta.new_prevention]
        payload["skill_spec"] = spec.to_dict()
        return True

    def rollback(self, target_version):
        return self.store.rollback(target_version)

    def snapshot_before_mutation(self):
        path = (self.output_dir or Path("/tmp/online_bank_snapshots")) / (
            f"risk_memory_v{self.store.version}.json")
        self.store.save(path)
        return path

    def flush(self):
        if self.store.output_dir:
            self.store.save(self.store.output_dir / "risk_memory_live.json")
