"""Common risk-skill interface for the Accident-0 self-evolving pipeline.

The *form* of a risk skill is deliberately not locked in: three implementations
(instance bank / prototype bank / learnable codebook) all satisfy the interfaces
below, and the final choice is made by real planning tests (PDMS / EPDMS). Every
downstream component (Agent1 abduce, Agent2 rollout, Agent3 reflect, dataset,
triplet builder) depends ONLY on these types — never on a concrete bank.

`Cond` is the key abstraction that keeps Stage-1 conditioning form-agnostic:

    Cond(text=...)   -> encoded through the existing SkillAgent Qwen text path
    Cond(embed=...)  -> (n_skill, d) fed straight in, bypassing Qwen (codebook)

This module is pure Python + optional torch; no model is loaded at import time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, TYPE_CHECKING, Mapping

if TYPE_CHECKING:  # keep import light; torch only needed for embed carrier
    import torch

SCHEMA_VERSION = 2
SKILL_SPEC_VERSION = 1


def _listify(value: Any) -> list:
    """Normalize legacy strings/dicts into the list form used by SkillSpec."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _trigger_dict(value: Any) -> dict:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    return {"description": str(value)}


@dataclass
class SkillStatistics:
    """Auditable, cumulative usage and outcome counters for one skill."""

    use_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    total_cost: float = 0.0
    applicable_count: int = 0
    last_used_step: "int | None" = None
    metric_sums: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: "dict | None") -> "SkillStatistics":
        value = value or {}
        return cls(
            use_count=int(value.get("use_count", 0)),
            success_count=int(value.get("success_count", 0)),
            failure_count=int(value.get("failure_count", 0)),
            total_cost=float(value.get("total_cost", 0.0)),
            applicable_count=int(value.get("applicable_count", 0)),
            last_used_step=(
                int(value["last_used_step"])
                if value.get("last_used_step") is not None else None
            ),
            metric_sums={
                str(k): float(v) for k, v in (value.get("metric_sums") or {}).items()
                if isinstance(v, (int, float))
            },
        )

    @property
    def success_rate(self) -> float | None:
        n = self.success_count + self.failure_count
        return self.success_count / n if n else None

    @property
    def applicability_rate(self) -> float | None:
        return self.applicable_count / self.use_count if self.use_count else None

    def record_use(self, *, cost: float = 0.0, step: "int | None" = None,
                   applicable: bool = True, count: int = 1) -> None:
        count = max(int(count), 0)
        self.use_count += count
        self.applicable_count += count if applicable else 0
        self.total_cost += float(cost) * count
        if step is not None:
            self.last_used_step = int(step)

    def record_result(self, success: bool, *, count: int = 1,
                      cost: float = 0.0, step: "int | None" = None,
                      metrics: "Mapping[str, float] | None" = None) -> None:
        self.record_use(cost=cost, step=step, count=count)
        count = max(int(count), 0)
        if success:
            self.success_count += count
        else:
            self.failure_count += count
        for key, value in (metrics or {}).items():
            if isinstance(value, (int, float)):
                self.metric_sums[str(key)] = (
                    self.metric_sums.get(str(key), 0.0) + float(value) * count
                )

    def update_from_fitness(self, fitness: Mapping[str, Any]) -> None:
        """Fold one aggregate Monitor row without fabricating missing feedback."""
        n = max(int(fitness.get("n", 1)), 0)
        cost = fitness.get("cost", fitness.get("mean_cost", 0.0)) or 0.0
        self.record_use(
            cost=float(cost),
            step=fitness.get("step"),
            applicable=bool(fitness.get("applicable", True)),
            count=n,
        )

        complete = bool(fitness.get("feedback_complete", False))
        pdms = fitness.get("pdms_delta")
        epdms = fitness.get("epdms_delta")
        if not complete and (pdms is not None or epdms is not None):
            complete = True
        if complete:
            success_rate = fitness.get("success_rate")
            if success_rate is None:
                observed = [x for x in (pdms, epdms) if x is not None]
                success_rate = float(bool(observed) and all(x > 0.0 for x in observed))
            success_n = min(max(int(round(float(success_rate) * n)), 0), n)
            self.success_count += success_n
            self.failure_count += n - success_n

        for key in (
            "ignite_rate", "gate_accept_rate", "pdms_delta", "epdms_delta",
            "virtual_collision_rate", "mean_ttc", "mean_confidence",
        ):
            value = fitness.get(key)
            if isinstance(value, (int, float)):
                self.metric_sums[key] = self.metric_sums.get(key, 0.0) + float(value) * n

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SkillSpec:
    """Unified S=(Trigger, Precondition, Procedure, ...) skill contract.

    The lists intentionally stay declarative. They can be rendered into prompts,
    inspected by Agent3, and evolved without coupling the storage format to a
    particular provider.
    """

    trigger: dict = field(default_factory=dict)
    precondition: list = field(default_factory=list)
    procedure: list = field(default_factory=list)
    termination: list = field(default_factory=list)
    verifier: list = field(default_factory=list)
    recovery: list = field(default_factory=list)
    statistics: SkillStatistics = field(default_factory=SkillStatistics)
    schema_version: int = SKILL_SPEC_VERSION

    @classmethod
    def from_dict(cls, value: "dict | SkillSpec | None") -> "SkillSpec":
        if isinstance(value, cls):
            return value
        value = value or {}
        return cls(
            trigger=_trigger_dict(value.get("trigger")),
            precondition=_listify(value.get("precondition")),
            procedure=_listify(value.get("procedure")),
            termination=_listify(value.get("termination")),
            verifier=_listify(value.get("verifier")),
            recovery=_listify(value.get("recovery")),
            statistics=SkillStatistics.from_dict(value.get("statistics")),
            schema_version=int(value.get("schema_version", SKILL_SPEC_VERSION)),
        )

    @classmethod
    def from_legacy(
        cls,
        *,
        actor: str = "",
        intention: str = "",
        region=None,
        context: "dict | None" = None,
        causal: str = "",
        prevention: str = "",
        trigger=None,
        risk_evolution: str = "",
        severity_profile: str = "",
        statistics: "dict | SkillStatistics | None" = None,
    ) -> "SkillSpec":
        ctx = context or {}
        trigger_value = _trigger_dict(trigger)
        trigger_value.setdefault("actor", actor)
        trigger_value.setdefault("intention", intention)
        if region is not None:
            trigger_value.setdefault("region", region)
        precondition = [
            f"actor={actor}" if actor else "",
            f"intention={intention}" if intention else "",
        ]
        if ctx.get("scene"):
            precondition.append(f"scene={ctx['scene']}")
        if trigger_value.get("required_agents"):
            precondition.append(
                "required_agents=" + ",".join(map(str, trigger_value["required_agents"]))
            )
        if trigger_value.get("scene"):
            precondition.append(f"trigger_scene={trigger_value['scene']}")
        if trigger_value.get("ego_state"):
            precondition.append(f"ego_state={trigger_value['ego_state']}")
        precondition = [x for x in precondition if x]
        procedure = [x for x in (risk_evolution, causal) if x]
        termination = [severity_profile] if severity_profile else [
            "risk no longer threatens the ego trajectory"
        ]
        verifier = [
            "verify the predicted conflict object and trajectory are grounded",
            prevention or "verify the selected plan remains drivable and progressing",
        ]
        recovery = [
            "fall back to the null plan when verification fails",
            "retry with an alternate grounded skill when the risk does not ignite",
        ]
        return cls(
            trigger=trigger_value,
            precondition=precondition,
            procedure=procedure,
            termination=termination,
            verifier=verifier,
            recovery=recovery,
            statistics=(
                statistics if isinstance(statistics, SkillStatistics)
                else SkillStatistics.from_dict(statistics)
            ),
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        data["statistics"] = self.statistics.to_dict()
        return data

    def compact_text(self) -> str:
        """Stable short rendering for logs/prompts; canonical text stays separate."""
        return (
            f"Trigger={self.trigger}; Precondition={self.precondition}; "
            f"Procedure={self.procedure}; Termination={self.termination}; "
            f"Verifier={self.verifier}; Recovery={self.recovery}"
        )


def update_spec_statistics(spec: "SkillSpec | dict", fitness: Mapping[str, Any]) -> SkillSpec:
    normalized = SkillSpec.from_dict(spec)
    normalized.statistics.update_from_fitness(fitness)
    return normalized


@dataclass
class Cond:
    """Condition handed to Stage-1 SkillAgent; exactly one carrier is used.

    text:  natural-language risk hypothesis -> existing Qwen text path.
    embed: (n_skill, d) tensor -> direct conditioning, bypasses Qwen (codebook).
    """
    text: "str | None" = None
    embed: "torch.Tensor | None" = None

    def __post_init__(self):
        if self.text is None and self.embed is None:
            raise ValueError("Cond needs either text or embed")

    @property
    def is_embed(self) -> bool:
        return self.embed is not None


@dataclass
class Grounded:
    """Structured, grounded risk hypothesis — the abductive answer to
    'what real accident does this scene most likely instantiate?'"""
    actor: str
    intention: str
    region: "tuple | None" = None          # bbox / center spatial prior
    causal: str = ""
    prevention: str = ""
    context: dict = field(default_factory=dict)   # scene/linear/weather/light

    def to_text(self) -> str:
        """Deterministic text rendering used when a bank has no LLM handy
        (fallback condition text; the LLM abduce path produces richer text)."""
        ctx = self.context or {}
        where = ctx.get("scene") or "the road"
        loc = ""
        if self.region and len(self.region) >= 2:
            cx, cy = self.region[0], self.region[1]
            side = "left" if cx < 0.4 else "right" if cx > 0.6 else "ahead"
            depth = "far" if cy < 0.45 else "near"
            loc = f" ({depth} {side})"
        s = (f"Risk: a {self.actor}{loc} may {self.intention} on {where}. "
             f"{self.causal}".strip())
        if self.prevention:
            s += f" Prevention: {self.prevention}"
        return s


class RiskSkill:
    """One risk skill. Concrete banks subclass or duck-type this.

    Attributes
    ----------
    id : str            stable identifier (e.g. 'inst:CAP_00123', 'proto:07', 'code:31').
    lineage : dict      {parent, version, fitness_log:[...]}  — Agent3 evolution trail.
    """

    id: str
    lineage: dict
    skill_spec: SkillSpec

    @property
    def spec(self) -> SkillSpec:
        """Short alias used by planner/eval code."""
        return self.skill_spec

    def set_skill_spec(self, value: "SkillSpec | dict | None",
                       *, legacy: "dict | None" = None) -> SkillSpec:
        if value is None:
            value = SkillSpec.from_legacy(**(legacy or {}))
        self.skill_spec = SkillSpec.from_dict(value)
        return self.skill_spec

    def to_condition(self, scene=None) -> Cond:  # noqa: D401
        raise NotImplementedError

    def describe(self) -> dict:
        """Structured content for Agent3's language-level reflection."""
        raise NotImplementedError

    def ground(self, scene=None) -> Grounded:
        raise NotImplementedError

    # -- shared lineage helpers (concrete banks reuse these) -----------------
    def _init_lineage(self, parent="root", version=0):
        self.lineage = {"parent": parent, "version": version, "fitness_log": []}

    def log_fitness(self, record: dict):
        self.lineage.setdefault("fitness_log", []).append(record)
        self.skill_spec.statistics.update_from_fitness(record)

    def record_use(self, **kwargs) -> None:
        self.skill_spec.statistics.record_use(**kwargs)

    def record_result(self, success: bool, **kwargs) -> None:
        self.skill_spec.statistics.record_result(success, **kwargs)

    def bump_version(self, parent_id: "str | None" = None) -> int:
        self.lineage["version"] = int(self.lineage.get("version", 0)) + 1
        if parent_id is not None:
            self.lineage["parent"] = parent_id
        return self.lineage["version"]


class RiskSkillBank:
    """Collection of RiskSkills + the two agent operations that act on it.

    provider : "instance" | "prototype" | "codebook"
    """

    provider: str = "base"
    schema_version: int = SCHEMA_VERSION

    # -- Agent1: abductive risk generation -----------------------------------
    def abduce(self, scene_feats, state) -> RiskSkill:
        """Given scene V-JEPA features + ego state, return the most likely
        grounded risk skill for this observation."""
        raise NotImplementedError

    # -- Agent3: reflective evolution ----------------------------------------
    def reflect_update(self, fitness_records: list) -> "RiskSkillBank":
        """Consume per-skill fitness (ignite / gate-accept / PDMS·EPDMS slice Δ /
        virtual collision·TTC), reflect on failures, return an updated bank
        (may be self, mutated in place, with bumped versions)."""
        raise NotImplementedError

    # -- persistence ----------------------------------------------------------
    def save(self, path):
        raise NotImplementedError

    @classmethod
    def load(cls, path) -> "RiskSkillBank":
        raise NotImplementedError

    # -- shared io helpers ----------------------------------------------------
    @staticmethod
    def _write_json(path, payload: dict):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    @staticmethod
    def _read_json(path) -> dict:
        return json.loads(Path(path).read_text())

    @staticmethod
    def dispatch_load(path) -> "RiskSkillBank":
        """Load any bank file by reading its `provider` tag and dispatching to
        the right implementation. Keeps downstream code provider-agnostic."""
        payload = RiskSkillBank._read_json(path)
        provider = payload.get("provider", "instance")
        if provider == "instance":
            from arbwam.skills.impl_instance import InstanceBank
            return InstanceBank.load(path)
        if provider == "prototype":
            from arbwam.skills.impl_prototype import PrototypeBank
            return PrototypeBank.load(path)
        if provider == "codebook":
            from arbwam.skills.impl_codebook import CodebookBank
            return CodebookBank.load(path)
        raise ValueError(f"unknown provider {provider!r} in {path}")


def conditions_from_skills(skills: list, device=None):
    """Turn a list of RiskSkill into rollout inputs, homogeneous per bank.

    Returns (texts, cond_embed):
      * text banks  -> texts is the per-sample hypothesis text, cond_embed=None
      * codebook    -> cond_embed is (B, n_skill, d), texts are dummy placeholders
    A single bank yields one carrier for every skill, so we branch on the first.
    """
    import torch as _torch
    conds = [s.to_condition() for s in skills]
    if conds and conds[0].is_embed:
        embed = _torch.stack([c.embed for c in conds], dim=0)
        if device is not None:
            embed = embed.to(device)
        return ["" for _ in conds], embed
    return [c.text or "" for c in conds], None
