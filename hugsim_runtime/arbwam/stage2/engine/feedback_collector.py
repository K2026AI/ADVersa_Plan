"""Thread-safe feedback collector for online inference-time bank evolution.

Records per-frame推理 results into a sliding-window buffer keyed by
(actor, intention) skill pairs.  The buffer is consumed by OnlineBankAdaptor
to decide whether to trigger lightweight reflection + bank update.

Design constraints:
  * Zero-copy record append (single lock acquisition per frame).
  * Sliding window per key (default last 300 records) to bound memory.
  * Periodic async quality check (every 20 records per key).
  * Appends to ExperienceMemory (disk) on each flush so cross-session
    aggregation works even if the process crashes mid-run.

Not a standalone CLI — imported by OnlineBankAdaptor and risk_dit_online_agent.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# ------------------------------------------------------------------ dataclass
@dataclass
class FrameRecord:
    token: str
    actor: str
    intention: str
    skill_id: str
    ignited: bool
    inject: bool
    gate_reason: str
    confidence: float
    risk_peak: float
    # Proxy outcome label. NAVSIM never reveals whether the executed trajectory
    # collided, so this is DERIVED from quantities observable inside the frame
    # (see ``derive_outcome``) rather than read from ground truth.
    outcome: str          # "safe" | "collision" | "near_miss" | "low_progress" | "unknown"
    progress_ratio: float = 1.0
    mean_shift: float = 0.0
    min_clearance: float = 0.0
    ts: float = field(default_factory=time.time)
    feedback_source: str = "inference_proxy"
    bank_version: int = 0
    scene_context: dict = field(default_factory=dict)


# Outcome labels that count as a failure for the reflection trigger.
FAILURE_OUTCOMES = ("collision", "near_miss", "low_progress")


def derive_outcome(
    *,
    ignited: bool,
    min_clearance: float,
    progress_ratio: float,
    risk_peak: float,
    inject: bool = False,
    min_clearance_floor: float = 0.75,
    near_miss_factor: float = 2.0,
    progress_floor: float = 0.75,
    weak_risk_floor: float = 0.15,
) -> str:
    """Label one frame from signals that are observable at inference time.

    NAVSIM is open-loop and hands the agent no execution result, so an honest
    feedback signal has to come from the geometry the agent already computed:
    the clearance between the injected plan and the Stage-1 imagined risk body,
    plus how much progress the injected plan preserved. A non-ignited frame is
    unknown, not evidence of failure. These are proxies, never real crashes.
    """
    if not ignited or not all(math.isfinite(x) for x in (min_clearance, progress_ratio, risk_peak)):
        return "unknown"
    if min_clearance <= 0.0:
        return "collision"
    if min_clearance < min_clearance_floor:
        return "collision" if min_clearance < min_clearance_floor / near_miss_factor else "near_miss"
    if progress_ratio < progress_floor:
        return "low_progress"
    if risk_peak < weak_risk_floor:
        return "low_progress"
    return "safe"


# ------------------------------------------------------------------ collector
class FeedbackCollector:
    """Sliding-window, per-key feedback buffer with async quality checks."""

    def __init__(
        self,
        memory_path: str,
        window_size: int = 300,
        check_interval: int = 20,
        failure_threshold: float = 0.30,
        confidence_floor: float = 0.25,
        risk_peak_floor: float = 0.15,
    ):
        self.window_size = int(window_size)
        self.check_interval = int(check_interval)
        self.failure_threshold = float(failure_threshold)
        self.confidence_floor = float(confidence_floor)
        self.risk_peak_floor = float(risk_peak_floor)

        self._buffer: Dict[str, List[FrameRecord]] = defaultdict(list)
        self._lock = threading.RLock()
        self._memory_path = Path(memory_path)
        self._memory_path.parent.mkdir(parents=True, exist_ok=True)

        # Per-key counters for periodic quality checks
        self._last_check_count: Dict[str, int] = defaultdict(int)

        # Trigger events (set by record(), consumed by adaptor)
        self._pending_triggers: List[dict] = []
        self._trigger_lock = threading.Lock()

        # Load existing history
        self._load_history()

    # ------------------------------------------------------------------ io
    def _load_history(self) -> None:
        """Load previous rounds' records from disk (append-only memory file)."""
        if not self._memory_path.exists():
            return
        try:
            for line in self._memory_path.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                rec = FrameRecord(
                    token=d.get("token", ""),
                    actor=d.get("actor", ""),
                    intention=d.get("intention", ""),
                    skill_id=d.get("skill_id", ""),
                    ignited=bool(d.get("ignited", False)),
                    inject=bool(d.get("inject", False)),
                    gate_reason=d.get("gate_reason", ""),
                    confidence=float(d.get("confidence", 0.0)),
                    risk_peak=float(d.get("risk_peak", 0.0)),
                    outcome=d.get("outcome", "unknown"),
                    progress_ratio=float(d.get("progress_ratio", 1.0)),
                    mean_shift=float(d.get("mean_shift", 0.0)),
                    ts=float(d.get("ts", time.time())),
                )
                rec.min_clearance = float(d.get("min_clearance", 0))
                rec.bank_version = int(d.get("bank_version", 0))
                rec.scene_context = d.get("scene_context", {})
                key = self._make_key(rec.actor, rec.intention, rec.skill_id)
                with self._lock:
                    self._buffer[key].append(rec)
                    # Trim to window size on load
                    self._buffer[key] = self._buffer[key][-self.window_size:]
        except (json.JSONDecodeError, OSError, KeyError):
            pass

    def _flush_to_disk(self, records: List[FrameRecord]) -> None:
        """Append records to the persistent memory file."""
        if not records:
            return
        with open(self._memory_path, "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ key helpers
    @staticmethod
    def _make_key(actor: str, intention: str, skill_id: str = "") -> str:
        pair = f"{actor}||{intention}"
        return f"{pair}||{skill_id}" if skill_id else pair

    @staticmethod
    def _stable_key(actor: str, intention: str, text_hash: str = "") -> str:
        return f"{actor}||{intention}||{text_hash}"

    # ------------------------------------------------------------------ public API
    def record(
        self,
        token: str,
        actor: str,
        intention: str,
        *,
        skill_id: str = "",
        ignited: bool = False,
        inject: bool = False,
        gate_reason: str = "",
        confidence: float = 0.0,
        risk_peak: float = 0.0,
        outcome: str = "unknown",
        progress_ratio: float = 1.0,
        mean_shift: float = 0.0,
        min_clearance: float = 0.0,
        bank_version: int = 0,
        scene_context: Optional[dict] = None,
    ) -> None:
        """Thread-safe: append one frame's result to the sliding window.

        ``outcome`` may be left as "unknown"; it is then derived from the
        observable geometry so callers cannot accidentally fabricate a label.
        """
        if outcome in ("", "unknown"):
            outcome = derive_outcome(
                ignited=ignited, inject=inject, min_clearance=min_clearance,
                progress_ratio=progress_ratio, risk_peak=risk_peak,
            )
        key = self._make_key(actor, intention, skill_id)
        rec = FrameRecord(
            token=token, actor=actor, intention=intention,
            skill_id=skill_id, ignited=ignited, inject=inject,
            gate_reason=gate_reason, confidence=confidence,
            risk_peak=risk_peak, outcome=outcome,
            progress_ratio=progress_ratio, mean_shift=mean_shift,
            min_clearance=min_clearance,
            bank_version=int(bank_version),
            scene_context=dict(scene_context or {}),
        )
        with self._lock:
            buf = self._buffer[key]
            buf.append(rec)
            if len(buf) > self.window_size:
                self._buffer[key] = buf[-self.window_size:]
            self._last_check_count[key] += 1
            self._flush_to_disk([rec])

            # Periodic quality check trigger
            if self._last_check_count[key] % self.check_interval == 0:
                trigger = self._check_key_quality(key)
                if trigger is not None:
                    with self._trigger_lock:
                        self._pending_triggers.append(trigger)

    def _check_key_quality(self, key: str) -> Optional[dict]:
        """Evaluate recent records for a key; return trigger dict or None."""
        recent = self._buffer.get(key, [])
        if len(recent) < self.check_interval:
            return None

        window = recent[-self.check_interval:]
        # "unknown" frames are ones where the risk never ignited; they carry no
        # evidence about the skill text, so they must not dilute the failure
        # rate in either direction.
        judged = [r for r in window if r.outcome != "unknown"]
        if len(judged) < max(3, self.check_interval // 4):
            return None
        n_fail = sum(1 for r in judged if r.outcome in FAILURE_OUTCOMES)
        failure_rate = n_fail / len(judged)

        avg_conf = sum(r.confidence for r in judged) / len(judged)
        avg_risk = sum(r.risk_peak for r in judged) / len(judged)

        triggers = []
        if failure_rate >= self.failure_threshold:
            triggers.append(f"high_failure_rate:{failure_rate:.2f}")
        if avg_conf <= self.confidence_floor:
            triggers.append(f"low_confidence:{avg_conf:.2f}")
        if avg_risk <= self.risk_peak_floor:
            triggers.append(f"weak_risk_signal:{avg_risk:.2f}")

        if not triggers:
            return None

        return {
            "key": self._make_key(recent[0].actor, recent[0].intention),
            "skill_id": recent[0].skill_id,
            "actor": recent[0].actor,
            "intention": recent[0].intention,
            "trigger_reasons": triggers,
            "recent_n": len(window),
            "failure_rate": failure_rate,
            "avg_confidence": avg_conf,
            "avg_risk_peak": avg_risk,
            "ts": time.time(),
        }

    def consume_triggers(self) -> List[dict]:
        """Drain pending quality-check triggers (thread-safe)."""
        with self._trigger_lock:
            triggers = list(self._pending_triggers)
            self._pending_triggers.clear()
        return triggers

    def get_recent(self, actor: str, intention: str, n: int = 30,
                   skill_id: str = "") -> List[FrameRecord]:
        """Return the last N records for a given skill key."""
        with self._lock:
            buf = [r for rows in self._buffer.values() for r in rows
                   if r.actor == actor and r.intention == intention
                   and (not skill_id or r.skill_id == skill_id)]
            return sorted(buf, key=lambda r: r.ts)[-n:]

    def get_all_keys(self) -> List[str]:
        """Return all skill keys currently in the buffer."""
        with self._lock:
            return list(self._buffer.keys())

    def summary(self) -> dict:
        """Return a compact summary of buffer state for logging."""
        with self._lock:
            total = sum(len(v) for v in self._buffer.values())
            keys = len(self._buffer)
        return {
            "total_records": total,
            "active_keys": keys,
            "pending_triggers": len(self._pending_triggers),
        }
