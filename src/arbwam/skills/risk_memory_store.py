"""Single runtime owner of crash memory, with compare-and-swap publication."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from arbwam.skills.base import RiskSkillBank


class RiskMemoryStore:
    def __init__(self, bank, output_dir=None):
        self._bank = bank
        self._version = int(getattr(bank, "version", 0))
        self._lock = threading.RLock()
        self.output_dir = Path(output_dir) if output_dir else None
        self._history = {self._version: copy.deepcopy(bank)}
        if self.output_dir:
            self.atomic_save(bank, self.output_dir / f"risk_memory_v{self._version}.json")
            self.atomic_save(bank, self.output_dir / "risk_memory_live.json")

    @classmethod
    def load(cls, path, output_dir=None):
        payload = json.loads(Path(path).read_text())
        if payload.get("provider") == "instance":
            from arbwam.skills.corpus import AccidentCorpus
            from arbwam.skills.impl_instance import InstanceBank
            bank = InstanceBank.load(path, corpus=AccidentCorpus.load())
        else:
            bank = RiskSkillBank.dispatch_load(path)
        return cls(bank, output_dir)

    @contextmanager
    def read(self):
        # Resolve text and its version inside the same critical section.
        with self._lock:
            yield self._bank, self._version

    def candidate(self):
        with self._lock:
            return copy.deepcopy(self._bank), self._version

    @property
    def version(self):
        with self._lock:
            return self._version

    @staticmethod
    def digest(bank):
        payload = getattr(bank, "prototypes", getattr(bank, "key_state", None))
        if payload is None:
            return ""
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def atomic_save(bank, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        os.close(fd)
        try:
            bank.save(name)
            with open(name, "rb") as stream:
                os.fsync(stream.fileno())
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)

    def publish(self, candidate, expected_version, reason="", feedback_source="proxy"):
        with self._lock:
            if expected_version != self._version:
                return False
            candidate = copy.deepcopy(candidate)
            next_version = self._version + 1
            candidate.version = next_version
            if self.output_dir:
                snapshot = self.output_dir / f"risk_memory_v{next_version}.json"
                audit = self.output_dir / "audit.jsonl"
                # Live is the commit point. Audit failures must never expose a
                # candidate to a disk reader while selectors still use the seed.
                with audit.open("a+") as stream:
                    stream.seek(0, os.SEEK_END)
                    offset = stream.tell()
                    try:
                        self.atomic_save(candidate, snapshot)
                        stream.write(json.dumps({"version": next_version,
                        "parent_version": self._version, "reason": reason,
                        "feedback_source": feedback_source,
                        "timestamp": time.time(),
                        "content_hash": self.digest(candidate)}) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        self.atomic_save(candidate, self.output_dir / "risk_memory_live.json")
                    except Exception:
                        stream.seek(offset)
                        stream.truncate()
                        stream.flush()
                        if snapshot.exists():
                            snapshot.unlink()
                        raise
            self._bank = candidate
            self._version = next_version
            self._history[next_version] = copy.deepcopy(candidate)
            # Disk snapshots retain the full audit; bound runtime RAM.
            while len(self._history) > 8:
                del self._history[min(self._history)]
            return True

    def rollback(self, target_version):
        with self._lock:
            candidate = self._history.get(int(target_version))
            if candidate is None and self.output_dir:
                path = self.output_dir / f"risk_memory_v{int(target_version)}.json"
                if path.exists():
                    candidate = self.load(path)._bank
            if candidate is None:
                return False
            # Rollback is itself a new revision, never reuse a stale version.
            return self.publish(copy.deepcopy(candidate), self._version,
                                reason=f"rollback_to:{target_version}")

    def save(self, path):
        with self._lock:
            self.atomic_save(self._bank, path)
