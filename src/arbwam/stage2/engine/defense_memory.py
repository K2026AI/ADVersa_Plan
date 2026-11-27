"""Paired real-crash evidence and prevention-only memory evolution."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from arbwam.stage2.engine.atomic_artifacts import atomic_json
from arbwam.stage2.engine.defense_policy import digest, json_object


def pair_evidence(payload, corpus, limit=4):
    result = copy.deepcopy(payload)
    if result.get("provider") != "prototype":
        raise ValueError("defense suite requires prototype risk memory")
    repaired = 0
    for proto in result["prototypes"]:
        records = [corpus.by_sid[sid] for sid in proto.get("evidence_sids", [])
                   if sid in corpus.by_sid and corpus.by_sid[sid].causal
                   and corpus.by_sid[sid].prevention]
        records.sort(key=lambda r: (r.causal != proto.get("causal"), r.sid))
        evidence, seen = [], set()
        for rec in records:
            signature = (rec.causal, rec.prevention)
            if signature in seen:
                continue
            seen.add(signature)
            evidence.append({"sid": rec.sid, "causal": rec.causal,
                             "prevention": rec.prevention,
                             "actor": rec.primary_actor, "intention": rec.primary_intention})
            if len(evidence) >= limit:
                break
        proto["defense_evidence"] = evidence
        # Do not rewrite canonical/causal: the completed Stage1 distribution
        # stays fixed. Suggestions are always linked to one real crash record.
        if evidence and evidence[0]["causal"] == proto.get("causal"):
            proto["original_prevention"] = proto.get("prevention", "")
            proto["prevention"] = evidence[0]["prevention"]
            repaired += int(proto["original_prevention"] != proto["prevention"])
        proto["risk_condition_sha256"] = digest(proto.get("canonical") or proto.get("causal", ""))
        if proto.get("skill_spec"):
            proto["skill_spec"]["verifier"] = [proto.get("prevention", "")]
    result.setdefault("metadata", {}).update({
        "name": "risk memory", "defense_schema": "ego_defense_v1",
        "evidence_pairing": "same_source_sid", "prevention_repaired": repaired,
        "stage1_risk_description_frozen": True})
    return result


def reflect_prevention(llm, proto, feedback, source):
    if source not in {"navtrain_validation", "observed_proxy"}:
        raise ValueError("test official scores may not update risk memory")
    evidence = proto.get("defense_evidence", [])
    if not evidence:
        return None, {"rejected": "no_paired_evidence"}
    prompt = (
        "You are RCPlaner's abductive reflection agent. Improve the EGO prevention "
        "advice for the supported mechanism. Keep the crash cause and risk description "
        "unchanged. Use ONLY the paired real-crash evidence and supplied feedback. "
        "Advice for other drivers is not automatically executable by ego. Do not "
        "invent observed collisions, lane geometry, coordinates or successful outcomes. "
        "For observed_proxy feedback explicitly treat this as a planning proxy, NOT "
        "a real crash observation. Give context-dependent, bounded defensive advice; "
        "do not prescribe blanket braking. Return ONLY JSON: evidence_sid (provided "
        "sid), new_prevention (40..900 characters), confidence (0..1), "
        "reason (cause -> feedback -> revised ego prevention).\n"
        + json.dumps({"causal": proto.get("causal"), "risk": proto.get("canonical"),
                      "prevention": proto.get("prevention"), "evidence": evidence,
                      "feedback_source": source, "feedback": feedback}, ensure_ascii=True))
    answer = llm.chat(prompt, max_new_tokens=384)
    obj = json_object(answer)
    audit = {"prompt_sha256": digest(prompt), "raw_response": answer, "source": source}
    text = str(obj.get("new_prevention", "")).strip()
    sid = str(obj.get("evidence_sid", ""))
    try:
        confidence = float(obj.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0
    if (sid not in {str(e["sid"]) for e in evidence} or not 40 <= len(text) <= 900
            or not .5 <= confidence <= 1 or not str(obj.get("reason", "")).strip()
            or text == proto.get("prevention")):
        return None, {**audit, "rejected": "invalid_or_unchanged_reflection"}
    return {"prevention": text, "evidence_sid": sid,
            "confidence": confidence, "reason": obj["reason"]}, audit


def derive_prevention(bank, parent_id, revision, source, max_entries=1536):
    parent = next((p for p in bank.prototypes if p["id"] == parent_id), None)
    if parent is None or len(bank.prototypes) >= max_entries:
        return None
    child = copy.deepcopy(parent)
    child["prevention"] = revision["prevention"]
    signature = bank.hypothesis_fingerprint(child)
    if any(bank.hypothesis_fingerprint(p) == signature for p in bank.prototypes):
        return None
    child["id"] = bank._child_id(parent_id)
    child["derived_from"] = parent_id
    child["lineage"] = {"parent": parent_id,
                        "version": int(parent.get("lineage", {}).get("version", 0)) + 1,
                        "fitness_log": []}
    child["feedback_source"] = source
    child["reflection"] = revision
    child["proxy_outcomes"] = {"accepted": 0, "rejected": 0}
    child.pop("quarantined", None)
    child.pop("quarantine_reason", None)
    if child.get("skill_spec"):
        child["skill_spec"]["verifier"] = [revision["prevention"]]
        child["skill_spec"]["statistics"] = {}
    assert child.get("canonical") == parent.get("canonical")
    assert child.get("causal") == parent.get("causal")
    bank.prototypes.append(child)
    bank._reindex()
    return child["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "reflect"))
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--feedback")
    ap.add_argument("--max-reflections", type=int, default=16)
    args = ap.parse_args()
    if args.mode == "prepare":
        from arbwam.skills.corpus import AccidentCorpus
        result = pair_evidence(json.loads(Path(args.input).read_text()), AccidentCorpus.load())
        atomic_json(args.output, result)
        print(json.dumps({"output": args.output, "entries": len(result["prototypes"]),
                          "prevention_repaired": result["metadata"]["prevention_repaired"],
                          "evidence_pairing": "same_source_sid",
                          "stage1_risk_description_frozen": True}), flush=True)
        return
    from arbwam.skills.base import RiskSkillBank, update_spec_statistics
    from arbwam.skills.build_skill_bank import QwenText
    bank = RiskSkillBank.dispatch_load(args.input)
    feedback = json.loads(Path(args.feedback).read_text())
    llm = QwenText()
    audit = []
    for sid, stats in sorted(feedback.items(), key=lambda pair: pair[1].get("pdms_delta", 0)):
        proto = next((p for p in bank.prototypes if p["id"] == sid), None)
        if proto is None:
            continue
        proto["skill_spec"] = update_spec_statistics(proto.get("skill_spec"), stats).to_dict()
        if proto.get("derived_from") and stats.get("n", 0) >= 12 and stats.get("pdms_delta", 0) < -.002:
            proto["quarantined"] = True
            proto["quarantine_reason"] = "negative_navtrain_validation_feedback"
        needs_reflection = (stats.get('pdms_delta', 0) < -.002
                            or stats.get('mean_selected_pdms', 1) < .9
                            or stats.get('failure_rate', 0) > 0)
        if len(audit) >= args.max_reflections or stats.get("n", 0) < 3 or not needs_reflection:
            continue
        revision, record = reflect_prevention(llm, proto, stats, "navtrain_validation")
        if revision:
            record["child"] = derive_prevention(bank, sid, revision, "navtrain_validation")
        audit.append({"skill_id": sid, **record})
    bank.version += 1
    from arbwam.skills.risk_memory_store import RiskMemoryStore
    RiskMemoryStore.atomic_save(bank, args.output)
    atomic_json(str(args.output) + ".reflection.json", audit)
    print(f"[reflection] entries={len(bank.prototypes)} attempted={len(audit)}", flush=True)


if __name__ == "__main__":
    main()
