import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def simulator_identity(root):
    return {name: digest(Path(root) / name) for name in (
        "sim/utils/sim_utils.py", "sim/hugsim_env/envs/hug_sim.py")}


def hardware_family(hardware):
    return (hardware.get("cpu"), sorted(
        (gpu["name"], gpu["cc"]) for gpu in hardware.get("gpus", [])))


def check_resume(path, manifest, scenarios, trusted_result):
    path = Path(path)
    previous_bytes = path.read_bytes()
    previous = json.loads(previous_bytes)
    if previous == manifest:
        return
    changed = {key for key in previous.keys() | manifest.keys()
               if previous.get(key) != manifest.get(key)}
    same_hardware = hardware_family(previous.get("hardware", {})) == hardware_family(manifest.get("hardware", {}))
    if changed - {"hardware"} or not same_hardware:
        raise ValueError(f"resume protocol differs: {path}; changed={sorted(changed)}; use a new SUITE_ROOT")
    previous_hash = hashlib.sha256(previous_bytes).hexdigest()
    current_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    archive = path.parent / "protocol_migrations"
    archive.mkdir(exist_ok=True)
    backup = archive / f"{previous_hash}.original.json"
    if not backup.exists():
        backup.write_bytes(previous_bytes)
    retained = [f"{scenario.dataset}/{scenario.directory}" for scenario in scenarios
                if trusted_result(path.parent / f"{scenario.dataset}_ltf" / scenario.directory,
                                  manifest["mode"])[0]]
    audit = {"migration_kind": "replacement_equivalent_hardware", "changed_fields": sorted(changed),
             "previous_manifest": str(backup), "previous_manifest_sha256": previous_hash,
             "new_manifest": manifest, "retained_trusted_episodes": retained, "n_retained": len(retained)}
    target = archive / f"{previous_hash}--{current_hash}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(audit, indent=2) + "\n")
    temporary.replace(target)
    print(f"[resume] retained={len(retained)}; migration={target}", flush=True)
