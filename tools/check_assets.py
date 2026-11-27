import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asset_paths import PLANNER_ASSET, resolve_planner


def main():
    parser = argparse.ArgumentParser(description='Check downloaded ADVersa-Plan model and asset files')
    parser.add_argument('profile', choices=['null', 'reflection', 'all'])
    parser.add_argument('--sha256', action='store_true', help='Read every selected file and verify its hash')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    inventory = json.loads((root / 'configs/asset_checksums.json').read_text())
    planner = resolve_planner(root)
    selected = {}
    for name, record in inventory.items():
        required = name == PLANNER_ASSET
        if args.profile == 'reflection':
            required |= name.startswith(('weights/', 'assets/crash_memory/', 'assets/crash_annotations/'))
        if args.profile == 'all':
            required = True
        if required:
            selected[name] = record
    for name, record in selected.items():
        path = planner if name == PLANNER_ASSET else root / name
        if not path.is_file() or path.stat().st_size != record['bytes']:
            raise SystemExit(f'Missing or incomplete asset: {path}. Restore the separate model/asset bundle.')
        if args.sha256:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != record['sha256']:
                raise SystemExit(f'Asset checksum mismatch: {path}')
    print(f'Planner checkpoint: {planner}')
    print(f'Assets ready: {len(selected)} files for {args.profile}; SHA256 checked={args.sha256}')


if __name__ == '__main__':
    main()
