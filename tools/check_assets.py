import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='Check downloaded ADVersa-Plan model and asset files')
    parser.add_argument('profile', choices=['null', 'reflection', 'all'])
    parser.add_argument('--sha256', action='store_true', help='Read every selected file and verify its hash')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    inventory = json.loads((root / 'configs/asset_checksums.json').read_text())
    selected = {}
    for name, record in inventory.items():
        required = name == 'weights/planner_r27.ckpt'
        if args.profile == 'reflection':
            required |= name.startswith(('weights/', 'assets/crash_memory/', 'assets/crash_annotations/'))
        if args.profile == 'all':
            required = True
        if required:
            selected[name] = record
    for name, record in selected.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != record['bytes']:
            raise SystemExit(f'Missing or incomplete asset: {path}. Restore the separate model/asset bundle.')
        if args.sha256:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
            if digest.hexdigest() != record['sha256']:
                raise SystemExit(f'Asset checksum mismatch: {path}')
    print(f'Assets ready: {len(selected)} files for {args.profile}; SHA256 checked={args.sha256}')


if __name__ == '__main__':
    main()
