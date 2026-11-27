import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile


ASSET_DIRECTORIES = {'crash_memory', 'crash_annotations', 'ego_risk_trajectories'}


def extract_assets(archive_path, root):
    inventory = json.loads((root / 'configs/asset_checksums.json').read_text())
    expected = {name: record for name, record in inventory.items() if name.startswith('assets/')}
    asset_root = (root / 'assets').resolve()
    with zipfile.ZipFile(archive_path) as archive:
        selected = {}
        for entry in archive.infolist():
            if entry.is_dir() or PurePosixPath(entry.filename).name == '.gitkeep':
                continue
            parts = PurePosixPath(entry.filename).parts
            if '..' in parts or '\\' in entry.filename:
                raise ValueError(f'Invalid archive path: {entry.filename}')
            offset = next((index for index, part in enumerate(parts) if part in ASSET_DIRECTORIES), None)
            if offset is None:
                raise ValueError(f'Unrecognized asset path: {entry.filename}')
            name = 'assets/' + '/'.join(parts[offset:])
            if name not in expected or name in selected:
                raise ValueError(f'Unexpected or duplicate asset: {name}')
            selected[name] = entry
        missing = expected.keys() - selected.keys()
        if missing:
            raise ValueError(f'Archive is missing {len(missing)} required files; first: {min(missing)}')
        for name, entry in selected.items():
            record = expected[name]
            if entry.file_size != record['bytes']:
                raise ValueError(f'Asset size mismatch: {name}')
            data = archive.read(entry)
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'Asset checksum mismatch: {name}')
            destination = (root / name).resolve()
            if not destination.is_relative_to(asset_root):
                raise ValueError(f'Asset destination escapes the assets directory: {name}')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
    print(f'Extracted and SHA256-verified {len(selected)} assets into {asset_root}')


def main():
    parser = argparse.ArgumentParser(description='Restore assets.zip, including archives with a server directory prefix')
    parser.add_argument('archive', nargs='?', type=Path)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    extract_assets(args.archive or root / 'assets/assets.zip', root)


if __name__ == '__main__':
    main()
