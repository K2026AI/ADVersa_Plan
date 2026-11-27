import argparse
import getpass
import hashlib
import os
from pathlib import Path
import time
import zipfile


def upload_files(root):
    archive = root / 'assets/assets.zip'
    if not archive.is_file():
        raise FileNotFoundError(archive)
    with zipfile.ZipFile(archive) as bundle:
        damaged = bundle.testzip()
        if damaged:
            raise ValueError(f'Damaged ZIP entry: {damaged}')
    weights = sorted(path for path in (root / 'weights').rglob('*')
                     if path.is_file() and not any(part.startswith('.') for part in path.relative_to(root).parts))
    if not weights:
        raise ValueError(f'No weight files found in {root / "weights"}')
    return [archive, *weights]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def remote_files(api, repo_id, revision, cookies):
    return {record['Path']: record for record in api.get_model_files(
        repo_id, revision=revision, recursive=True, use_cookies=cookies)}


def matches(record, size, digest):
    return (record is not None and record.get('Size') == size
            and record.get('Sha256', '').lower() == digest)


def main():
    parser = argparse.ArgumentParser(description='Upload the asset ZIP and weights to ModelScope, then verify SHA256')
    parser.add_argument('--repo-id', default='wwwlileilei/ADVersaPlan')
    parser.add_argument('--revision', default='master')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--retries', type=int, default=3)
    parser.add_argument('--dry-run', action='store_true', help='Check and print the file list without network access')
    args = parser.parse_args()
    if args.retries < 1:
        parser.error('--retries must be positive')
    root = args.root.expanduser().resolve()
    files = upload_files(root)
    for path in files:
        print(f'{path.relative_to(root)}  {path.stat().st_size:,} bytes', flush=True)
    print(f'Total: {sum(path.stat().st_size for path in files) / 1024**3:.2f} GiB -> {args.repo_id}', flush=True)
    if args.dry_run:
        print('Local checks passed; no files uploaded.')
        return
    try:
        from modelscope.hub.api import HubApi
    except ImportError:
        parser.exit(1, 'Install the upload SDK first: pip install modelscope==1.30.0\n')
    token = os.environ.get('MODELSCOPE_API_TOKEN') or getpass.getpass('ModelScope access token (hidden): ')
    if not token:
        parser.exit(1, 'A ModelScope access token is required.\n')
    api = HubApi()
    cookies = api.get_cookies(access_token=token, cookies_required=True)
    remote = remote_files(api, args.repo_id, args.revision, cookies)
    expected = {}
    for path in files:
        name = path.relative_to(root).as_posix()
        size = path.stat().st_size
        print(f'Hashing {name} ...', flush=True)
        digest = sha256(path)
        expected[name] = (size, digest)
        for attempt in range(1, args.retries + 1):
            try:
                if attempt > 1:
                    remote = remote_files(api, args.repo_id, args.revision, cookies)
                if matches(remote.get(name), size, digest):
                    print(f'Already verified: {name}', flush=True)
                    break
                api.upload_file(path_or_fileobj=str(path), path_in_repo=name,
                                repo_id=args.repo_id, token=token, revision=args.revision,
                                commit_message=f'Upload {name}', buffer_size_mb=8,
                                tqdm_desc=f'Uploading {name}')
                remote = remote_files(api, args.repo_id, args.revision, cookies)
                if not matches(remote.get(name), size, digest):
                    raise ValueError(f'Remote size/SHA256 mismatch: {name}')
                print(f'Uploaded and verified: {name}', flush=True)
                break
            except Exception as error:
                message = str(error).replace(token, '[redacted]')
                print(f'Attempt {attempt}/{args.retries} failed for {name}: {message}', flush=True)
                if attempt == args.retries:
                    raise SystemExit('Upload incomplete. Rerun this command to skip files already verified.') from None
                time.sleep(5)
    remote = remote_files(api, args.repo_id, args.revision, cookies)
    for name, (size, digest) in expected.items():
        if not matches(remote.get(name), size, digest):
            raise SystemExit(f'Final verification failed: {name}')
    print(f'All {len(expected)} files verified: https://modelscope.cn/models/{args.repo_id}/files', flush=True)


if __name__ == '__main__':
    main()
