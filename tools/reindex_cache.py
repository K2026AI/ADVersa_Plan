import argparse
import csv
from pathlib import Path


parser = argparse.ArgumentParser(description='Create a new index for relocated public metric caches; originals are unchanged.')
parser.add_argument('cache', type=Path)
parser.add_argument('index_directory', type=Path)
args = parser.parse_args()
paths = sorted(args.cache.resolve().rglob('metric_cache.pkl'))
if not paths or len({path.parent.name for path in paths}) != len(paths):
    raise ValueError('cache is empty or contains duplicate scene tokens')
metadata = args.index_directory / 'metadata'
metadata.mkdir(parents=True, exist_ok=False)
with (metadata / 'metric_cache.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(['file_name'])
    writer.writerows([[str(path)] for path in paths])
print(f'{len(paths)} tokens indexed. Set METRIC_CACHE={args.index_directory.resolve()}')

