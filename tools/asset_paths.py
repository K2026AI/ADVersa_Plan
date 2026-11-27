import argparse
import os
from pathlib import Path


PLANNER_ASSET = 'weights/planner.ckpt'


def resolve_planner(root, checkpoint=None):
    checkpoint = checkpoint or os.environ.get('PLANNER_CKPT')
    if checkpoint:
        return Path(checkpoint).expanduser().resolve()
    root = Path(root).resolve()
    canonical = root / PLANNER_ASSET
    if canonical.is_file():
        return canonical
    candidates = sorted(path for path in (root / 'weights').glob('*.ckpt') if path.is_file())
    if len(candidates) > 1:
        names = ', '.join(path.name for path in candidates)
        raise ValueError(f'Multiple planner checkpoints found: {names}. Set PLANNER_CKPT explicitly.')
    return candidates[0] if candidates else canonical


def main():
    parser = argparse.ArgumentParser(description='Resolve the planner checkpoint independently of its version suffix')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        print(resolve_planner(args.root))
    except ValueError as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
