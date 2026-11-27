import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(root):
    totals = Counter()
    reasons = Counter()
    sources = Counter()
    children = set()
    for path in sorted(root.glob('shard_*/memory/reflection_*.json')):
        for record in json.loads(path.read_text()):
            if record.get('child'):
                children.add((path.parent.parent.name, record['child']))
    tokens = []
    for path in sorted(root.glob('shard_*/gate.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            tokens.append(row['eval_token'])
            totals['risk_forward_executed'] += bool(row.get('signals', {}).get('risk_forward_executed'))
            totals['trajectory_changed'] += bool(row.get('inject'))
            reused = (path.parent.name, row.get('skill_id')) in children
            totals['derived_child_retrieved'] += reused
            totals['trajectory_changed_using_child'] += reused and bool(row.get('inject'))
            reasons[row.get('gate_reason')] += 1
            sources[row.get('select_source')] += 1
    for path in sorted(root.glob('shard_*/memory/adaptation_status.json')):
        status = json.loads(path.read_text())
        for key, value in status.get('ttt_stats', {}).items():
            totals[f'ttt_{key}'] += value
        for key in ['publications', 'new_prevention_children']:
            totals[f'memory_{key}'] += status.get('memory', {}).get(key, 0)
        totals['targeted_skips'] += status.get('targeted_skips', 0)
    expected = set(json.loads((root / 'manifest.json').read_text())['expected_tokens'])
    return {'counts': dict(totals), 'gate_reasons': dict(reasons), 'selection_sources': dict(sources),
            'exact_token_coverage': len(tokens) == len(set(tokens)) and set(tokens) == expected,
            'scenes': len(tokens), 'all_required_mechanisms_active': all(totals[key] > 0 for key in [
                'risk_forward_executed', 'trajectory_changed', 'ttt_steps',
                'memory_publications', 'memory_new_prevention_children'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = summarize(args.output)
    (args.output / 'activity.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

