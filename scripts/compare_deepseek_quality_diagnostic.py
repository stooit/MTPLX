#!/usr/bin/env python3
"""Compare task outcomes and tokens without turning a diagnostic into admission."""
import argparse
import json
from pathlib import Path


def compare(baseline, candidate):
    old = {r['task_id']: r for r in baseline['records']}
    records = candidate if isinstance(candidate, list) else candidate['records']
    assert len({r['task_id'] for r in records}) == len(records)
    groups = {}
    changes = []
    for r in records:
        ref = old[r['task_id']]
        assert r['prompt_ids'] == ref['prompt_ids'], r['task_id']
        group = 'prompt_below128' if len(r['prompt_ids']) < 128 else 'prompt_atleast128'
        g = groups.setdefault(group, dict(completed=0, baseline_passed=0,
                                         candidate_passed=0, identical_tokens=0))
        g['completed'] += 1
        g['baseline_passed'] += int(ref['test']['passed'])
        g['candidate_passed'] += int(r['test']['passed'])
        g['identical_tokens'] += int(r['output_ids'] == ref['output_ids'])
        if ref['test']['passed'] != r['test']['passed']:
            changes.append(dict(task_id=r['task_id'],
                                baseline_passed=ref['test']['passed'],
                                candidate_passed=r['test']['passed']))
    return dict(diagnostic_only=True, completed=len(records), total=len(old),
                complete=len(records) == len(old), groups=groups,
                changed_pass_outcomes=changes,
                scope='Same task prompts required; greedy output identity and functional outcomes. '
                      'Prompt-length buckets are eligibility proxies, not actual kernel counters. '
                      'No numerical gate waiver, promotion, standard leaderboard score, '
                      'long-context quality claim or performance claim.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = compare(json.loads(args.baseline.read_text()),
                     json.loads(args.candidate.read_text()))
    text = json.dumps(result, indent=2)+'\n'
    if args.output:
        args.output.write_text(text)
    print(text, end='')
