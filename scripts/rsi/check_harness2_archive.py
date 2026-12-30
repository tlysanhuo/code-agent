"""Audit a prepared Harness² archive against the real SWE attempts, without calling a model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

from harness2.core import runmark
from harness2_archive import ROOT, save


def patch_paths(path):
    result = subprocess.run(['git', 'apply', '--numstat', '-z', '-'], input=path.read_bytes(),
                            cwd=ROOT, capture_output=True, check=True)
    return {record.split(b'\t', 2)[2] for record in result.stdout.split(b'\0') if record}


def check(plan_dir, archive):
    plan_file = plan_dir / 'plan.json'
    plan = json.loads(plan_file.read_text())
    contrasts = json.loads((plan_dir / 'contrasts.json').read_text())
    groups, totals, relations = {}, Counter(), {}
    for group in plan['groups']:
        batch = plan_dir / group['label']
        public = batch / 'context'
        assert runmark.inputs_fingerprint((batch / 'MISSION.md').read_text(), public) == group['input']
        allowed = {'task.md'}
        for task in group['tasks']:
            assert task not in groups
            groups[task] = group['label']
            for trace in (archive / task / 'rollouts').glob('*.md'):
                for folder in ('rollouts', 'deliverables'):
                    name = f'{folder}/{task}--{trace.name}'
                    allowed.add(name)
                    assert (public / name).read_bytes() == (archive / task / folder / trace.name).read_bytes(), name
            if task not in contrasts:
                continue
            pair = contrasts[task]
            passed, = set(pair['resolved']).intersection(pair['read_first'])
            failed, = set(pair['unresolved']).intersection(pair['read_first'])
            assert sorted([passed, failed]) == pair['read_first']
            assert ('Read together first: ' + ', '.join(task + '--' + arm for arm in pair['read_first'])) in (public / 'task.md').read_text()
            if pair['both_nonempty']:
                won, lost = (patch_paths(archive / task / 'deliverables' / (arm + '.md')) for arm in (passed, failed))
                assert won and lost
                relations[task] = ('same_files' if won == lost else 'resolved_strict_superset' if won > lost else
                                   'unresolved_strict_superset' if won < lost else 'neither_contains_other')
        assert {p.relative_to(public).as_posix() for p in public.rglob('*') if p.is_file()} == allowed
        assert len(allowed) == 1 + 2 * group['traces']
        totals['traces'] += group['traces']
    cohorts = {name: set(ids) for name, ids in plan['cohorts'].items()}
    assert cohorts['no-history'].isdisjoint(cohorts['frozen-dev']) and all(set(groups).isdisjoint(ids) for ids in cohorts.values())
    assert set(contrasts) <= set(groups) and len(contrasts) == plan['mixed_tasks']
    return {'plan_sha256': hashlib.sha256(plan_file.read_bytes()).hexdigest(), 'batch_count': len(plan['groups']),
            'issues': len(groups), 'trace_patch_pairs_matched_to_source': totals['traces'],
            'unreadable_attempts': plan['unreadable_attempts'], 'contrasting_issues': len(contrasts),
            'contrast_with_two_nonempty_patches': len(relations), 'paired_changed_path_sets': dict(Counter(relations.values())),
            'scope': 'One outcome-discordant pair per issue, preferring two nonempty patches. Path sets are not behavior or causal attribution.',
            'cohorts': {name: len(ids) for name, ids in cohorts.items()}, 'editor_calls_in_this_audit': 0,
            'path_comparison_by_issue': relations}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=ROOT / 'runtime/harness2/full-input/swegym-2438/contexts')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = check(args.plan, args.archive)
    save(args.out, report)
    print(json.dumps({key: value for key, value in report.items() if key != 'path_comparison_by_issue'}))
