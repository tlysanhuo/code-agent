"""Prepare the full SWE-Gym inventory and real screening contexts for upstream Harness²."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import sys
from pathlib import Path

from harness2.core import context
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec, RunView

# The frozen SWE-Gym scripts use sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gym_prepare as gym
from audit_rsi_pairs import ROOT, ledger, session_path


def task_python(row):
    version, requirements = gym.requirements(row)
    digest = hashlib.sha256(json.dumps([version, requirements]).encode()).hexdigest()[:12]
    return gym.BASE / 'envs' / digest / 'bin/python'


def render_events(events, obs_trunc):
    lines = []
    for event in events:
        data = event.get('data', {})
        if event['type'] == 'tool/call':
            lines.append(f"[ACTION] {data['name']} {data['arguments']}")
        elif event['type'] == 'tool/result':
            for part in data['message']['content']:
                if part.get('type') == 'tool-result':
                    text = '\n'.join(item['text'] for item in part['content'] if item.get('type') == 'text')
                    lines.append(('[ERROR] ' if part.get('isError') else '[OBSERVATION] ') + text[:obs_trunc])
        elif event['type'] == 'turn/end' and data['reason']['kind'] != 'completed':
            lines.append('[ERROR] DSH stop: ' + str(data['reason'])[:obs_trunc])
    return '\n'.join(lines)


class ArchivedEvidence:
    def __init__(self, rows, root):
        self.rows = rows
        offline = ChannelSpec('opencode', '')
        self.spec = BenchSpec('swegym', root, 'workspace_config', BenchPrompts(work='repair software'),
                              channels={'proposer': offline, 'selector': offline})

    def task_prompt(self, task_id):
        return self.rows[task_id]['problem_statement']

    def trajectory(self, run_dir, *, obs_trunc):
        with session_path(run_dir).open() as stream:
            records = (json.loads(line) for line in stream)
            header = next(records)
            if (header['type'] != 'session' or header['cwd'] != str(run_dir / 'sandbox/workspace') or
                    header['id'] != f'screen-{run_dir.parent.name}-{run_dir.name}'):
                raise ValueError(f'session identity mismatch: {run_dir}')
            return render_events(records, obs_trunc)

    def deliverable_text(self, run_dir):
        patch = run_dir / 'agent.patch'
        return patch.read_text(errors='replace') if patch.is_file() else '(patch not archived)'


def prepare(out):
    import pyarrow.parquet as pq

    parquet = ROOT / 'data/raw/SWE-Gym__SWE-Gym/data/train-00000-of-00001.parquet'
    records = pq.read_table(parquet, columns=['instance_id', 'repo', 'version', 'problem_statement']).to_pylist()
    rows = {row['instance_id']: row for row in records}
    if len(rows) != len(records):
        raise ValueError('duplicate instance in the input split')
    out.mkdir(parents=True, exist_ok=False)
    frozen = {row['instance_id'] for row in json.loads((gym.BASE / 'freeze-v2.json').read_text())['tasks']}
    historical = defaultdict(list)
    for attempt, case in ledger():
        task = attempt['instance_id']
        if task not in rows or task in frozen:
            raise ValueError(f'unexpected archive task: {task}')
        historical[task].append(case)
    adapter = ArchivedEvidence(rows, out)
    counts = Counter()
    readiness = Counter()
    with (out / 'tasks.jsonl').open('w') as tasks, (out / 'sessions.jsonl').open('w') as sessions:
        for task, row in sorted(rows.items()):
            refs = []
            for case in sorted(historical.get(task, [])):
                path = session_path(case)
                present = path.is_file()
                counts['ledger_attempts'] += 1
                counts['missing_sessions'] += not present
                sessions.write(json.dumps({'task': task, 'attempt': case.name, 'case': str(case.relative_to(ROOT)),
                                           'session': str(path.relative_to(ROOT)) if present else None}) + '\n')
                if present:
                    patch = case / 'agent.patch'
                    refs.append(RunView(case.name, str(case.relative_to(ROOT)), case, True,
                                        patch.is_file() and patch.stat().st_size > 0))
            if refs:
                bundle = context.build(out / 'contexts' / task, adapter, task, refs)
                if bundle.failed or len(bundle.rollouts) != len(refs):
                    raise RuntimeError(f'{task}: upstream could not render {bundle.failed}')
                counts['contexts'] += 1
                counts['rendered_sessions'] += len(bundle.rollouts)
            if not (gym.BASE / 'private' / (task + '.json')).is_file():
                status = 'missing_task_record'
            elif not (gym.BASE / 'sources' / task).is_dir():
                status = 'missing_checkout'
            else:
                try:
                    status = 'local_inputs_present' if task_python(row).is_file() else 'missing_task_python'
                except (FileNotFoundError, AttributeError, ValueError) as exc:
                    status = 'recipe_error:' + type(exc).__name__
            readiness[status] += 1
            tasks.write(json.dumps({'task': task, 'repo': row['repo'], 'local_inputs': status,
                                    'frozen_dev': task in frozen, 'archive_attempts': len(historical.get(task, [])),
                                    'readable_sessions': len(refs)}) + '\n')
    result = {'split': 'SWE-Gym/train', 'dataset_sha256': hashlib.sha256(parquet.read_bytes()).hexdigest(),
              'tasks': len(rows), 'repositories': len({row['repo'] for row in records}), 'frozen_dev': len(frozen),
              'archive_tasks': len(historical), **counts, 'local_input_status': readiness,
              'phase': 'offline input preparation only; no model calls or grades'}
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    prepare(cli.parse_args().out)
