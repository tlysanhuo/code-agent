"""Verify the development split before opening either source session for candidate 001."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEV_IDS_SHA256 = '5f889da7f66c684542626545c1b82c6b136c68379f6248d9129391c7ac98ab2a'
SOURCE_TASK = 'dask__dask-10695'


def audit():
    freeze = json.loads((ROOT / 'runtime/gym-baseline/freeze-v2.json').read_text())
    dev = {task['instance_id'] for task in freeze['tasks']}
    digest = hashlib.sha256(('\n'.join(sorted(dev)) + '\n').encode()).hexdigest()
    if len(dev) != len(freeze['tasks']) or digest != DEV_IDS_SHA256:
        raise ValueError('development task identities changed')

    band = pq.read_table(ROOT / 'data/agent-rl/rl-round1-band-prompts.parquet',
                         columns=['metadata.instance_id']).column(0).to_pylist()
    if len(set(band)) != 103 or len(band) != 103 or dev.intersection(band):
        raise ValueError('RL band overlaps development or has changed size')

    grades = {}
    for batch in ('round1', 'round1b'):
        ledger = ROOT / 'runtime/agent-rl' / f'{batch}-screen/results.jsonl'
        with ledger.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row['instance_id'], row['attempt']
                if key[0] in dev or key in grades:
                    raise ValueError(f'held-out or duplicate mining row: {key}')
                grades[key] = row

    evidence = []
    for attempt in (1, 2):
        row = grades[SOURCE_TASK, attempt]
        session_id = f'screen-{SOURCE_TASK}-a{attempt}'
        pattern = f'*-round1-screen-{SOURCE_TASK}-a{attempt}-sandbox-workspace--/{session_id}/session.jsonl'
        session, = (ROOT / 'runtime/dsh-home/sessions').glob(pattern)
        raw = session.read_bytes()
        events = [json.loads(line) for line in raw.splitlines()]
        if events[0]['id'] != session_id or events[0]['type'] != 'session':
            raise ValueError(f'session identity mismatch: {session}')
        calls = [ev for ev in events if ev['type'] == 'tool/call']
        evidence.append({'session_id': session_id, 'sha256': hashlib.sha256(raw).hexdigest(),
                         'tools': dict(Counter(ev['data']['name'] for ev in calls)),
                         **{key: row[key] for key in ('resolved', 'f2p_passed', 'f2p_total',
                                                      'p2p_passed', 'p2p_total')}})
    return {'development_tasks': len(dev), 'development_ids_sha256': digest,
            'screen_tasks': len({key[0] for key in grades}), 'screen_attempts': len(grades),
            'rl_tasks': len(band), 'source_evidence': evidence}


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
