"""Preserve OpenCode usage/evidence before upstream deletes its session directory.

The editor itself, prompts, retry policy and candidate selection remain upstream.
Counts are OpenCode's normalized provider usage, not a Coding Plan invoice.
"""
import hashlib
import json
from pathlib import Path
import sqlite3

from harness2.core.proposer import Proposer


def read_usage(database):
    rows = []
    with sqlite3.connect(f'file:{Path(database).resolve()}?mode=ro', uri=True) as conn:
        for message_id, raw in conn.execute('SELECT id, data FROM message ORDER BY time_created, id'):
            message = json.loads(raw)
            if message.get('role') != 'assistant':
                continue
            rows.append({'message_id': message_id,
                         **{key: message.get(key) for key in
                            ('modelID', 'providerID', 'tokens', 'finish', 'error', 'time')}})
    totals = {key: 0 for key in ('input_uncached', 'cache_read', 'cache_write', 'output', 'reasoning')}
    missing = 0
    for row in rows:
        tokens = row.get('tokens') or {}
        cache = tokens.get('cache') or {}
        values = {'input_uncached': tokens.get('input'), 'cache_read': cache.get('read'),
                  'cache_write': cache.get('write'), 'output': tokens.get('output'),
                  'reasoning': tokens.get('reasoning')}
        if not all(isinstance(v, (float, int)) and v >= 0 for v in values.values()) or not sum(v or 0 for v in values.values()):
            missing += 1
            continue
        for key, value in values.items():
            totals[key] += value
    totals['input_total'] = totals['input_uncached'] + totals['cache_read'] + totals['cache_write']
    totals['output_total'] = totals['output'] + totals['reasoning']
    totals['total'] = totals['input_total'] + totals['output_total']
    return {'assistant_messages': rows, 'totals': totals, 'messages_missing_usage': missing,
            'usage_complete': bool(rows) and missing == 0,
            'scope': 'OpenCode normalized usage; includes cache and reasoning once; not billing verification'}


class MeteredProposer(Proposer):
    def _opencode(self, cwd, mission, system, wall):
        try:
            return super()._opencode(cwd, mission, system, wall)
        finally:
            if self.audit_dir is not None:
                dest = Path(self.audit_dir) / 'sessions'
                dest.mkdir(parents=True, exist_ok=True, mode=0o700)
                stem = dest / cwd.name
                report = {'editor': self.spec.model,
                          'mission_sha256': hashlib.sha256(mission.encode()).hexdigest(),
                          'usage_complete': False}
                try:
                    databases = list((cwd / '.ocdata' / 'opencode').glob('*.db'))
                    if len(databases) != 1:
                        raise ValueError(f'expected one isolated OpenCode database, found {len(databases)}')
                    backup = stem.with_suffix('.sqlite')
                    backup.touch(mode=0o600, exist_ok=False)
                    with sqlite3.connect(f'file:{databases[0].resolve()}?mode=ro', uri=True) as src:
                        with sqlite3.connect(backup) as target:
                            src.backup(target)
                    report.update(read_usage(backup))
                    report['database'] = backup.name
                except Exception as exc:
                    report['capture_error'] = f'{type(exc).__name__}: {exc}'
                output = stem.with_suffix('.usage.json')
                with output.open('x') as stream:
                    output.chmod(0o600)
                    json.dump(report, stream, indent=2, ensure_ascii=False)
                    stream.write('\n')
