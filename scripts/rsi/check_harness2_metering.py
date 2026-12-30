"""Check cost accounting and session capture without calling a model."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from harness2.core.proposer import Proposer
from harness2.core.spec import ChannelSpec
from harness2_metering import MeteredProposer, read_usage


def fixture_db(work, *, missing=False):
    path = work / '.ocdata/opencode/opencode-local.db'
    path.parent.mkdir(parents=True)
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE message (id TEXT, time_created INTEGER, data TEXT)')
        conn.execute('CREATE TABLE part (id TEXT, data TEXT)')
        message = {'role': 'assistant', 'modelID': 'glm-5.3-flash',
                   'tokens': {'input': 100, 'output': 20, 'reasoning': 30,
                              'cache': {'read': 200, 'write': 10}, 'total': 360}}
        conn.execute('INSERT INTO message VALUES (?, ?, ?)', ('assistant', 1, json.dumps(message)))
        conn.execute('INSERT INTO message VALUES (?, ?, ?)', ('user', 0, '{"role":"user"}'))
        if missing:
            conn.execute('INSERT INTO message VALUES (?, ?, ?)', ('unfinished', 2, '{"role":"assistant"}'))
        conn.execute('INSERT INTO part VALUES (?, ?)', ('tool', '{"type":"tool","tool":"read"}'))
    return path


class MeteringTests(unittest.TestCase):
    def test_counts_cache_and_reasoning_once(self):
        with tempfile.TemporaryDirectory() as folder:
            result = read_usage(fixture_db(Path(folder)))
            self.assertTrue(result['usage_complete'])
            self.assertEqual(result['totals']['input_total'], 310)
            self.assertEqual(result['totals']['output_total'], 50)
            self.assertEqual(result['totals']['total'], 360)

    def test_missing_usage_is_not_zero_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            result = read_usage(fixture_db(Path(folder), missing=True))
            self.assertFalse(result['usage_complete'])
            self.assertEqual(result['messages_missing_usage'], 1)

    def test_failed_editor_still_preserves_usage_and_tool_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            work = root / 'session'
            fixture_db(work)
            proposer = MeteredProposer(ChannelSpec('opencode', 'zhipuai-coding-plan/glm-5.3-flash'),
                                      audit_dir=root / 'audit')
            with patch.object(Proposer, '_opencode', side_effect=TimeoutError('fixture')):
                with self.assertRaises(TimeoutError):
                    proposer._opencode(work, 'fixture mission', '', 1)
            result = json.loads((root / 'audit/sessions/session.usage.json').read_text())
            self.assertTrue(result['usage_complete'])
            database = root / 'audit/sessions/session.sqlite'
            self.assertEqual(database.stat().st_mode & 0o777, 0o600)
            with sqlite3.connect(database) as conn:
                self.assertEqual(conn.execute('SELECT COUNT(*) FROM part').fetchone()[0], 1)


if __name__ == '__main__':
    unittest.main()
