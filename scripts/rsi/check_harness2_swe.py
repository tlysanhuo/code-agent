"""CPU integration test: scripted model + editor, real Harness² / DSH / SWE-Gym."""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from harness2.core.proposer import Proposer, Reply
from harness2.core.spec import ChannelSpec

from harness2_swe import SweDshAdapter, run


TASK = 'dask__dask-10695'
DOMAIN_HINT = 'Verify the undecorated callable at its public entry point.'
TOOL_HINT = 'Locate the wrapper class before editing.'


def check_composer_context(context_dir):
    pool = context_dir / 'pool'
    assert 'max-tokens' in (pool / 'inv1/rollout.md').read_text()
    assert 'nothing produced' in (pool / 'inv1/produced.md').read_text()
    assert '[OBSERVATION] 3' in (pool / 'dom1/rollout.md').read_text()
    assert 'def __wrapped__' in (pool / 'dom1/produced.md').read_text()


class FixtureEditor(Proposer):
    def call(self, mission, context_dir, label, **kwargs):
        workspace = Path(context_dir) / 'harness'
        if label.startswith('experience.'):
            text = ('<edits>component: systemprompt.md\nobserved: the final delivered a wrapper patch</edits>\n'
                    '<experience>cue: wrapper behavior\nlesson: verify the original callable directly\n'
                    'evidence: the final execution called the undecorated function\nconfidence: fixture only</experience>')
            workspace = None
        else:
            scope = label.split('.', 1)[0]
            if scope in ('agg1', 'c1'):
                check_composer_context(Path(context_dir))
            hints = {'inv1': [TOOL_HINT], 'dom1': [DOMAIN_HINT],
                     'agg1': [TOOL_HINT, DOMAIN_HINT], 'c1': [TOOL_HINT, DOMAIN_HINT]}[scope]
            with (workspace / 'systemprompt.md').open('a') as stream:
                stream.write('\n' + '\n'.join(hints) + '\n')
            text = '<notes>Added fixture guidance for the DSH executor.</notes>'
        reply = Reply(label=label, text=text, ok=True, attempts=1, workspace=workspace)
        self._calls.append(reply)
        return reply


class FixtureModel(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        messages = payload['messages']
        prompt = next(msg['content'] for msg in messages if msg['role'] == 'user')
        workspace = re.search(r'^Workspace: (.+)$', prompt, re.M)[1]
        count = sum(msg['role'] == 'tool' for msg in messages)
        actions = [('bash', {'command': "grep -n 'class DelayedLeaf' dask/delayed.py"})]
        if DOMAIN_HINT in prompt:
            actions.extend([
                ('str_replace_editor', {'command': 'str_replace', 'path': f'{workspace}/dask/delayed.py',
                   'old_str': '    def __doc__(self):\n        return self._obj.__doc__',
                   'new_str': '    def __doc__(self):\n        return self._obj.__doc__\n\n    @property\n    def __wrapped__(self):\n        return self._obj'}),
                ('bash', {'command': "python -c 'from dask import delayed; print(delayed(lambda x: x + 1).__wrapped__(2))'"}),
            ])
        if count < len(actions):
            name, args = actions[count]
            delta = {'role': 'assistant', 'tool_calls': [{'index': 0, 'id': f'fixture-{count}', 'type': 'function',
                     'function': {'name': name, 'arguments': json.dumps(args)}}]}
            finish = 'tool_calls'
        else:
            delta = {'role': 'assistant', 'content': 'Fixture execution complete.'}
            finish = 'length' if TOOL_HINT in prompt and DOMAIN_HINT not in prompt else 'stop'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for fragment, reason in ((delta, None), ({}, finish)):
            chunk = {'id': 'h2-smoke', 'object': 'chat.completion.chunk', 'created': 1, 'model': payload['model'],
                     'choices': [{'index': 0, 'delta': fragment, 'finish_reason': reason}]}
            self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--mode', choices=('parallel', 'sequential'), default='parallel')
    args = cli.parse_args()
    root = args.out.resolve()
    token, final = ('agg', 'agg1') if args.mode == 'parallel' else ('seq', 'c1')
    root.mkdir(parents=True, exist_ok=False)
    channel = ChannelSpec('opencode', 'fixture/local')
    with ThreadingHTTPServer(('127.0.0.1', 0), FixtureModel) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            adapter = SweDshAdapter(root, [TASK], f'http://127.0.0.1:{server.server_port}/v1', channel, scripted=True)
            results = run(adapter, FixtureEditor(channel), args.mode, 1, grade=True, grade_base=True)
        finally:
            server.shutdown()
            thread.join()
    assert results[0]['failed'] == 0 and results[0]['done'] == 1, results
    prefix = root / f'executions/swegym-dsh-{token}1' / TASK
    base = root / 'executions/swegym-dsh-agg1' / TASK / 'base1'
    assert not adapter.delivered(base) and not adapter.delivered(prefix / 'inv1')
    assert adapter.delivered(prefix / 'dom1') and adapter.delivered(prefix / final)
    assert 'max-tokens' in (prefix / 'inv1/tool-trace.txt').read_text()
    assert '[OBSERVATION] 3' in adapter.trajectory(prefix / final, obs_trunc=1000)
    grade = json.loads((prefix / final / 'post-selection-grade.json').read_text())
    assert grade['resolved'], grade
    assert not json.loads((prefix / final / 'evaluation.json').read_text())['real_model']
    experience, = (root / 'library').rglob('EXPERIENCE.md')
    assert 'verify the original callable directly' in experience.read_text()
    selection, = (root / 'runs').rglob('selection.json')
    adopted = json.loads(selection.read_text())
    assert adopted['chosen_label'] == final and adopted['trivial'] and not adopted['fallback'], adopted
    paired = json.loads((selection.parent / 'paired-grade.json').read_text())
    assert not paired['base']['resolved'] and paired['adopted']['resolved'], paired
    arms = ('base1', 'inv1', 'dom1', final)
    report = {'mode': 'scripted CPU integration, not a model solve rate', 'task': TASK,
              'patch_bytes': {arm: ((base if arm == 'base1' else prefix / arm) / 'solver.patch').stat().st_size for arm in arms},
              'recursion_mode': args.mode, 'paired_grade': paired,
              'adopted': adopted['chosen_label'], 'selection_reason': adopted['why'], 'grade': grade,
              'experience': str(experience.relative_to(root))}
    (root / 'smoke-result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
