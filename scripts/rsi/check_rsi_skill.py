"""CPU smoke: a scripted localhost model sees and loads a candidate via real DSH."""
from __future__ import annotations

import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from deepseek_harness import DeepSeekHarness

ROOT = Path(__file__).resolve().parents[2]
SKILL = 'verify-reported-behavior'
SOURCE = ROOT / 'evolution/skills' / SKILL / 'SKILL.md'


def probe(folder: Path, candidate: bool) -> dict:
    folder.mkdir()
    workspace = folder / 'workspace'
    workspace.mkdir()
    skill_dir = folder / 'skills'
    skill_dir.mkdir()
    if candidate:
        shutil.copytree(SOURCE.parent, skill_dir / SKILL)
    requests = []

    class Mock(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(payload)
            delta = {'role': 'assistant', 'content': 'done'}
            finish = 'stop'
            if candidate and len(requests) == 1:
                delta = {'role': 'assistant', 'tool_calls': [{
                    'index': 0, 'id': 'call_rsi', 'type': 'function',
                    'function': {'name': 'skill', 'arguments': json.dumps({'name': SKILL})},
                }]}
                finish = 'tool_calls'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for fragment, reason in [(delta, None), ({}, finish)]:
                chunk = {'id': 'rsi-smoke', 'object': 'chat.completion.chunk', 'created': 1,
                         'model': payload['model'], 'choices': [
                             {'index': 0, 'delta': fragment, 'finish_reason': reason}]}
                self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
            self.wfile.write(b'data: [DONE]\n\n')

    with ThreadingHTTPServer(('127.0.0.1', 0), Mock) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with DeepSeekHarness(
                provider='qwen-local', model='Qwen3.5-27B', profile='sdk-minimal',
                cwd=str(workspace), dsh_home=str(folder / 'dsh-home'),
                patches=tuple(str(ROOT / path) for path in (
                    'configs/gym-dsh.patch.yml', 'configs/rsi/skills.patch.yml')),
                env={'HOME': str(folder / 'home'), 'QWEN_LOCAL_API_KEY': 'smoke',
                     'QWEN_BASE_URL': f'http://127.0.0.1:{server.server_port}/v1',
                     'CUDA_VISIBLE_DEVICES': '', 'RSI_SKILL_DIR': str(skill_dir)},
                initialize_timeout_seconds=90, request_timeout_seconds=60,
            ) as harness:
                result = harness.run('Check a reported behavior.', session_id='rsi-smoke')
        finally:
            server.shutdown()
            thread.join()

    assert result.final_response == 'done', (result.finish_reason, result.final_response)
    assert len(requests) == (2 if candidate else 1), len(requests)
    tools = sorted(item['function']['name'] for item in requests[0]['tools'])
    catalog_seen = SKILL in json.dumps(requests[0]['messages'])
    assert catalog_seen == candidate, (tools, catalog_seen, candidate)
    body = SOURCE.read_text().split('---', 2)[2].strip()
    replies = [msg['content'] for msg in requests[-1]['messages'] if msg['role'] == 'tool']
    loaded = any(body in (reply if isinstance(reply, str) else '\n'.join(
        part.get('text', '') for part in reply)) for reply in replies)
    assert loaded == candidate, 'skill body did not round-trip through the native tool'
    return {'tools': tools, 'catalog_visible': catalog_seen, 'body_loaded': loaded}


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        results = {arm: probe(Path(temp) / arm, arm == 'candidate')
                   for arm in ('control', 'candidate')}
        assert results['candidate']['tools'] == results['control']['tools']
        assert 'skill' in results['candidate']['tools']
        print(json.dumps(results, indent=2))
