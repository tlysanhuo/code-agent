"""Reconstruct the published five-batch plan and optionally run its GLM Flash editor.

The source is the private output of harness2_archive.py prepare. No network
request is made unless --learn is passed. The selected plan references that
source via relative symlinks, just as in the recorded run.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from harness2.core.runmark import inputs_fingerprint
from harness2_archive import ROOT, save
from qwen_connectivity_smoke import stop_owned_group

REPORT = ROOT / 'reports/rsi/harness2-archive-20261228'
MODEL = 'glm-gateway/glm-5.3-flash'


def prepare(source, target):
    inputs = json.loads((REPORT / 'inputs.json').read_text())
    summary = json.loads((REPORT / 'summary.json').read_text())
    raw = (source / 'plan.json').read_bytes()
    full = json.loads(raw)
    contrasts = json.loads((source / 'contrasts.json').read_text())
    by_label = {g['label']: g for g in full['groups']}
    groups, selected = [], {}
    for batch in inputs['batches']:
        label = batch['batch']
        group = by_label[label]
        path = source / label
        mission = (path / 'MISSION.md').read_text()
        if (group['tasks'] != [item['issue'] for item in batch['issues']]
                or group['traces'] != batch['traces']
                or not group['input'] == batch['archive_input_fingerprint'] == inputs_fingerprint(
                    mission, path / 'context')):
            raise ValueError(f'{label} does not match the recorded archive')
        groups.append(group)
        for task in group['tasks']:
            if task in contrasts:
                selected[task] = contrasts[task]
    plan = dict(full, groups=groups, unreadable_attempts=0, mixed_tasks=len(selected),
                source_plan_sha256=hashlib.sha256(raw).hexdigest(),
                scope='Five intact training batches selected for contrasting graded attempts across all six '
                      'repositories. Not a random evaluation sample.')
    payload = (json.dumps(plan, indent=2, ensure_ascii=False) + '\n').encode()
    if hashlib.sha256(payload).hexdigest() != summary['plan_sha256']:
        raise ValueError('Source plan differs from the published run')
    target.mkdir(parents=True, exist_ok=False)
    for group in groups:
        label = group['label']
        (target / label).symlink_to(os.path.relpath(source / label, target), target_is_directory=True)
    save(target / 'contrasts.json', selected)
    (target / 'plan.json').write_bytes(payload)


def run(plan, out):
    key = os.environ.get('GLM_GATEWAY_API_KEY')
    url = os.environ.get('GLM_GATEWAY_BASE_URL')
    if not key or not url:
        raise ValueError('Set GLM_GATEWAY_API_KEY and GLM_GATEWAY_BASE_URL for the OpenAI-compatible endpoint')
    provider = {'npm': '@ai-sdk/openai-compatible', 'name': 'GLM gateway', 'env': ['GLM_GATEWAY_API_KEY'],
                'options': {'baseURL': url},
                'models': {'glm-5.3-flash': {'name': 'GLM-5.3-Flash', 'reasoning': True, 'tool_call': True,
                                             'interleaved': {'field': 'reasoning_content'},
                                             'limit': {'context': 1000000, 'output': 131072}}}}
    config = {'enabled_providers': ['glm-gateway'], 'model': MODEL, 'small_model': MODEL,
              'provider': {'glm-gateway': provider},
              'permission': {'webfetch': 'deny', 'websearch': 'deny', 'task': 'deny', 'codesearch': 'deny'}}
    # Only the editor credential and the run's tool/cache paths enter OpenCode.
    env = {k: v for k, v in os.environ.items() if k.startswith(('XDG_', 'BUN_', 'LC_', 'npm_config_'))
           or k in ('PATH', 'PYTHONPATH', 'HOME', 'TMPDIR', 'TMP', 'TEMP', 'LANG', 'SQLITE_TMPDIR', 'SSL_CERT_FILE')}
    env.update(GLM_GATEWAY_API_KEY=key, OPENCODE_CONFIG_CONTENT=json.dumps(config), CUDA_VISIBLE_DEVICES='',
               OPENCODE_DISABLE_MODELS_FETCH='1', OPENCODE_DISABLE_AUTOUPDATE='1',
               OPENCODE_DISABLE_LSP_DOWNLOAD='1', OPENCODE_DISABLE_DEFAULT_PLUGINS='1')
    cmd = [sys.executable, '-B', str(ROOT / 'scripts/rsi/harness2_archive.py'), 'learn',
           '--plan', str(plan), '--out', str(out / 'learned'), '--editor-model', MODEL]
    labels = [g['label'] for g in json.loads((plan / 'plan.json').read_text())['groups']]
    state = {'model': MODEL, 'started_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running'}
    start = time.monotonic()
    with (out / 'run.log').open('x') as log:
        runner = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while True:
                exited = runner.poll() is not None
                state['reviewed'] = [line.split(':')[0] for line in (out / 'run.log').read_text().splitlines()
                                     if line.startswith('batch-') and line.endswith(' reviewed')]
                usage = []
                for p in (out / 'learned/editor-audit/sessions').glob('*.usage.json'):
                    try:
                        usage.append(json.loads(p.read_text()))
                    except json.JSONDecodeError:
                        continue  # A concurrent write may be incomplete until the next check.
                state.update(closed_sessions=len(usage),
                             closed_session_tokens=sum(u.get('totals', {}).get('total', 0) for u in usage))
                save(out / 'status.json', state)
                if exited:
                    break
                if time.monotonic() - start > 14400:
                    raise TimeoutError('Four-hour editor limit reached')
                try:
                    runner.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
            if runner.returncode or state['reviewed'] != labels or not (out / 'learned/frozen.json').is_file():
                raise RuntimeError('Archive learning failed, see run.log')
            state['status'] = 'completed'
        finally:
            if runner.poll() is None:
                stop_owned_group(runner)
            if state['status'] == 'running':
                state['status'] = 'failed'
            state.update(returncode=runner.returncode, finished_utc=datetime.now(timezone.utc).isoformat())
            save(out / 'status.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Fresh run directory')
    parser.add_argument('--learn', action='store_true', help='Start live editor calls after verifying inputs')
    args = parser.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prepare(args.source.resolve(), out / 'plan')
    print('Verified the five published batches', flush=True)
    if args.learn:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        run(out / 'plan', out)
