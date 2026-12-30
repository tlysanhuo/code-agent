"""SWE-Gym / DSH adapter for upstream Harness² (see docs/harness2-swe.md)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

# The frozen SWE-Gym scripts use sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gym_facility
import gym_prepare as gym
import gym_run
from harness2 import config as h2_config
from harness2.core import runmark, tree
from harness2_metering import MeteredProposer as Proposer
from harness2.core.schedule import Namespace, mode_token, run_domain
from harness2.core.spec import BenchPrompts, BenchSpec, resolve_channel_model
from harness2.substrate.opencode import OPENCODE_SURFACE
from harness2_swe_inputs import render_events, task_python


BASE_INSTRUCTIONS = {'systemprompt.md': 'Inspect the source and make a minimal repair.'}


def verify_checkpoint(base_url, checkpoint):
    request = Request(base_url.rstrip('/') + '/models', headers={'Authorization': 'Bearer local-qwen'})
    with urlopen(request, timeout=10) as response:
        models = json.load(response)['data']
    if not any(row['id'] == 'Qwen3.5-27B' and row.get('root') == checkpoint for row in models):
        raise ValueError('DSH alias Qwen3.5-27B does not serve the specified checkpoint root on this endpoint')


class DshSubstrate:
    name = 'dsh'

    def surface(self):
        return OPENCODE_SURFACE


class SweDshAdapter:
    substrate = DshSubstrate()

    def __init__(self, root, instances, upstream, channel, *, scripted=False):
        self.root = root.resolve()
        self.upstream = upstream
        self.scripted = scripted
        self.rows, self.pythons = {}, {}
        for task_id in instances:
            if not re.fullmatch(r'[\w.-]+__[\w.-]+-\d+', task_id) or task_id in self.rows:
                raise ValueError(f'invalid or duplicate SWE instance: {task_id}')
            row = gym.task(task_id)
            python = task_python(row)
            if not python.is_file() or not (gym.BASE / 'sources' / task_id).is_dir():
                raise ValueError(f'{task_id}: prepare the SWE-Gym checkout and task environment first')
            self.rows[task_id], self.pythons[task_id] = row, python
        levers = 'Edit only the always-on Markdown instructions. DSH does not install scripts or plugins from this tree.'
        self.spec = BenchSpec(name='swegym', runs_root=self.root / 'runs', install_mode='workspace_config',
                              prompts=BenchPrompts(work='repair the reported software behavior',
                                                   inv_levers=levers, dom_levers=levers, deliverable_word='patch'),
                              channels={'proposer': channel, 'selector': channel})
        tree.write_tree(OPENCODE_SURFACE, BASE_INSTRUCTIONS, self.base_harness(), stubs=False)

    def tasks(self, split='all'):
        return list(self.rows)

    def domain_of(self, task_id):
        return self.rows[task_id]['repo'].replace('/', '__')

    def task_prompt(self, task_id):
        return self.rows[task_id]['problem_statement']

    def task_files(self, task_id):
        return None

    def base_harness(self):
        return self.root / 'base'

    @staticmethod
    def validate_tree(harness):
        unsupported = set(harness).difference(OPENCODE_SURFACE.always_on)
        if unsupported:
            raise ValueError(f'DSH accepts only always-on Markdown; unsupported files: {sorted(unsupported)}')

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        if timeout is not None and timeout != gym_facility.SETTINGS['timeout_seconds']:
            raise ValueError('DSH uses the fixed SWE-Gym facility budget; cannot override the timeout')
        case = self.root / 'executions' / run_id
        harness_dir = harness_dir or self.base_harness()
        inputs = runmark.inputs_fingerprint(self.task_prompt(task_id), None)
        if runmark.is_complete(case, harness_dir=harness_dir, inputs=inputs):
            return case
        case.mkdir(parents=True, exist_ok=False)
        harness = tree.read_tree(OPENCODE_SURFACE, harness_dir)
        self.validate_tree(harness)
        sandbox = gym.make_case(case, self.rows[task_id], self.pythons[task_id])
        workspace = sandbox / 'workspace'
        index = case / 'operator.git'
        shutil.copytree(workspace / '.git', index)
        instructions = tree.always_on_text(OPENCODE_SURFACE, harness).strip()
        prompt = (f'{instructions}\n\nWorkspace: {workspace}\nEdit source only. Do not edit tests or commit.\n\n'
                  + self.task_prompt(task_id))
        status = gym_facility.execute(case, self.upstream, prompt)
        if status['status'] != 'completed' and not self.budget_stop(case, status):
            raise RuntimeError(f'DSH failed: {status.get("error") or status.get("finish_reason")}; see {case}/worker-status.json')
        git = ['git', '--git-dir', str(index), '--work-tree', str(workspace), '-c', 'core.hooksPath=/dev/null']
        env = {**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1'}
        subprocess.run([*git, 'add', '-A'], cwd=workspace, env=env, check=True)
        patch = subprocess.check_output([*git, 'diff', '--no-ext-diff', '--no-textconv', '--cached', '--binary', 'HEAD'],
                                        cwd=workspace, env=env)
        (case / 'solver.patch').write_bytes(patch)
        (case / 'tool-trace.txt').write_text(self.trajectory(case, obs_trunc=1000) + '\n')
        runmark.mark_complete(case, run_id=run_id, harness_dir=harness_dir, inputs=inputs)
        return case

    @staticmethod
    def budget_stop(case, status):
        if not (case / 'result.json').is_file():
            return False
        if status.get('finish_reason') == 'max-tokens' or (case / 'limits.jsonl').is_file():
            return True
        transport = case / 'transport-errors.jsonl'
        if transport.is_file() and 'maximum context length' in transport.read_text().lower():
            return True
        events = json.loads((case / 'result.json').read_text())['events']
        end = next((event['data']['reason'] for event in reversed(events) if event['type'] == 'turn/end'), {})
        return end.get('error', {}).get('code') == 'CONTEXT_WINDOW_EXCEEDED'

    def trajectory(self, run_dir, *, obs_trunc):
        events = json.loads((run_dir / 'result.json').read_text())['events']
        return render_events(events, obs_trunc)

    def delivered(self, run_dir):
        return (run_dir / 'solver.patch').is_file() and (run_dir / 'solver.patch').stat().st_size > 0

    def deliverable_text(self, run_dir):
        return (run_dir / 'solver.patch').read_text(errors='replace')

    def deliverable_files(self, run_dir):
        return {'solver.patch': self.deliverable_text(run_dir)} if self.delivered(run_dir) else {}

    def score(self, run_dir, task_id):
        ev = gym_run.evaluate(run_dir, self.rows[task_id], self.pythons[task_id], is_probe=self.scripted)
        if (run_dir / 'agent.patch').read_bytes() != (run_dir / 'solver.patch').read_bytes():
            raise ValueError('the independent evaluator exported a different patch; refusing to attribute its score')
        return {key: ev[key] for key in ('resolved', 'f2p_passed', 'f2p_total', 'p2p_passed', 'p2p_total')}


def run(adapter, editor, mode, k, grade=False, grade_base=False):
    results = []
    for domain in sorted({adapter.domain_of(task) for task in adapter.tasks()}):
        tasks = [task for task in adapter.tasks() if adapter.domain_of(task) == domain]
        batch = run_domain(domain, tasks, k, adapter=adapter, prop=editor, runs_root=adapter.spec.runs_root,
                           library_root=adapter.root / 'library', modes=(mode_token(mode),))
        results.append(batch)
    if grade:
        for selection in sorted(adapter.spec.runs_root.glob('*/*/selection/*/selection.json')):
            record = json.loads(selection.read_text())
            if record.get('ok'):
                task = record['task_id']
                case = adapter.root / 'executions' / record['chosen_run_id']
                result = adapter.score(case, task)
                (case / 'post-selection-grade.json').write_text(json.dumps(result, indent=2) + '\n')
                if grade_base:
                    base_namespace = Namespace(adapter.spec.name, adapter.substrate.name, 'agg', k)
                    task_summary = json.loads((base_namespace.task_dir(adapter.spec.runs_root, task) / 'summary.json').read_text())
                    baseline, = task_summary['base']
                    base_case = adapter.root / 'executions' / baseline['run_id']
                    base_result = result if base_case == case else adapter.score(base_case, task)
                    pair = {'task': task, 'base': base_result, 'adopted': result,
                            'base_run_id': baseline['run_id'], 'adopted_run_id': record['chosen_run_id']}
                    (selection.parent / 'paired-grade.json').write_text(json.dumps(pair, indent=2) + '\n')
    (adapter.root / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('instances', nargs='*')
    cli.add_argument('--task-manifest', type=Path, help='tasks.jsonl from full input preparation; no silent skipping')
    cli.add_argument('--out', type=Path, required=True, help='new output directory')
    cli.add_argument('--base-url', required=True, help='existing DSH-compatible Qwen service, ending in /v1')
    cli.add_argument('--editor-model', required=True, help='provider/model for the upstream OpenCode editor')
    cli.add_argument('--checkpoint', required=True, help='expected checkpoint root reported by the executor /models')
    cli.add_argument('--dry-run', action='store_true', help='print task order and budget without model calls or output writes')
    cli.add_argument('--mode', choices=('parallel', 'sequential'), default='parallel')
    cli.add_argument('--k', type=int, default=1)
    cli.add_argument('--grade', action='store_true', help='run the existing SWE-Gym grader after selection')
    cli.add_argument('--grade-base', action='store_true', help='also grade the original DSH for paired results (k=1)')
    args = cli.parse_args()
    if args.k < 1:
        cli.error('--k must be positive')
    if args.grade_base and (not args.grade or args.k != 1):
        cli.error('--grade-base requires --grade and --k 1')
    if bool(args.instances) == bool(args.task_manifest):
        cli.error('provide instance IDs or --task-manifest, not both')
    if args.task_manifest:
        rows = [json.loads(line) for line in args.task_manifest.read_text().splitlines()]
        missing = sum(row['local_inputs'] != 'local_inputs_present' for row in rows)
        if not rows or missing:
            cli.error(f'{missing}/{len(rows)} rows lack local prerequisites; refresh the manifest or explicitly supply a ready shard')
        args.instances = [row['task'] for row in rows]
    channel = resolve_channel_model('opencode', args.editor_model)
    if not h2_config.BUN.is_file() or not (h2_config.OPENCODE_DIR / 'packages/opencode/src/index.ts').is_file():
        cli.error('upstream OpenCode editor dependencies missing; see docs/harness2-swe.md')
    tasks = {}
    for task_id in args.instances:
        if not re.fullmatch(r'[\w.-]+__[\w.-]+-\d+', task_id) or task_id in tasks:
            cli.error(f'invalid or duplicate SWE instance: {task_id}')
        row = gym.task(task_id)
        if not task_python(row).is_file() or not (gym.BASE / 'sources' / task_id).is_dir():
            cli.error(f'{task_id}: local source or interpreter missing')
        tasks[task_id] = row['repo'].replace('/', '__')
    plan = {'method': 'upstream Harness2 Propose-Probe-Compose + reflection',
            'mode': args.mode, 'k': args.k,
            'tasks': [task for domain in sorted(set(tasks.values())) for task in tasks if tasks[task] == domain],
            'domains': tasks, 'editor': args.editor_model, 'checkpoint': args.checkpoint,
            'base_url': args.base_url.rstrip('/'), 'budget_per_rollout': gym_facility.SETTINGS,
            'executor_rollouts': len(tasks) * 4 * args.k,
            'grade': args.grade, 'grade_base': args.grade_base,
            'editable_files': list(OPENCODE_SURFACE.always_on)}
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        raise SystemExit(0)
    if args.out.exists():
        cli.error('output directory already exists; use a new directory')
    verify_checkpoint(args.base_url, args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'run-plan.json').write_text(json.dumps(plan, indent=2, ensure_ascii=False) + '\n')
    adapter = SweDshAdapter(args.out, args.instances, args.base_url.rstrip('/'), channel)
    results = run(adapter, Proposer(channel, audit_dir=args.out / 'editor-audit'), args.mode, args.k, args.grade, args.grade_base)
    raise SystemExit(int(any(batch['failed'] for batch in results)))
