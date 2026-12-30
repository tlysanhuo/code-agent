"""Read archived screening sessions only; compare matched outcomes without running tools."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
MUTATIONS = {'create', 'str_replace', 'insert', 'undo_edit'}


def session_path(case):
    workspace = case / 'sandbox/workspace'
    bucket = '--' + str(workspace).strip('/').replace('/', '-') + '--'
    return ROOT / 'runtime/dsh-home/sessions' / bucket / f'screen-{case.parent.name}-{case.name}/session.jsonl'


def end_kind(reason):
    if 'maximum context length' in reason.get('error', {}).get('message', '').lower():
        return 'context'
    return reason.get('kind', 'unknown')


def ledger():
    heldout = {row['instance_id'] for row in json.loads((ROOT / 'runtime/gym-baseline/freeze-v2.json').read_text())['tasks']}
    seen = set()
    for batch in ('round1', 'round1b'):
        base = ROOT / 'runtime/agent-rl' / f'{batch}-screen'
        for line in (base / 'results.jsonl').read_text().splitlines():
            row = json.loads(line)
            task = row['instance_id']
            key = task, row['attempt']
            if task in heldout or key in seen:
                raise ValueError(f'held-out or duplicate mining row: {key}')
            seen.add(key)
            yield row, base / task / f"a{row['attempt']}"


def select_pairs():
    groups = defaultdict(lambda: defaultdict(list))
    for row, case in ledger():
        patch = case / 'agent.patch'
        if not patch.is_file():
            continue
        if row.get('resolved') is True:
            kind = 'solved'
        elif row.get('resolved') is False and row.get('p2p_total', 0) and row.get('p2p_passed') == row['p2p_total']:
            kind = 'other_patch' if patch.stat().st_size else 'empty_context'
        else:
            continue
        groups[row['instance_id']][kind].append((row['attempt'], case))
    pairs = []
    for task, groups_by_kind in sorted(groups.items()):
        successes = sorted((attempt, case) for attempt, case in groups_by_kind['solved'] if session_path(case).is_file())
        if not successes:
            continue
        for kind in ('empty_context', 'other_patch'):
            for _, case in sorted(groups_by_kind[kind]):
                path = session_path(case)
                if not path.is_file():
                    continue
                if kind == 'empty_context':
                    with path.open('rb') as stream:
                        stream.seek(max(0, path.stat().st_size - 32768))
                        ends = [json.loads(line) for line in stream.read().splitlines()
                                if line.startswith(b'{"type":"turn/end"')]
                    if not ends or end_kind(ends[-1]['data']['reason']) != 'context':
                        continue
                pairs.append((task, kind, successes[0][1], case))
                break
    return pairs


def trace(case):
    calls = {}
    usage = {}
    reason = 'unknown'
    model = None
    cwd = str(case / 'sandbox/workspace')
    with session_path(case).open() as stream:
        for line in stream:
            if not line.startswith(('{"type":"session"', '{"type":"request/header"', '{"type":"assistant/message"',
                                    '{"type":"tool/', '{"type":"turn/end"')):
                continue
            event = json.loads(line)
            kind, data = event['type'], event.get('data', {})
            if kind == 'session' and (event['cwd'] != cwd or event['id'] != f'screen-{case.parent.name}-{case.name}'):
                raise ValueError(f'session mismatch: {case}')
            if kind == 'request/header':
                model = data['header']['config']['model']
            if kind == 'assistant/message':
                usage[data['step']] = data.get('usage', {}).get('inputTokens')
            if kind == 'tool/call':
                try:
                    args = json.loads(data['arguments'])
                except (ValueError, TypeError):
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                tool = data['name']
                command = args.get('command', '')
                action = command if tool == 'str_replace_editor' else tool
                path = (args.get('path') or '').removeprefix(cwd + '/')
                calls[data['callId']] = dict(seq=event['seq'], step=data['step'], tool=tool, action=action,
                                             path=path, range=args.get('view_range'), input=usage.get(data['step']),
                                             command=command.replace(cwd, '.'), chars=None, result_seq=None, error=None,
                                             range_type_error=False)
            if kind == 'tool/result':
                msg = data['message']
                call = calls[msg['source']['callId']]
                blocks = [part for part in msg['content'] if part.get('type') == 'tool-result']
                text = [item['text'] for part in blocks for item in part['content'] if item.get('type') == 'text']
                call.update(chars=sum(map(len, text)), result_seq=event['seq'],
                            error=any(part.get('isError', False) for part in blocks),
                            range_type_error=any('"view_range" must match exactly one oneOf branch' in value for value in text))
            if kind == 'turn/end':
                reason = end_kind(data['reason'])
    return list(calls.values()), reason, model


def range_census():
    totals = Counter()
    for row, case in ledger():
        totals['ledger_attempts'] += 1
        if not session_path(case).is_file():
            totals['missing_sessions'] += 1
            continue
        calls, end, _ = trace(case)
        totals['read_sessions'] += 1
        session_counts = Counter()
        for index, call in enumerate(calls):
            if call['tool'] != 'str_replace_editor' or call['action'] != 'view' or call['range'] is None:
                continue
            session_counts['ranged_view'] += 1
            if isinstance(call['range'], list):
                session_counts['array_range'] += 1
            if not (isinstance(call['range'], str) and call['range_type_error'] and call['error']):
                continue
            session_counts['rejected_string_range'] += 1
            try:
                value = json.loads(call['range'])
            except ValueError:
                value = None
            if isinstance(value, list) and len(value) == 2 and all(type(item) is int for item in value):
                session_counts['string_contains_two_json_integers'] += 1
            if index + 1 < len(calls):
                nxt = calls[index + 1]
                if nxt['action'] == 'view' and nxt['path'] == call['path'] and nxt['range'] is None and nxt['error'] is False:
                    session_counts['immediate_unranged_same_path'] += 1
                    if index + 2 == len(calls) and end == 'context':
                        session_counts['unranged_then_context_end'] += 1
        for key, count in session_counts.items():
            totals[key + '_calls'] += count
            totals[key + '_sessions'] += 1
            totals[key + '_resolved_sessions'] += int(row['resolved'] is True)
    print(json.dumps(dict(sorted(totals.items())), indent=2))


def sample_tasks(tasks, limit=10):
    strata = defaultdict(list)
    for task in tasks:
        strata[task.split('__')[0]].append(task)
    ranked = [sorted(strata[repo], key=lambda task: hashlib.sha256(('rsi-pair-v1:' + task).encode()).hexdigest())
              for repo in sorted(strata)]
    return [task for row in zip_longest(*ranked) for task in row if task][:limit]


def metrics(calls, targets):
    edits = [call for call in calls if call['tool'] == 'str_replace_editor' and call['action'] in MUTATIONS]
    views = [call for call in calls if call['action'] == 'view' and not call['error'] and call['chars'] is not None]
    return dict(calls=len(calls), editor_write_requests=len(edits),
                rejected_string_ranges=sum(call['range_type_error'] and isinstance(call['range'], str) and call['error']
                                           for call in calls),
                peak_first_three_chars=max((call['chars'] or 0 for call in calls[:3]), default=0),
                peer_patch_file_viewed=any(call['path'] in targets for call in views),
                last_action=calls[-1]['action'] if calls else None,
                last_path=calls[-1]['path'] if calls else None,
                last_ranged=calls[-1]['range'] is not None if calls else None,
                last_input=calls[-1]['input'] if calls else None,
                last_chars=calls[-1]['chars'] if calls else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', action='store_true', help='emit one TSV row per paired attempt')
    parser.add_argument('--range-census', action='store_true', help='count view_range failures across both screening ledgers')
    parser.add_argument('--timeline', nargs='+', help='mining IDs or "sample"; print commands as data, never execute them')
    parser.add_argument('--cohort', choices=('empty_context', 'other_patch'), default='empty_context',
                        help='cohort for timelines of specific tasks')
    args = parser.parse_args()
    if args.range_census:
        range_census()
        return
    pairs = select_pairs()
    sample = sample_tasks([task for task, kind, *_ in pairs if kind == 'empty_context'])
    timelines = set(sample if args.timeline == ['sample'] else args.timeline or [])
    rows = []
    for task, kind, solved, failed in pairs:
        if timelines and (task not in timelines or kind != args.cohort):
            continue
        targets = set(json.loads((solved / 'patch-export.json').read_text())['changed_paths'])
        for side, case in [('solved', solved), ('failed', failed)]:
            calls, reason, model = trace(case)
            row = dict(task=task, cohort=kind, sample=task in sample and kind == 'empty_context', side=side,
                       attempt=case.name, end=reason, model=model, **metrics(calls, targets))
            rows.append(row)
            if timelines:
                print(f"\n{task} {side} {case.name} grade-end={reason} peer_paths={sorted(targets)}")
                for call in calls:
                    detail = call['command'].replace('\n', ' ')[:150] if call['tool'] == 'bash' else f"{call['action']} {call['path']} {call['range'] or ''}"
                    print(f"{call['seq']:>5}/{str(call['result_seq']):<5} {str(call['input']):>6} {str(call['chars']):>7} {detail}")
    if timelines:
        return
    if args.index:
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        return
    print('manual sample:', ', '.join(sample))
    for kind in ('empty_context', 'other_patch'):
        for side in ('solved', 'failed'):
            subset = [row for row in rows if row['cohort'] == kind and row['side'] == side]
            print(kind, side, 'tasks', len(subset), 'median calls', median(row['calls'] for row in subset),
                  'editor write requested', sum(bool(row['editor_write_requests']) for row in subset),
                  'view of peer changed file', sum(row['peer_patch_file_viewed'] for row in subset),
                  'last action', Counter(row['last_action'] for row in subset), 'end', Counter(row['end'] for row in subset))


if __name__ == '__main__':
    main()
