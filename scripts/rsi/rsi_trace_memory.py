"""Compose a DSH skill catalog from observed tool recoveries and behavior checks."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import posixpath
import re
import shlex
from pathlib import Path

from audit_rsi_pairs import ROOT, session_path


def read_session(path):
    pending, calls = {}, []
    with path.open() as stream:
        header = json.loads(next(stream))
        if header.get('type') != 'session':
            raise ValueError(f'not a DSH session: {path}')
        for line in stream:
            event = json.loads(line)
            data = event.get('data', {})
            if event['type'] == 'tool/call':
                try:
                    args = json.loads(data['arguments'])
                except (TypeError, ValueError):
                    args = {}
                call = dict(tool=data['name'], args=args if isinstance(args, dict) else {},
                            seq=event['seq'], result_seq=None, ok=False, text='')
                calls.append(call)
                pending[data['callId']] = call
            elif event['type'] == 'tool/result':
                msg = data['message']
                call = pending.pop(msg['source']['callId'], None)
                if call is None:
                    continue
                blocks = [part for part in msg['content'] if part['type'] == 'tool-result']
                text = '\n'.join(item['text'] for part in blocks for item in part['content']
                                 if item['type'] == 'text')
                call.update(result_seq=event['seq'], ok=bool(blocks) and not data.get('error') and
                            not any(part.get('isError') for part in blocks), text=text)
    return header, calls


def recovered_range(first, second, cwd):
    args = first['args']
    if (first['tool'] != 'str_replace_editor' or args.get('command') != 'view' or first['ok'] or
            '"view_range" must match exactly one oneOf branch' not in first['text'] or
            second['tool'] != 'bash' or not second['ok'] or not second['text'].strip()):
        return None
    try:
        bounds = json.loads(args['view_range'])
        words = shlex.split(second['args']['command'])
    except (KeyError, TypeError, ValueError):
        return None
    if not (isinstance(bounds, list) and len(bounds) == 2 and all(type(n) is int for n in bounds)
            and 1 <= bounds[0] <= bounds[1] and posixpath.isabs(args.get('path', ''))):
        return None
    if words[:1] == ['cd'] and words[2:3] == ['&&'] and posixpath.isabs(words[1]):
        cwd, words = words[1], words[3:]
    elif words and not posixpath.isabs(words[-1]):
        return None
    if len(words) == 5 and words[3] == '--':
        words.pop(3)
    if (len(words) != 4 or words[:3] != ['sed', '-n', f'{bounds[0]},{bounds[1]}p'] or
            posixpath.normpath(posixpath.join(cwd, words[3])) != posixpath.normpath(args['path'])):
        return None
    if len(second['text'].splitlines()) > bounds[1] - bounds[0] + 1:
        return None
    return {'range': bounds, 'returned_lines': len(second['text'].splitlines())}


def boolean_probes(call):
    if call['tool'] != 'bash' or not call['ok']:
        return {}
    lines = call['args'].get('command', '').strip().splitlines()
    if len(lines) < 3 or not re.search(r'\bpython(?:3)?\s+<<\s*([\'"]?)(\w+)\1\s*$', lines[0]):
        return {}
    match = re.search(r'<<\s*[\'"]?(\w+)[\'"]?\s*$', lines[0])
    if lines[-1] != match[1]:
        return {}
    try:
        tree = ast.parse('\n'.join(lines[1:-1]))
    except SyntaxError:
        return {}
    prefix, probes = [], {}
    output = call['text'].splitlines()
    for stmt in tree.body:
        prefix.append(ast.dump(stmt))
        expr = stmt.value if isinstance(stmt, ast.Expr) else None
        if not (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == 'print'
                and len(expr.args) == 2 and not expr.keywords and isinstance(expr.args[0], ast.Constant)
                and isinstance(expr.args[0].value, str)):
            continue
        label = expr.args[0].value
        observed = [value for value in ('False', 'True') for line in output if line == f'{label} {value}']
        if len(observed) == 1:
            probes[(lines[0], tuple(prefix))] = (label, observed[0])
    return probes


def diagnose(header, calls):
    findings = []
    for index, first in enumerate(calls):
        if first['result_seq'] is None or index + 1 >= len(calls):
            continue
        second = calls[index + 1]
        if first['result_seq'] >= second['seq']:
            continue
        detail = recovered_range(first, second, header['cwd'])
        if detail:
            findings.append(('recover-ranged-view', [first, second], detail))
        if (index + 2 >= len(calls) or second['tool'] != 'str_replace_editor' or not second['ok'] or
                second['args'].get('command') not in ('str_replace', 'insert') or
                not Path(second['args'].get('path', '')).is_relative_to(header['cwd'])):
            continue
        third = calls[index + 2]
        if second['result_seq'] >= third['seq']:
            continue
        before, after = boolean_probes(first), boolean_probes(third)
        for key in before:
            if key in after and before[key] != after[key]:
                findings.append(('verify-reported-behavior', [first, second, third],
                                 {'observation': before[key][0], 'before': before[key][1], 'after': after[key][1]}))
    return [{'skill': skill, 'events': [[call['seq'], call['result_seq']] for call in group], **detail}
            for skill, group, detail in findings]


def compose(cases, output):
    evidence = {}
    for case in cases:
        path = session_path(case.resolve())
        header, calls = read_session(path)
        if header['cwd'] != str(case.resolve() / 'sandbox/workspace'):
            raise ValueError(f'workspace mismatch: {case}')
        if header['id'] in evidence:
            raise ValueError(f'duplicate session: {header["id"]}')
        evidence[header['id']] = diagnose(header, calls)
    selected = sorted({item['skill'] for findings in evidence.values() for item in findings})
    output.mkdir(parents=True, exist_ok=False)
    catalog = output / 'skills'
    catalog.mkdir()
    hashes = {}
    for skill in selected:
        body = (ROOT / 'evolution/skills' / skill / 'SKILL.md').read_bytes()
        (catalog / skill).mkdir()
        (catalog / skill / 'SKILL.md').write_bytes(body)
        hashes[skill] = hashlib.sha256(body).hexdigest()
    manifest = {'skills': hashes, 'sessions': evidence}
    (output / 'evidence.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path, nargs='+', help='archived screen attempt directories')
    parser.add_argument('--out', type=Path, required=True, help='new memory directory')
    args = parser.parse_args()
    print(json.dumps(compose(args.cases, args.out), indent=2))
