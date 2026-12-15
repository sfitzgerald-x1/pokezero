#!/usr/bin/env python3
"""List every guard that disappears between two git refs (freeze gate: no guard may silently disappear).

Given BASE and HEAD (commits or trees), the script reports:
- test files deleted, or renamed (by git's rename detection);
- test functions and test classes present at BASE and deleted at HEAD, or renamed/moved (matched by body similarity);
- tests newly skipped at HEAD (skip/skipIf/skipUnless/expectedFailure decorators, pytest skip/xfail marks,
  self.skipTest/pytest.skip calls, raise SkipTest), including class-level and module-level skips;
- tests whose assertions were removed or weakened (per test function, including assertions in same-module helpers
  called directly, with the direct raw count kept beside it; any decrease is flagged; a change of assertion kinds
  toward weaker ones with an unchanged count is flagged as weakened);
- guard rows removed from registries (discovery rules below);
- guard fixture files deleted (deleted non-test files under guard/mutation/negative/witness/probe/registration paths).

Registry discovery (enumerated in the output under "registries"):
1. Python: module-level assignments of collection literals (list/tuple/set/dict, or calls such as tuple(...) over
   them) whose NAME matches REGISTRY_NAME, in any .py file; and every module-level collection literal with two or
   more elements in a test file. Their rows are the string constants they contain (a multiset); a string that
   disappears at HEAD is a removed row.
2. JSON: files whose path matches REGISTRY_PATH. Rows are the entries of every list of objects, keyed by their
   id/name/case/case_id/key/witness field (else the canonical object), plus the top-level keys of a mapping.

Each entry carries the commit(s) that did it, found by `git log -S<needle>` over BASE..HEAD on the file (needle: the
def line, the decorator or skip call, the removed assertion line, the removed row string), falling back to every
commit in the range that touched the file. The "lane" column comes from the commit's branch (git name-rev over the
remote branches, or --lanes, a JSON {branch: lane}) and its author.

Usage:
  stack_guard_diff.py BASE HEAD [--repo DIR] [--json OUT] [--md OUT] [--lanes lanes.json] [--attribute-range A..B]
  stack_guard_diff.py --self-test
Exit status: 0 when nothing disappears, 1 when anything does, 2 on usage errors.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

TEST_FILE = re.compile(r'(^|/)(test_[^/]*|[^/]*_test)\.py$')
REGISTRY_NAME = re.compile(r'(MUTATION|NEGATIVE|DELIBERATE|BREAK|FAULT|CONTROL|GUARD|FAILS|CASES|ROWS|WITNESS|ALLOW'
                           r'|REFUS|REGISTER|EXPECT|KNOWN|IMPOSSIBLE|SENTINEL|CANARY|TRAP|CORRUPT)')
REGISTRY_PATH = re.compile(r'(mutation|negative|deliberate|guard|fault|control|allowlist|impossible|registration|'
                           r'expect|witness|census|canary|sentinel|refusal)[^/]*\.json$', re.I)
GUARD_FIXTURE_PATH = re.compile(r'(mutation|negative|deliberate|guard|fault|control|witness|effect_probes|'
                                r'pin_gate_scenarios|a2_registration|a2_expect|fixtures?)/|'
                                r'(mutation|negative|deliberate|guard|fault|control)[^/]*$', re.I)
SKIP_DECORATORS = re.compile(r'(^|\.)(skip|skipIf|skipUnless|expectedFailure|xfail|skipif)$')
SKIP_CALLS = re.compile(r'(^|\.)(skipTest|skip|xfail|SkipTest)$')
STRONG = {'assertEqual', 'assertEquals', 'assertRaises', 'assertRaisesRegex', 'assertIs', 'assertIsNone',
          'assertCountEqual', 'assertDictEqual', 'assertListEqual', 'assertTupleEqual', 'assertSetEqual',
          'assertSequenceEqual', 'assertMultiLineEqual', 'assertAlmostEqual', 'assertNotEqual', 'assertWarns',
          'assertLogs', 'assertRegex', 'assert_array_equal', 'assert_equal', 'assert_allclose',
          'assert_array_almost_equal', 'assert_almost_equal', 'raises'}
WEAK = {'assertTrue', 'assertFalse', 'assertIsNotNone', 'assertIn', 'assertNotIn', 'assertIsInstance', 'assert',
        'assertGreater', 'assertGreaterEqual', 'assertLess', 'assertLessEqual'}
ID_FIELDS = ('id', 'name', 'case', 'case_id', 'key', 'witness', 'scenario', 'row', 'test')


# --------------------------------------------------------------------------------------------------------------------
# git

class Git:
    def __init__(self, repo):
        self.repo = str(repo)
        self._cache = {}

    def run(self, *args, check=True):
        out = subprocess.run(['git', '-C', self.repo, *args], capture_output=True, text=True)
        if check and out.returncode:
            raise RuntimeError(f'git {" ".join(args)}: {out.stderr.strip()}')
        return out.stdout

    def files(self, ref):
        return set(self.run('ls-tree', '-r', '--name-only', ref).splitlines())

    def show(self, ref, path):
        key = (ref, path)
        if key not in self._cache:
            out = subprocess.run(['git', '-C', self.repo, 'show', f'{ref}:{path}'], capture_output=True)
            self._cache[key] = out.stdout.decode('utf-8', 'replace') if out.returncode == 0 else None
        return self._cache[key]

    def is_commit(self, ref):
        return self.run('cat-file', '-t', ref, check=False).strip() == 'commit'

    def renames(self, base, head):
        """{old path: new path} for files git detects as renamed (similarity >= 50%)."""
        out = self.run('diff', '--name-status', '-M50%', base, head)
        renamed = {}
        for line in out.splitlines():
            parts = line.split('\t')
            if parts[0].startswith('R') and len(parts) == 3:
                renamed[parts[1]] = parts[2]
        return renamed


class Attributor:
    """Commits in a range that did a change, and the branch and author of each."""

    def __init__(self, git, rng, lanes=None):
        self.git, self.range, self.lanes = git, rng, dict(lanes or {})
        self._meta = {}

    def commits(self, path, needle=None, paths=()):
        if not self.range:
            return []
        files = [p for p in (path, *paths) if p]
        if needle:
            out = self.git.run('log', '--format=%H', self.range, f'-S{needle}', '--', *files, check=False).split()
            if out:
                return [self.meta(c) for c in out[:5]]
        out = self.git.run('log', '--format=%H', self.range, '--', *files, check=False).split()
        return [dict(self.meta(c), fallback='touched the file') for c in out[:5]]

    def meta(self, commit):
        if commit not in self._meta:
            fields = self.git.run('show', '-s', '--format=%h%x1f%an%x1f%s%x1f%H', commit, check=False).strip().split('\x1f')
            branch = self.git.run('name-rev', '--name-only', '--no-undefined', '--refs=refs/remotes/origin/*',
                                  '--refs=refs/heads/*', commit, check=False).strip()
            branch = re.sub(r'^(remotes/)?origin/', '', branch)
            base = re.sub(r'[~^].*$', '', branch)
            self._meta[commit] = dict(commit=fields[0] if fields else commit[:9],
                                      author=fields[1] if len(fields) > 1 else '',
                                      subject=(fields[2] if len(fields) > 2 else '')[:100], branch=base,
                                      lane=self.lanes.get(base, ''), sha=fields[3] if len(fields) > 3 else commit)
        return self._meta[commit]


# --------------------------------------------------------------------------------------------------------------------
# Python test files

def _name(node):
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Attribute):
        inner = _name(node.value)
        return f'{inner}.{node.attr}' if inner else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ''


def _assertions(func):
    """(count, Counter of kinds, {kind: [source lines]}) of a test function's assertions."""
    kinds, lines = Counter(), {}
    for node in ast.walk(func):
        kind = None
        if isinstance(node, ast.Assert):
            kind = 'assert'
        elif isinstance(node, ast.Call):
            last = _name(node.func).rsplit('.', 1)[-1]
            if last.startswith('assert') or last == 'raises' or last.startswith('fail'):
                kind = last
        if kind:
            kinds[kind] += 1
            lines.setdefault(kind, []).append(node.lineno)
    return sum(kinds.values()), kinds, lines


def _skips(node):
    """Skip markers on a function or class: decorators and calls in its own body (not nested defs)."""
    found = []
    for d in getattr(node, 'decorator_list', ()):
        n = _name(d)
        if SKIP_DECORATORS.search(n):
            found.append(f'@{n}')
    body = node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else []
    for child in body:
        for sub in ast.walk(child):
            if isinstance(sub, ast.Call) and SKIP_CALLS.search(_name(sub.func)):
                found.append(f'{_name(sub.func)}()')
            elif isinstance(sub, ast.Raise) and sub.exc is not None and 'SkipTest' in _name(sub.exc):
                found.append('raise SkipTest')
    return found


def _body_text(func):
    try:
        return '\n'.join(ast.unparse(x) for x in func.body)
    except Exception:
        return ast.dump(func)


def _resolve_method(cls, attr, class_defs, class_bases):
    if cls in class_defs and attr in class_defs[cls]:
        return class_defs[cls][attr]
    for base in class_bases.get(cls, ()):
        bname = base.rsplit('.', 1)[-1]
        if bname in class_defs and attr in class_defs[bname]:
            return class_defs[bname][attr]
    return None


def _direct_helper_assertions(func, cls, module_defs, class_defs, class_bases):
    """Assertions in same-module helpers (module functions or class methods) called directly by func."""
    kinds, lines, helpers = Counter(), {}, set()
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        target, hname = None, None
        if isinstance(node.func, ast.Name) and node.func.id in module_defs:
            target, hname = module_defs[node.func.id], node.func.id
        elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            owner, attr = node.func.value.id, node.func.attr
            if owner in ('self', 'cls') and cls is not None:
                target = _resolve_method(cls, attr, class_defs, class_bases)
                hname = f'{cls}.{attr}'
            elif owner in class_defs and attr in class_defs[owner]:
                target = class_defs[owner][attr]
                hname = f'{owner}.{attr}'
        if target is None or target is func:
            continue
        h_count, h_kinds, h_lines = _assertions(target)
        if h_count:
            kinds += h_kinds
            for k, v in h_lines.items():
                lines.setdefault(k, []).extend(v)
            helpers.add(hname)
    return sum(kinds.values()), kinds, lines, sorted(helpers)


def parse_tests(source):
    """{qualname: info} for test functions (module level or in classes), {class: info} for test classes, the
    module-level skips and the module-level collections."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return None, None, [f'syntax error: {error}'], {}
    module_defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    class_defs = {n.name: {m.name: m for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
                  for n in tree.body if isinstance(n, ast.ClassDef)}
    class_bases = {n.name: [_name(b) for b in n.bases] for n in tree.body if isinstance(n, ast.ClassDef)}
    tests, classes = {}, {}
    module_skips = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pytestmark' for t in node.targets):
            if SKIP_DECORATORS.search(_name(node.value)) or 'skip' in ast.unparse(node.value):
                module_skips.append('pytestmark skip')
        if isinstance(node, ast.Raise) and node.exc is not None and 'SkipTest' in _name(node.exc):
            module_skips.append('raise SkipTest')
        if isinstance(node, ast.If):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Raise) and sub.exc is not None and 'SkipTest' in _name(sub.exc):
                    module_skips.append('raise SkipTest (conditional)')
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test'):
            tests[node.name] = _func_info(node, None, module_defs, class_defs, class_bases)
        if isinstance(node, ast.FunctionDef) and node.name == 'setUpModule':
            module_skips.extend(f'setUpModule {s}' for s in _skips(node))
        if isinstance(node, ast.ClassDef):
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            test_methods = [m for m in methods if m.name.startswith('test')]
            bases = [_name(b) for b in node.bases]
            if test_methods or node.name.startswith('Test') or any('TestCase' in b for b in bases):
                class_skips = _skips(node)
                for m in methods:
                    if m.name in ('setUp', 'setUpClass'):
                        class_skips.extend(f'{m.name} {s}' for s in _skips(m))
                classes[node.name] = dict(line=node.lineno, tests=[m.name for m in test_methods], skips=class_skips,
                                          body=ast.unparse(node) if hasattr(ast, 'unparse') else '')
                for m in test_methods:
                    tests[f'{node.name}.{m.name}'] = _func_info(m, node.name, module_defs, class_defs, class_bases)
    return tests, classes, module_skips, _collections(tree)


def _func_info(node, cls, module_defs=None, class_defs=None, class_bases=None):
    raw_count, raw_kinds, raw_lines = _assertions(node)
    h_count, h_kinds, h_lines, helpers = _direct_helper_assertions(
        node, cls, module_defs or {}, class_defs or {}, class_bases or {})
    total_kinds = raw_kinds + h_kinds
    total_lines = {k: list(v) for k, v in raw_lines.items()}
    for k, v in h_lines.items():
        total_lines.setdefault(k, []).extend(v)
    return dict(line=node.lineno, cls=cls, skips=_skips(node), asserts=raw_count + h_count, kinds=dict(total_kinds),
                raw_asserts=raw_count, raw_kinds=dict(raw_kinds), helper_asserts=h_count, helpers=helpers,
                assert_lines=total_lines, body=_body_text(node), def_line=f'def {node.name}(')


# --------------------------------------------------------------------------------------------------------------------
# Registries

def _strings(node):
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _is_collection(node):
    if isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
        return True
    if isinstance(node, ast.Call) and _name(node.func) in ('tuple', 'list', 'set', 'frozenset', 'dict', 'sorted', 'MappingProxyType'):
        return True
    if isinstance(node, ast.BinOp):
        return _is_collection(node.left) or _is_collection(node.right)
    return False


def _collections(tree):
    """{name: (node, lineno)} of module-level collection assignments (augmented assignments accumulate)."""
    out = {}
    for node in tree.body:
        targets, value = [], None
        if isinstance(node, ast.Assign):
            targets, value = [t for t in node.targets if isinstance(t, ast.Name)], node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            targets, value = [node.target], node.value
        if value is None or not _is_collection(value):
            continue
        for t in targets:
            prev = out.get(t.id)
            out[t.id] = ((prev[0] + [value]) if prev else [value], node.lineno)
    return out


def python_registries(source, path):
    """{registry name: Counter of row strings} for one Python file."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    is_test = bool(TEST_FILE.search(path))
    out = {}
    for name, (values, _) in _collections(tree).items():
        size = sum(len(getattr(v, 'elts', getattr(v, 'keys', []))) for v in values)
        if REGISTRY_NAME.search(name) or (is_test and size >= 2):
            rows = Counter(s for v in values for s in _strings(v))
            if rows:
                out[name] = rows
    return out


def _row_key(entry):
    if isinstance(entry, dict):
        for field in ID_FIELDS:
            if field in entry and isinstance(entry[field], (str, int)):
                return f'{field}={entry[field]}'
        return json.dumps(entry, sort_keys=True)[:200]
    return json.dumps(entry, sort_keys=True)[:200]


def json_registries(text):
    """{json pointer of a list or mapping: Counter of row keys}."""
    try:
        document = json.loads(text)
    except ValueError:
        return {}
    out = {}

    def walk(node, pointer, depth):
        if depth > 4:
            return
        if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
            out[pointer or '/'] = Counter(_row_key(x) for x in node)
        elif isinstance(node, list) and node and all(isinstance(x, str) for x in node):
            out[pointer or '/'] = Counter(node)
        if isinstance(node, dict):
            if depth == 0:
                out['/<keys>'] = Counter(node.keys())
            for k, v in node.items():
                walk(v, f'{pointer}/{k}', depth + 1)
        elif isinstance(node, list):
            for i, v in enumerate(node[:2000]):
                if isinstance(v, dict):
                    for k, w in v.items():
                        if isinstance(w, (list, dict)):
                            walk(w, f'{pointer}/{_row_key(v)}/{k}', depth + 2)
    walk(document, '', 0)
    return out


# --------------------------------------------------------------------------------------------------------------------
# The diff

def diff(git, base, head, *, attribute=None, lanes=None, similarity=0.8):
    """Every disappearing guard between two refs, as a list of entries, plus the registry census."""
    attr = Attributor(git, attribute if attribute is not None else
                      (f'{base}..{head}' if git.is_commit(base) and git.is_commit(head) else None), lanes)
    base_files, head_files = git.files(base), git.files(head)
    renamed = git.renames(base, head)
    entries = []

    def add(kind, path, name, detail, needle=None, paths=(), **extra):
        entry = dict(kind=kind, file=path, name=name, detail=detail,
                     commits=attr.commits(path, needle, paths))
        entry.update(extra)
        entries.append(entry)

    base_tests = sorted(p for p in base_files if p.endswith('.py') and TEST_FILE.search(p))
    head_tests = sorted(p for p in head_files if p.endswith('.py') and TEST_FILE.search(p))
    # Every head test function (for rename/move matching across files).
    head_index = {}
    parsed_head = {}
    for path in head_tests:
        source = git.show(head, path)
        if source is None:
            continue
        tests, classes, skips, _ = parse_tests(source)
        parsed_head[path] = (tests or {}, classes or {}, skips)
        for q, info in (tests or {}).items():
            head_index.setdefault(info['body'], []).append((path, q))
    head_bodies = [(path, q, info['body']) for path, (tests, _, _) in parsed_head.items() for q, info in tests.items()]

    def match_moved(body):
        if body in head_index:
            return head_index[body][0], 1.0
        best, ratio = None, 0.0
        for path, q, other in head_bodies:
            if abs(len(other) - len(body)) > 0.4 * max(len(body), 1):
                continue
            r = difflib.SequenceMatcher(None, body, other, autojunk=False).quick_ratio()
            if r < similarity:
                continue
            r = difflib.SequenceMatcher(None, body, other, autojunk=False).ratio()
            if r > ratio:
                best, ratio = (path, q), r
        return (best, ratio) if ratio >= similarity else (None, ratio)

    for path in base_tests:
        new_path = path if path in head_files else renamed.get(path)
        source = git.show(base, path)
        if source is None:
            continue
        tests, classes, module_skips, _ = parse_tests(source)
        if tests is None:
            continue
        if new_path is None:
            moved = sum(1 for info in tests.values() if match_moved(info['body'])[0] is not None)
            add('test_file_deleted', path, '', f'{len(tests)} tests at base; {moved} found elsewhere at head by body',
                needle=None)
        elif new_path != path:
            add('test_file_renamed', path, new_path, 'git rename detection (>= 50% similar)')
        head_tests_here, head_classes, head_module_skips = parsed_head.get(new_path, ({}, {}, [])) if new_path else ({}, {}, [])
        if new_path:
            for s in sorted(set(head_module_skips) - set(module_skips)):
                add('module_newly_skipped', new_path, '', s, needle='SkipTest' if 'SkipTest' in s else 'pytestmark')
        for cname, info in classes.items():
            if new_path and cname in head_classes:
                for s in sorted(set(head_classes[cname]['skips']) - set(info['skips'])):
                    add('class_newly_skipped', new_path, cname, s, needle=s.split()[-1].strip('@()').split('.')[-1])
            elif new_path is not None:
                gone = [t for t in info['tests'] if f'{cname}.{t}' not in head_tests_here]
                add('test_class_deleted', path, cname, f'{len(info["tests"])} test methods; {len(gone)} not in the same file at head',
                    needle=f'class {cname}', paths=(new_path,) if new_path != path else ())
        for q, info in tests.items():
            mine = head_tests_here.get(q) if new_path else None
            if mine is None:
                if new_path is None:
                    continue   # reported with the deleted file; moved tests are counted there
                where, ratio = match_moved(info['body'])
                if where is not None:
                    other_path, other_q = where
                    kind = 'test_renamed' if other_path == new_path else 'test_moved'
                    add(kind, path, q, f'-> {other_path}::{other_q} (body similarity {ratio:.2f})', needle=info['def_line'],
                        paths=(new_path, other_path))
                    mine = (parsed_head.get(other_path, ({},))[0] or {}).get(other_q)
                    if mine is None:
                        continue
                else:
                    add('test_deleted', path, q, f'{info["asserts"]} assertions at base (raw {info["raw_asserts"]}); '
                        f'no head test with body similarity >= {similarity}', needle=info['def_line'],
                        paths=(new_path,) if new_path != path else (),
                        asserts=dict(base=info['asserts']), raw_asserts=dict(base=info['raw_asserts']))
                    continue
            for s in sorted(set(mine['skips']) - set(info['skips'])):
                add('test_newly_skipped', new_path, q, s, needle=s.strip('@()').split('.')[-1].split('(')[0])
            if mine['asserts'] < info['asserts']:
                lost = {k: v - mine['kinds'].get(k, 0) for k, v in info['kinds'].items() if v > mine['kinds'].get(k, 0)}
                needle = _assert_needle(source, info, lost)
                add('assertions_removed', new_path, q,
                    f'{info["asserts"]} -> {mine["asserts"]} (raw {info["raw_asserts"]} -> {mine["raw_asserts"]}); lost {lost}',
                    needle=needle, asserts=dict(base=info['asserts'], head=mine['asserts']),
                    raw_asserts=dict(base=info['raw_asserts'], head=mine['raw_asserts']),
                    helpers=dict(base=info['helpers'], head=mine['helpers']))
            elif mine['asserts'] == info['asserts'] and mine['kinds'] != info['kinds']:
                lost = {k: v - mine['kinds'].get(k, 0) for k, v in info['kinds'].items() if v > mine['kinds'].get(k, 0)}
                gained = {k: v - info['kinds'].get(k, 0) for k, v in mine['kinds'].items() if v > info['kinds'].get(k, 0)}
                if sum(v for k, v in lost.items() if k in STRONG) > sum(v for k, v in gained.items() if k in STRONG):
                    add('assertions_weakened', new_path, q,
                        f'lost {lost}, gained {gained} (asserts {info["asserts"]}, raw {info["raw_asserts"]} -> {mine["raw_asserts"]})',
                        needle=_assert_needle(source, info, lost),
                        asserts=dict(base=info['asserts'], head=mine['asserts']),
                        raw_asserts=dict(base=info['raw_asserts'], head=mine['raw_asserts']),
                        helpers=dict(base=info['helpers'], head=mine['helpers']))
    # Registries.
    census = dict(base=[], head=[])
    for path in sorted(base_files):
        new_path = path if path in head_files else renamed.get(path)
        if path.endswith('.py'):
            source = git.show(base, path)
            regs = python_registries(source or '', path) if source and (REGISTRY_NAME.search(source) or TEST_FILE.search(path)) else {}
            if not regs:
                continue
            census['base'].append(dict(file=path, registries=sorted(regs), kind='python'))
            head_regs = python_registries(git.show(head, new_path) or '', new_path) if new_path else {}
            for name, rows in regs.items():
                if name not in head_regs:
                    if new_path:
                        add('registry_deleted', path, name, f'{sum(rows.values())} rows at base', needle=f'{name}')
                    continue
                lost = rows - head_regs[name]
                for row in sorted(lost):
                    add('registry_row_removed', new_path, name, row, needle=row if len(row) >= 4 else None)
        elif path.endswith('.json') and REGISTRY_PATH.search(path):
            text = git.show(base, path)
            regs = json_registries(text or '')
            if not regs:
                continue
            census['base'].append(dict(file=path, registries=sorted(regs)[:20], kind='json'))
            if new_path is None:
                add('registry_file_deleted', path, '', f'{sum(sum(r.values()) for r in regs.values())} rows at base')
                continue
            head_regs = json_registries(git.show(head, new_path) or '')
            for pointer, rows in regs.items():
                lost = rows - head_regs.get(pointer, Counter())
                for row in sorted(lost):
                    needle = row.split('=', 1)[1] if '=' in row and len(row.split('=', 1)[1]) >= 4 else None
                    add('registry_row_removed', new_path, pointer, row, needle=needle)
    for path in sorted(head_files):
        if path.endswith('.json') and REGISTRY_PATH.search(path):
            census['head'].append(path)
    # Guard fixtures deleted (non-test files under guard-like paths).
    for path in sorted(base_files - head_files):
        if path in renamed or TEST_FILE.search(path) or (path.endswith('.json') and REGISTRY_PATH.search(path)):
            continue
        if GUARD_FIXTURE_PATH.search(path):
            add('guard_fixture_deleted', path, '', 'deleted (not renamed)')
    return entries, census


def _assert_needle(source, info, lost):
    """The source line of one removed assertion (the first of the lost kinds), for git log -S."""
    lines = source.splitlines()
    for kind in lost:
        for n in info['assert_lines'].get(kind, ()):
            text = lines[n - 1].strip() if 0 < n <= len(lines) else ''
            if len(text) >= 8:
                return text[:120]
    return None


# --------------------------------------------------------------------------------------------------------------------
# Output

def declare(entries, declared):
    """Mark each entry self-declared when one of its commits (not a fallback) starts with a declared commit prefix."""
    for e in entries:
        hits = sorted({f"{d.get('lane', '')}: {d.get('note', '')}".strip(': ') for d in declared
                       for c in e['commits'] if not c.get('fallback')
                       for prefix in d.get('commits', ()) if c.get('sha', '').startswith(prefix)})
        e['self_declared'] = 'yes' if hits else 'no'
        e['declared_by'] = hits


def markdown(entries, base, head):
    out = [f'# Guards that disappear: {base} -> {head}', '', f'{len(entries)} entries ({sum(e.get("self_declared") == "yes" for e in entries)} self-declared).', '',
           '| kind | file | name | detail | commit(s) | lane / branch | author | self-declared |',
           '|---|---|---|---|---|---|---|---|']
    for e in entries:
        commits = e['commits'] or [{}]
        out.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            e['kind'], e['file'], str(e['name']).replace('|', '\\|'), str(e['detail']).replace('|', '\\|')[:160],
            ' '.join(c.get('commit', '') + ('*' if c.get('fallback') else '') for c in commits),
            ' '.join(sorted({(c.get('lane') or c.get('branch') or '') for c in commits})),
            ' '.join(sorted({c.get('author', '') for c in commits})),
            e.get('self_declared', 'no') + (f" ({'; '.join(e['declared_by'])})" if e.get('declared_by') else '')))
    out.append('')
    out.append('`*` = no pickaxe match: a commit in the range that touched the file.')
    return '\n'.join(out) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('base', nargs='?')
    p.add_argument('head', nargs='?')
    p.add_argument('--repo', default='.')
    p.add_argument('--json')
    p.add_argument('--md')
    p.add_argument('--lanes', help='JSON {branch: lane}')
    p.add_argument('--declared', help='JSON [{"lane", "note", "commits": [prefix, ...]}]: self-declared test changes')
    p.add_argument('--attribute-range', help='commit range for attribution (default BASE..HEAD when both are commits)')
    p.add_argument('--similarity', type=float, default=0.8)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    if not (a.base and a.head):
        p.error('BASE and HEAD are required')
    git = Git(a.repo)
    lanes = json.loads(Path(a.lanes).read_text()) if a.lanes else None
    entries, census = diff(git, a.base, a.head, attribute=a.attribute_range, lanes=lanes, similarity=a.similarity)
    declare(entries, json.loads(Path(a.declared).read_text()) if a.declared else [])
    counts = Counter(e['kind'] for e in entries)
    document = dict(schema='pokezero.stack_guard_diff.v1', base=a.base, head=a.head,
                    base_commit=git.run('rev-parse', a.base).strip(), head_commit=git.run('rev-parse', a.head).strip(),
                    counts=dict(sorted(counts.items())), entries=entries, registries=census)
    if a.json:
        Path(a.json).write_text(json.dumps(document, indent=1) + '\n')
    if a.md:
        Path(a.md).write_text(markdown(entries, a.base, a.head))
    print(json.dumps(dict(base=a.base, head=a.head, entries=len(entries), counts=document['counts'])))
    return 1 if entries else 0


# --------------------------------------------------------------------------------------------------------------------
# Self-test: a throwaway repository with a planted deletion, skip, assertion removal, weakening and registry row loss.

BASE_TEST = '''import unittest

CASES = ('alpha', 'beta', 'gamma')


class GateTests(unittest.TestCase):
    def test_kept(self):
        self.assertEqual(1, 1)

    def test_deleted(self):
        self.assertEqual(2, 2)
        self.assertTrue(True)

    def test_skipped_later(self):
        self.assertEqual(3, 3)

    def test_loses_assertions(self):
        self.assertEqual(4, 4)
        self.assertRaises(ValueError, int, 'x')
        assert 5 == 5

    def test_weakened(self):
        self.assertEqual(sorted([2, 1]), [1, 2])

    def test_renamed_old(self):
        values = [k * k for k in range(10)]
        self.assertEqual(values[3], 9)
        self.assertEqual(len(values), 10)

    def test_extracted_method(self):
        self.assertEqual(10, 10)
        self.assertEqual(20, 20)

    def test_extracted_module_helper(self):
        self.assertEqual(30, 30)
        assert 40 == 40

    def test_extracted_loses_one(self):
        self.assertEqual(10, 10)
        self.assertEqual(20, 20)
        self.assertEqual(30, 30)


class GoneTests(unittest.TestCase):
    def test_one(self):
        self.assertIn('a', 'abc')
'''
HEAD_TEST = '''import unittest

CASES = ('alpha', 'gamma')


def _module_check(case):
    case.assertEqual(30, 30)
    assert 40 == 40


class GateTests(unittest.TestCase):
    def _check_extracted(self):
        self.assertEqual(10, 10)
        self.assertEqual(20, 20)

    def test_kept(self):
        self.assertEqual(1, 1)

    @unittest.skip('later')
    def test_skipped_later(self):
        self.assertEqual(3, 3)

    def test_loses_assertions(self):
        self.assertEqual(4, 4)

    def test_weakened(self):
        self.assertTrue(sorted([2, 1]))

    def test_renamed_new(self):
        values = [k * k for k in range(10)]
        self.assertEqual(values[3], 9)
        self.assertEqual(len(values), 10)

    def test_extracted_method(self):
        self._check_extracted()

    def test_extracted_module_helper(self):
        _module_check(self)

    def test_extracted_loses_one(self):
        self._check_extracted()
'''


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        def git(*args):
            subprocess.run(['git', '-C', folder, *args], check=True, capture_output=True)
        git('init', '-q')
        git('config', 'user.email', 'self@test')
        git('config', 'user.name', 'self-test')
        Path(folder, 'tests').mkdir()
        Path(folder, 'tests/test_gate.py').write_text(BASE_TEST)
        Path(folder, 'tests/test_doomed.py').write_text('def test_x():\n    assert 1\n')
        Path(folder, 'guards').mkdir()
        Path(folder, 'guards/negative_cases.json').write_text(json.dumps(dict(cases=[dict(id='n1'), dict(id='n2')])))
        Path(folder, 'guards/mutation_fixture.txt').write_text('x')
        git('add', '-A')
        git('commit', '-qm', 'base')
        git('tag', 'base')
        Path(folder, 'tests/test_gate.py').write_text(HEAD_TEST)
        Path(folder, 'tests/test_doomed.py').unlink()
        Path(folder, 'guards/negative_cases.json').write_text(json.dumps(dict(cases=[dict(id='n1')])))
        Path(folder, 'guards/mutation_fixture.txt').unlink()
        git('add', '-A')
        git('commit', '-qm', 'head: drop guards')
        entries, _ = diff(Git(folder), 'base', 'HEAD')
    got = Counter((e['kind'], e['name'] if e['kind'] != 'registry_row_removed' else e['detail']) for e in entries)
    want = {('test_deleted', 'GateTests.test_deleted'), ('test_newly_skipped', 'GateTests.test_skipped_later'),
            ('assertions_removed', 'GateTests.test_loses_assertions'), ('assertions_weakened', 'GateTests.test_weakened'),
            ('assertions_removed', 'GateTests.test_extracted_loses_one'),
            ('test_renamed', 'GateTests.test_renamed_old'), ('test_class_deleted', 'GoneTests'),
            ('test_file_deleted', ''), ('registry_row_removed', 'beta'), ('registry_row_removed', 'id=n2'),
            ('guard_fixture_deleted', '')}
    missing = want - set(got)
    unexpected = sorted(e['name'] for e in entries if e['name'] in ('GateTests.test_extracted_method',
                                                                    'GateTests.test_extracted_module_helper'))
    extracted_loss = [e for e in entries if e['name'] == 'GateTests.test_extracted_loses_one']
    raw_ok = bool(extracted_loss and extracted_loss[0].get('asserts') == dict(base=3, head=2)
                  and extracted_loss[0].get('raw_asserts') == dict(base=3, head=0))
    unattributed = [e for e in entries if not e['commits']]
    ok = not missing and not unexpected and raw_ok and not unattributed
    print(json.dumps(dict(self_test='PASS' if ok else 'FAIL', entries=len(entries),
                          missing=sorted(map(list, missing)), unexpected=unexpected, raw_ok=raw_ok,
                          unattributed=len(unattributed), kinds=sorted(map(list, got)))))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
