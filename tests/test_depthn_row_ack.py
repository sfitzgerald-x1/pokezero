"""pokezero.depthn_row_ack: the one loader of DepthN live telemetry rows (read_rows) and its check.

- The guard: the `acknowledgement` KEY, with any value, refuses (or, where a reader excludes and counts, skips) the row.
- REGISTRY: every raw-parser entry point (a function that calls read_rows), each mapped to the test that exercises it. A
  function that calls read_rows and is not registered fails here, and so does a registered one that no longer calls it.
- The source scan: in gpu_engine/, scripts/ and src/pokezero/, a read of played_action_index, attempted_action_index or
  search.policy_target (a subscript or .get, with the key literal or held in a module constant) must be on a row that
  came from read_rows in the same function (followed through assignments, loops and comprehensions), or on a parameter
  the function passes to require_acknowledged; anything else is a violation unless it is on EXEMPT with its reason.
- Planted readers: the reviewer's cases, each of which must make the scan fail.
- Every reader, across the seven marker values (any value of the key) and both seats.

What the scan cannot see (stated, not claimed): keys read through operator.itemgetter, getattr or a key built at run time
(an f-string, a concatenation); dataframes and other libraries reading the file; rows passed between functions (a
function reading the keys from a parameter must guard that parameter itself, or be exempt); taint is over-approximate
within a function (any expression mentioning a loader-derived name counts as loader-derived); and only Python under the
three trees."""
import ast
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from pokezero.depthn_row_ack import ACK_KEY, CODE, Rows, UnacknowledgedRow, is_unacknowledged, read_rows, require_acknowledged

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ('abandoned', 'closed', 'unknown', None, '', False, 0)
TREES = ('gpu_engine', 'scripts', 'src/pokezero')

# ---- the registry and the scan --------------------------------------------------------------------------------------------
REGISTRY = {   # raw-parser entry point -> the test (in this module unless qualified) that exercises it
    'gpu_engine/fp_journal_rebuild.py::load': 'ReaderTests.test_fp_journal_rebuild_refuses_the_game',
    'gpu_engine/fp_reply_data.py::load_game': 'ReaderTests.test_fp_reply_data_refuses_the_game',
    'gpu_engine/fp_journal_archive.py::load_own_actions':
        'ReaderTests.test_fp_journal_archive_refuses_the_input_before_reading_a_correction',
    'scripts/depthn_opponent_view_parity.py::load_game': 'ReaderTests.test_opponent_view_parity_refuses_the_cell',
    'scripts/depthn_rr_reprice.py::live_index': 'ReaderTests.test_depthn_rr_reprice_skips_and_counts_per_call_and_live_fields_refuses',
    'scripts/depthn_rr_score.py::RunDirectory.policy_target': 'ReaderTests.test_depthn_rr_score_never_uses_a_marked_rows_search_target',
    'src/pokezero/depthn_live_panel.py::telemetry_rows': 'ReaderTests.test_the_panel_never_counts_a_marked_row_as_a_decision',
    'src/pokezero/depthn_live_panel.py::arm_summary': 'tests.test_depthn_live_panel.ReadoutTests.'
                                                      'test_a_row_never_acknowledged_is_never_a_decision_and_breaks_a_complete_cell',
}
KEYS = {'played_action_index', 'attempted_action_index'}
SEARCH_KEY, NESTED_IN = 'policy_target', 'search'
EXEMPT = {}   # site -> reason; filled from the scan's findings below


def _consts(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = node.value.value
    return out


def _bindings(tree):
    """The names this module uses for read_rows and require_acknowledged, and for the module itself."""
    loader, guard, modules = set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split('.')[-1] == 'depthn_row_ack':
            for a in node.names:
                if a.name == 'read_rows':
                    loader.add(a.asname or a.name)
                if a.name == 'require_acknowledged':
                    guard.add(a.asname or a.name)
        if isinstance(node, ast.ImportFrom):
            modules |= {a.asname or a.name for a in node.names if a.name == 'depthn_row_ack'}
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name.split('.')[-1] for a in node.names if a.name.endswith('depthn_row_ack')}
    return loader, guard, modules


def _is_call_to(node, names, modules, attr):
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return ((isinstance(f, ast.Name) and f.id in names)
            or (isinstance(f, ast.Attribute) and f.attr == attr and isinstance(f.value, ast.Name) and f.value.id in modules))


def _own_nodes(fn):
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _functions(tree):
    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + child.name
                yield name, child
                yield from walk(child, name + '.')
            elif isinstance(child, ast.ClassDef):
                yield from walk(child, prefix + child.name + '.')
            else:
                yield from walk(child, prefix)
    yield from walk(tree, '')


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _targets(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def _key(node, consts):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    return None


def _access(node, consts):
    """(object, key) for `obj[key]` (a load) or `obj.get(key, ...)`, else None."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        k = _key(node.slice, consts)
        return (node.value, k) if k is not None else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and node.args:
        k = _key(node.args[0], consts)
        return (node.func.value, k) if k is not None else None
    return None


def _root(node):
    while True:
        if isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get':
            node = node.func.value
        elif isinstance(node, ast.Attribute):
            node = node.value
        else:
            return node.id if isinstance(node, ast.Name) else None


def analyse(fn, consts, loader, guard, modules):
    """(calls the loader, [(key, line)] of reads on a row not from the loader nor guarded)."""
    nodes = list(_own_nodes(fn))
    calls_loader = any(_is_call_to(n, loader, modules, 'read_rows') for n in nodes)
    tainted = {a.id for n in nodes if _is_call_to(n, guard, modules, 'require_acknowledged') for a in n.args if isinstance(a, ast.Name)}
    search = set()

    def derived(expr):
        return any(_is_call_to(n, loader, modules, 'read_rows') for n in ast.walk(expr)) or bool(_names(expr) & tainted)

    def is_search(expr):
        if isinstance(expr, ast.BoolOp):   # `row.get('search') or {}`
            return any(is_search(v) for v in expr.values)
        if isinstance(expr, ast.IfExp):
            return is_search(expr.body) or is_search(expr.orelse)
        acc = _access(expr, consts)
        return (acc is not None and acc[1] == NESTED_IN) or (isinstance(expr, ast.Name) and expr.id in search)
    changed = True
    while changed:
        changed = False
        for n in nodes:
            pairs = []
            if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    pairs.append((t, n.value))
            elif isinstance(n, ast.NamedExpr):
                pairs.append((n.target, n.value))
            elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
                pairs.append((n.target, n.iter))
            elif isinstance(n, ast.withitem) and n.optional_vars is not None:
                pairs.append((n.optional_vars, n.context_expr))
            for target, value in pairs:
                names = _targets(target) if not isinstance(target, ast.Name) else {target.id}
                if derived(value) and not names <= tainted:
                    tainted |= names; changed = True
                if is_search(value) and not names <= search:
                    search |= names; changed = True
    bad = []
    for n in nodes:
        acc = _access(n, consts)
        if acc is None:
            continue
        obj, k = acc
        if k in KEYS or (k == SEARCH_KEY and is_search(obj)):
            if _root(obj) not in tainted:
                bad.append((k, n.lineno))
    return calls_loader, bad


def scan(root=ROOT):
    """{site: dict(loader=bool, violations=[(key, line)])} for every function that calls the loader or reads a key."""
    found = {}
    for base in TREES:
        for path in sorted((root / base).rglob('*.py')):
            rel = str(path.relative_to(root))
            if rel == 'src/pokezero/depthn_row_ack.py':
                continue
            tree = ast.parse(path.read_text())
            consts, (loader, guard, modules) = _consts(tree), _bindings(tree)
            for name, fn in _functions(tree):
                calls, bad = analyse(fn, consts, loader, guard, modules)
                if calls or bad:
                    found[f'{rel}::{name}'] = dict(loader=calls, violations=bad)
    return found


EXEMPT.update({
    'src/pokezero/depthn_live_actor.py::factory.policy.LivePolicy.reselect':
        'the producer: it updates the row it is building (the attempted action of a refused switch), before any reader sees it',
    'scripts/depthn_carry_audit.py::root_measures':
        "reads the re-pricer's output (its replay rows), whose live fields come from depthn_rr_reprice.live_index and live_fields "
        '(the loader and the guard); re-pricer output made before the loader existed is not sanitised here: regenerate it '
        'before scored use if it was made from opt-in telemetry',
    'scripts/depthn_carry_audit.py::audit':
        "reads the re-pricer's output, as root_measures (same reason, same caveat)",
})

PLANTED = {   # the reviewer's cases: each function must be a violation
    'literal': "import json\ndef f(path):\n    rows = [json.loads(x) for x in open(path)]\n"
               "    return [r['played_action_index'] for r in rows]\n",
    'literal_get': "import json\ndef f(path):\n    return [json.loads(x).get('attempted_action_index') for x in open(path)]\n",
    'nested_policy_target': "import json\ndef f(path):\n    rows = [json.loads(x) for x in open(path)]\n"
                            "    return [r['search']['policy_target'] for r in rows]\n",
    'nested_policy_target_name': "import json\ndef f(path):\n    out = []\n    for x in open(path):\n"
                                 "        s = json.loads(x).get('search') or {}\n        out.append(s.get('policy_target'))\n    return out\n",
    'parameterised_path': "import json\nfrom pathlib import Path\ndef f(run, name):\n    p = Path(run) / name\n"
                          "    rows = [json.loads(x) for x in p.read_text().splitlines()]\n    return [r['played_action_index'] for r in rows]\n",
    'helper_loaded': "import json\ndef helper(p):\n    return [json.loads(x) for x in open(p)]\n"
                     "def f(p):\n    return [r['played_action_index'] for r in helper(p)]\n",
    'constant_key': "import json\nKEY = 'played_action_index'\ndef f(path):\n"
                    "    return [json.loads(x)[KEY] for x in open(path)] + [json.loads(x).get(KEY) for x in open(path)]\n",
    'guard_result_ignored': "import json\nfrom pokezero.depthn_row_ack import read_rows\ndef f(path):\n    read_rows(path)\n"
                            "    rows = [json.loads(x) for x in open(path)]\n    return [r['played_action_index'] for r in rows]\n",
    'guard_on_another_object': "import json\nfrom pokezero.depthn_row_ack import require_acknowledged\ndef f(path, meta):\n"
                               "    require_acknowledged(meta)\n    rows = [json.loads(x) for x in open(path)]\n"
                               "    return [r['played_action_index'] for r in rows]\n",
}
CONTROLS = {   # guarded readers: no violation
    'loader': "from pokezero.depthn_row_ack import read_rows\ndef f(path):\n"
              "    return [r['played_action_index'] for r in read_rows(path)]\n",
    'loader_alias_sorted': "from pokezero.depthn_row_ack import read_rows as load\ndef f(path):\n    rows = load(path, unacknowledged='skip')\n"
                           "    ours = sorted((r for r in rows if r.get('owner') == 'p1'), key=lambda r: r['decision_index'])\n"
                           "    return [r['search']['policy_target'] for r in ours]\n",
    'module_attribute': "from pokezero import depthn_row_ack as ack\ndef f(path):\n"
                        "    return [r.get('played_action_index') for r in ack.read_rows(path)]\n",
    'guarded_parameter': "from pokezero.depthn_row_ack import require_acknowledged\ndef f(row):\n    require_acknowledged(row)\n"
                         "    return row['played_action_index']\n",
    'unrelated_policy_target': "def f(batch):\n    return batch['policy_target']\n",
}


def scan_snippets(snippets):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for base in TREES:
            (root / base).mkdir(parents=True)
        for name, text in snippets.items():
            (root / 'scripts' / f'planted_{name}.py').write_text(text)
        return scan(root)


class GuardTests(unittest.TestCase):
    def test_the_key_with_any_value_refuses_the_row(self):
        for value in MARKERS:
            with self.subTest(value=value):
                row = {'played_action_index': 4, ACK_KEY: value}
                self.assertTrue(is_unacknowledged(row))
                with self.assertRaises(UnacknowledgedRow) as refused:
                    require_acknowledged(row)
                self.assertEqual(refused.exception.code, CODE)

    def test_an_unmarked_row_is_returned_unchanged(self):
        row = {'played_action_index': 4, 'decision_index': 0}
        self.assertIs(require_acknowledged(row), row)
        self.assertFalse(is_unacknowledged(row))
        self.assertFalse(is_unacknowledged(None))


class LoaderTests(unittest.TestCase):
    def lines(self, marker):
        return [json.dumps(dict(decision_index=0, played_action_index=1)), '',
                json.dumps({'decision_index': 1, 'played_action_index': 4, ACK_KEY: marker}),
                json.dumps(dict(decision_index=2, played_action_index=0))]

    def test_refuse_raises_at_the_first_marked_row_whatever_its_value(self):
        for marker in MARKERS:
            with self.subTest(marker=marker):
                with self.assertRaises(UnacknowledgedRow):
                    read_rows(self.lines(marker))

    def test_skip_keeps_the_others_with_their_line_numbers_and_records_the_index(self):
        for marker in MARKERS:
            with self.subTest(marker=marker):
                rows = read_rows(self.lines(marker), unacknowledged='skip')
                self.assertIsInstance(rows, Rows)
                self.assertEqual(([r['decision_index'] for r in rows], rows.numbers, rows.skipped), ([0, 2], [1, 4], [1]))

    def test_sources_missing_blank_lines_and_parse_errors(self):
        text = '\n'.join(self.lines('closed')).encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 't.jsonl'
            path.write_bytes(text)
            for source in (path, str(path), text, text.decode().splitlines()):
                self.assertEqual(read_rows(source, unacknowledged='skip').skipped, [1])
            self.assertEqual(list(read_rows(Path(directory) / 'none.jsonl')), [])
            with self.assertRaises(FileNotFoundError):
                read_rows(Path(directory) / 'none.jsonl', missing='raise')
        with self.assertRaises(ValueError):
            read_rows(['{}', ''], skip_blank=False)
        with self.assertRaises(ValueError):
            read_rows(['{', '{}'])
        self.assertEqual(list(read_rows(['{', '{}'], parse_errors='skip')), [{}])
        with self.assertRaises(ValueError):
            read_rows([], unacknowledged='ignore')


class SourceScanTests(unittest.TestCase):
    def test_no_read_of_these_keys_outside_the_loader_or_a_guard_unless_exempt(self):
        found = scan()
        violations = {site: v['violations'] for site, v in found.items() if v['violations'] and site not in EXEMPT}
        self.assertEqual(violations, {}, 'a read of a live telemetry key on a row that did not come from depthn_row_ack.read_rows')
        self.assertTrue(all(EXEMPT[s] for s in EXEMPT))

    def test_the_exempt_list_has_no_stale_entries(self):
        found = scan()
        self.assertEqual({s for s in EXEMPT if not found.get(s, {}).get('violations')}, set())

    def test_the_registry_is_exactly_the_functions_that_call_the_loader(self):
        found = scan()
        self.assertEqual({s for s, v in found.items() if v['loader']}, set(REGISTRY))

    def test_every_registered_entry_point_has_its_test(self):
        for site, test in REGISTRY.items():
            with self.subTest(site=site):
                if test.startswith('tests.'):
                    module, cls, name = test.rsplit('.', 2)
                    owner = getattr(importlib.import_module(module), cls)
                else:
                    cls, name = test.split('.')
                    owner = globals()[cls]
                self.assertTrue(callable(getattr(owner, name, None)), test)

    def test_every_planted_reader_makes_the_scan_fail(self):
        found = scan_snippets(PLANTED)
        for name in PLANTED:
            with self.subTest(planted=name):
                self.assertTrue(found.get(f'scripts/planted_{name}.py::f', {}).get('violations'), name)

    def test_the_guarded_controls_pass(self):
        found = scan_snippets(CONTROLS)
        for name in CONTROLS:
            with self.subTest(control=name):
                self.assertEqual(found.get(f'scripts/planted_{name}.py::f', {}).get('violations', []), [], name)


class RebuildOutputTests(unittest.TestCase):
    """A reader never deletes: the rebuild refuses an output overlapping its input (symlinks followed) and a stale mirror for
    a game the source now refuses, before writing or removing anything."""

    def args(self, run, out):
        from types import SimpleNamespace as NS
        return NS(run_directory=str(run), out=str(out), ordinals=None, shard=0, shards=1)

    def snapshot(self, run):
        return {str(p.relative_to(run)): p.read_bytes() for p in sorted(Path(run).rglob('*')) if p.is_file()}

    def test_an_overlapping_output_is_refused_and_the_source_survives(self):
        from gpu_engine import fp_journal_rebuild as jr
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('closed', marked_owner='p1'))
            before = self.snapshot(run)
            for out in (Path(directory), run, run / 'out', run.parent / 'run' / 'results'):
                with self.subTest(out=str(out)):
                    with self.assertRaises(jr.OutputRefused):
                        jr.run_shard(self.args(run, out))
                    self.assertEqual(self.snapshot(run), before)
            link = Path(directory) / 'elsewhere'
            link.mkdir()
            (link / 'run').symlink_to(run)   # OUT/run is a symlink to the input run
            with self.assertRaises(jr.OutputRefused):
                jr.run_shard(self.args(run, link))
            self.assertEqual(self.snapshot(run), before)

    def test_a_stale_mirror_for_a_refused_game_stops_the_run_naming_it_and_nothing_is_removed(self):
        from gpu_engine import fp_journal_rebuild as jr
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('abandoned', marked_owner='p2'))
            out = Path(directory) / 'out'
            stale = out / 'run' / 'results' / '0.json'
            stale.parent.mkdir(parents=True)
            stale.write_text('{"from": "an earlier run"}\n')
            before = self.snapshot(run)
            with self.assertRaises(jr.OutputRefused) as refused:
                jr.run_shard(self.args(run, out))
            self.assertIn('game 0', str(refused.exception))
            self.assertIn(str(stale), str(refused.exception))
            self.assertEqual(stale.read_text(), '{"from": "an earlier run"}\n')
            self.assertEqual(self.snapshot(run), before)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ['run'])   # nothing else written

    def test_a_hard_link_or_a_symlink_at_an_output_path_is_refused_and_the_source_is_unchanged(self):
        from gpu_engine import fp_journal_rebuild as jr
        import os
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('closed', marked_owner='p1'))
            source = run / 'results' / '0.json'
            before = self.snapshot(run)
            for kind in ('hard link', 'symlink'):
                for rel in ('run/results/0.json', 'games-0.jsonl', 'shard-0.json'):
                    with self.subTest(kind=kind, path=rel):
                        out = Path(directory) / f'out-{kind[0]}-{rel.replace("/", "_")}'
                        target = out / rel
                        target.parent.mkdir(parents=True)
                        (os.link if kind == 'hard link' else os.symlink)(source, target)
                        with self.assertRaises(jr.OutputRefused) as refused:
                            jr.run_shard(self.args(run, out))
                        self.assertIn('already exists', str(refused.exception))
                        with self.assertRaises(jr.OutputRefused):   # and the write itself, should one appear after the checks
                            jr.create(target, 'overwritten\n')
                        self.assertEqual(self.snapshot(run), before)

    def test_the_writer_never_writes_through_an_existing_path(self):
        from gpu_engine import fp_journal_rebuild as jr
        text = Path(jr.__file__).read_text()
        self.assertNotIn('.write_text(', text)
        self.assertNotIn('.write_bytes(', text)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'new.json'
            jr.create(path, 'one\n')
            with self.assertRaises(jr.OutputRefused):
                jr.create(path, 'two\n')
            self.assertEqual(path.read_text(), 'one\n')

    def test_a_rerun_over_its_own_outputs_is_refused(self):
        from gpu_engine import fp_journal_rebuild as jr
        import contextlib, io
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('closed', marked_owner='p1'))
            out = Path(directory) / 'out'
            before = self.snapshot(run)
            with contextlib.redirect_stdout(io.StringIO()):
                jr.run_shard(self.args(run, out))   # the game is refused; the shard reports are written
            reports = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
            self.assertEqual(sorted(reports), ['games-0.jsonl', 'shard-0.json'])
            with self.assertRaises(jr.OutputRefused) as refused:
                jr.run_shard(self.args(run, out))
            self.assertIn('fresh output directory', str(refused.exception))
            self.assertEqual({p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}, reports)
            self.assertEqual(self.snapshot(run), before)

    def test_a_case_alias_of_the_input_is_the_same_directory(self):
        """On a case-insensitive filesystem a differently capitalised spelling of the run is the run: refused by identity
        (device and inode), whatever the spelling. On a case-sensitive one the alias does not exist, and the identity
        check and exclusive creation are what cover it."""
        from gpu_engine import fp_journal_rebuild as jr
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('closed', marked_owner='p1'))
            before = self.snapshot(run)
            alias = Path(directory) / 'RUN'
            if alias.exists():   # case-insensitive
                for out in (alias, alias / 'out', alias / 'results'):
                    with self.subTest(out=str(out)):
                        with self.assertRaises(jr.OutputRefused):
                            jr.run_shard(self.args(run, out))
                        self.assertEqual(self.snapshot(run), before)
            else:
                self.assertFalse(alias.exists())
                self.assertEqual(jr._identity(run), jr._identity(Path(directory) / '.' / 'run'))

    def test_the_command_line_reports_the_refusal(self):
        from gpu_engine import fp_journal_rebuild as jr
        import contextlib, io
        with tempfile.TemporaryDirectory() as directory:
            run = write_run(Path(directory) / 'run', rows_with('closed', marked_owner='p1'))
            before = self.snapshot(run)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(jr.main([str(run), directory]), 2)
            self.assertIn('refused', err.getvalue())
            self.assertEqual(self.snapshot(run), before)


# ---- the readers ----------------------------------------------------------------------------------------------------------
def rows_with(marker, *, marked_owner):
    """Two decision rows of seat p1 (ours: Foul Play is p2) and one of the marked row's seat, the marked one carrying the
    acknowledgement key with `marker`."""
    rows = [dict(schema='depthn-live.decision.v1', owner='p1', decision_index=0, played_action_index=1, turn=1,
                 greedy=dict(action_index=1), search=dict(policy_target=[1.] + [0.] * 8))]
    marked = dict(schema='depthn-live.decision.v1', owner=marked_owner, decision_index=1, played_action_index=4, turn=2,
                  greedy=dict(action_index=0), search=dict(policy_target=[0.] * 4 + [1.] + [0.] * 4))
    marked[ACK_KEY] = marker
    return rows + [marked]


def cases():
    for marker in MARKERS:
        for owner in ('p1', 'p2'):
            yield marker, owner


def write_run(directory, rows, *, journal=True):
    run = Path(directory)
    for name in ('results', 'telemetry', 'owning-wire', 'requests'):
        (run / name).mkdir(parents=True, exist_ok=True)
    result = dict(status='COMPLETE', cell=dict(seed=1, fp_seed=2, seat=0, ordinal=0),
                  source_game=dict(seed=1, opponent_moves=[dict(round=0, seat='p2', choice='move 1', action=0)] if journal else []),
                  benchmark=dict(foulplay_player='p2'))
    (run / 'results' / '0.json').write_text(json.dumps(result))
    (run / 'telemetry' / '0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (run / 'owning-wire' / '0.jsonl').write_text('')
    (run / 'requests' / '0.json').write_text(json.dumps(dict(base_config={})))
    return run


class ReaderTests(unittest.TestCase):
    def test_fp_journal_rebuild_refuses_the_game(self):
        from gpu_engine import fp_journal_rebuild as jr
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                run = write_run(directory, rows_with(marker, marked_owner=owner))
                self.assertEqual(jr.load(run, 0), (None, 'unacknowledged_row'))

    def test_fp_reply_data_refuses_the_game(self):
        from gpu_engine import fp_reply_data as data
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                run = write_run(directory, rows_with(marker, marked_owner=owner))
                self.assertEqual(data.load_game(run, run / 'results' / '0.json'), (None, 'unacknowledged_row'))

    def test_opponent_view_parity_refuses_the_cell(self):
        from scripts import depthn_opponent_view_parity as parity
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                run = write_run(directory, rows_with(marker, marked_owner=owner))
                with self.assertRaises(parity.CellError) as refused:
                    parity.load_game(run, dict(ordinal=0, seed=1))
                self.assertEqual(refused.exception.kind, 'unacknowledged_row')

    def test_fp_journal_archive_refuses_the_input_before_reading_a_correction(self):
        from gpu_engine import fp_journal_archive as archive
        for marker, owner in cases():
            for correction in (False, True):
                with self.subTest(marker=marker, owner=owner, correction=correction), tempfile.TemporaryDirectory() as directory:
                    rows = rows_with(marker, marked_owner=owner)
                    if correction:   # a marked trapped-switch correction after an unmarked switch: refused, nothing mutated
                        rows = [dict(rows[0], played_action_index=5),
                                {'schema': 'v2f.trapped-switch.v1', 'decision_index': 0, 'played_action_index': 2,
                                 'attempted_action_index': 5, ACK_KEY: marker}]
                    path = Path(directory) / 'actions.jsonl'
                    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                    row = dict(own_seat='p1', own_decision_count=2, telemetry_path=str(path), telemetry_sha256=archive.file_sha256(path))
                    original = archive._row_contract
                    archive._row_contract = lambda r: None
                    try:
                        with self.assertRaises(archive.ArchiveError) as refused:
                            archive.load_own_actions(row)
                    finally:
                        archive._row_contract = original
                    self.assertEqual(refused.exception.code, 'unacknowledged_own_action')

    def test_depthn_rr_reprice_skips_and_counts_per_call_and_live_fields_refuses(self):
        from scripts import depthn_rr_reprice as reprice
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / '0.jsonl'
                rows = rows_with(marker, marked_owner=owner)
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                for _ in range(2):   # invocation-local: a second call reports its own count, not an accumulated one
                    index, duplicated, unacknowledged = reprice.live_index(path)
                    self.assertEqual((sorted(index), duplicated, unacknowledged), ([0], [], [1]))
                with self.assertRaises(UnacknowledgedRow):
                    reprice.live_fields(rows[1])
                self.assertEqual(reprice.live_fields(rows[0])['played_action_index'], 1)

    def test_depthn_rr_score_never_uses_a_marked_rows_search_target(self):
        from scripts import depthn_rr_score as score
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                run = write_run(directory, rows_with(marker, marked_owner=owner))
                d = score.RunDirectory(run)
                self.assertIsNone(d.policy_target(0, 1))
                self.assertEqual(d.policy_target(0, 0), [1.] + [0.] * 8)
                self.assertEqual(d.unacknowledged_rows, 1)

    def test_the_panel_never_counts_a_marked_row_as_a_decision(self):
        from pokezero import depthn_live_panel as panel
        for marker, owner in cases():
            with self.subTest(marker=marker, owner=owner), tempfile.TemporaryDirectory() as directory:
                run = write_run(directory, rows_with(marker, marked_owner=owner))
                self.assertEqual([r['decision_index'] for r in panel.telemetry_rows(run, 0)], [0])
                with self.assertRaisesRegex(ValueError, 'never acknowledged'):
                    panel.decisions(rows_with(marker, marked_owner=owner)[1:], deadline=3.)


if __name__ == '__main__':
    unittest.main()
