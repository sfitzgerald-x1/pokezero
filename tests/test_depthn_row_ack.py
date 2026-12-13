"""pokezero.depthn_row_ack: the one check before any field of a DepthN live telemetry row is read.

- The guard: the `acknowledgement` KEY, with any value, refuses the row.
- The source scan: every site in gpu_engine/, scripts/ and src/pokezero/ that parses these rows (reads played_action_index or
  attempted_action_index, compares the row or trapped-correction schema, opens a telemetry/ file) goes through the guard,
  directly or through a same-module helper that does, or is on EXEMPT with its reason. A reader added later without the
  guard fails here.
- Every reader, across the seven marker values (any value of the key) and both seats."""
import ast
import json
from pathlib import Path
import tempfile
import unittest

from pokezero.depthn_row_ack import ACK_KEY, CODE, UnacknowledgedRow, is_unacknowledged, require_acknowledged

ROOT = Path(__file__).resolve().parent.parent
MARKERS = ('abandoned', 'closed', 'unknown', None, '', False, 0)

# ---- the source scan ----------------------------------------------------------------------------------------------------
READ_KEYS = {'played_action_index', 'attempted_action_index'}
SCHEMAS = {'v2f.trapped-switch.v1', 'depthn-live.decision.v1'}
GUARDS = {'require_acknowledged', 'is_unacknowledged'}
EXEMPT = {
    'src/pokezero/depthn_live_actor.py::factory.policy.LivePolicy.reselect':
        'the producer: it updates the row it is building, before any reader sees it',
    'src/pokezero/depthn_live_panel.py::worker':
        'builds the telemetry path for the writer (the Runtime), reads nothing',
    'src/pokezero/depthn_live_panel.py::calibration_worker':
        'builds the telemetry path for the writer (the Runtime), reads nothing',
    'scripts/depthn_carry_audit.py::root_measures':
        "reads the re-pricer's output rows, whose live fields come from depthn_rr_reprice.live_index/live_fields (guarded)",
    'scripts/depthn_carry_audit.py::audit':
        "reads the re-pricer's output rows, whose live fields come from depthn_rr_reprice.live_index/live_fields (guarded)",
}


def _own_nodes(fn):
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _row_schema_bindings(tree):
    names, modules = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.endswith('depthn_live_actor'):
            names |= {a.asname or a.name for a in node.names if a.name == 'ROW_SCHEMA'}
        if isinstance(node, ast.ImportFrom):
            modules |= {a.asname or a.name for a in node.names if a.name == 'depthn_live_actor'}
        if isinstance(node, ast.Import):
            modules |= {a.asname or a.name for a in node.names if a.name.endswith('depthn_live_actor')}
    return names, modules


def _markers(fn, names, modules):
    found = set()
    for n in _own_nodes(fn):
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and isinstance(n.slice, ast.Constant) and n.slice.value in READ_KEYS:
            found.add('reads ' + n.slice.value)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'get' and n.args
                and isinstance(n.args[0], ast.Constant) and n.args[0].value in READ_KEYS):
            found.add('reads ' + n.args[0].value)
        if isinstance(n, ast.Compare):
            for side in (n.left, *n.comparators):
                if isinstance(side, ast.Constant) and side.value in SCHEMAS:
                    found.add('compares ' + side.value)
                if isinstance(side, ast.Name) and side.id in names:
                    found.add('compares ROW_SCHEMA')
                if (isinstance(side, ast.Attribute) and side.attr == 'ROW_SCHEMA' and isinstance(side.value, ast.Name)
                        and side.value.id in modules):
                    found.add('compares ROW_SCHEMA')
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and isinstance(n.right, ast.Constant) and n.right.value == 'telemetry':
            found.add('opens telemetry/')
    return found


def _calls(fn):
    out = set()
    for n in _own_nodes(fn):
        if isinstance(n, ast.Call):
            out.add(n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else None)
    return out - {None}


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


def scan(root=ROOT):
    """Every site, with its markers and whether it is guarded (directly, or by calling a same-module guarded function)."""
    sites = []
    for base in ('gpu_engine', 'scripts', 'src/pokezero'):
        for path in sorted((root / base).rglob('*.py')):
            rel = str(path.relative_to(root))
            if rel == 'src/pokezero/depthn_row_ack.py':
                continue
            tree = ast.parse(path.read_text())
            names, modules = _row_schema_bindings(tree)
            fns = dict(_functions(tree))
            guarded = {name.rsplit('.', 1)[-1] for name, fn in fns.items() if _calls(fn) & GUARDS}
            for name, fn in fns.items():
                markers = _markers(fn, names, modules)
                if markers:
                    calls = _calls(fn)
                    sites.append(dict(site=f'{rel}::{name}', markers=sorted(markers),
                                      guarded=bool(calls & GUARDS) or bool(calls & guarded)))
    return sites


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


class SourceScanTests(unittest.TestCase):
    def test_every_reading_site_goes_through_the_guard_or_is_exempt_with_a_reason(self):
        sites = scan()
        unguarded = [s for s in sites if not s['guarded'] and s['site'] not in EXEMPT]
        self.assertEqual(unguarded, [], 'a site reads DepthN telemetry rows without pokezero.depthn_row_ack')
        self.assertTrue(all(EXEMPT[s['site']] for s in sites if s['site'] in EXEMPT))

    def test_the_exempt_list_has_no_stale_entries(self):
        self.assertEqual(set(EXEMPT) - {s['site'] for s in scan()}, set())

    def test_the_scan_finds_a_reader_added_without_the_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for base in ('gpu_engine', 'scripts', 'src/pokezero'):
                (root / base).mkdir(parents=True)
            (root / 'scripts' / 'new_reader.py').write_text(
                "import json\n"
                "def actions(run, ordinal):\n"
                "    rows = [json.loads(x) for x in (run / 'telemetry' / f'{ordinal}.jsonl').read_text().splitlines()]\n"
                "    return [r['played_action_index'] for r in rows]\n"
                "def guarded(run, ordinal):\n"
                "    rows = [json.loads(x) for x in (run / 'telemetry' / f'{ordinal}.jsonl').read_text().splitlines()]\n"
                "    return [require_acknowledged(r)['played_action_index'] for r in rows]\n")
            found = {s['site']: s['guarded'] for s in scan(root)}
            self.assertEqual(found, {'scripts/new_reader.py::actions': False, 'scripts/new_reader.py::guarded': True})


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
        (run / name).mkdir(exist_ok=True)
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
