"""The random-play pin-move gate issues no qualifying result from aggregates.

A closed receipt holds aggregate counts and divergence records, not per-pair rows or observed directed firings, so
every public function and command-line output of gpu_engine/pin_gate_receipt.py and gpu_engine/pin_gate.py reports a
non-qualifying form check. These tests build receipts from aggregates alone (no rows, asserted totals, asserted
directed hits, one-sided equal-Speed order counts) and check that no return value, JSON field, Markdown line or exit
status of either module reads as a pass.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from gpu_engine import pin_gate as gate  # noqa: E402
from gpu_engine import pin_gate_receipt as pgr  # noqa: E402

_RANGE = (3508000000, 3508020000)
_OTHER_REVISION = 'f76228a1' + '0' * 32
# A field or key that names a pass or a verdict, and text that says pass.
_PASS_NAME = re.compile(r'(?i)pass|verdict')
_PASS_TEXT = re.compile(r'(?i)\bpass(?:ed|es|ing)?\b|gate[_ ]pass')


def _pass_sites(value, path='$'):
    """Every place in a returned value that reads as a pass: a key or record field named for a pass or a verdict,
    a `qualifying` that is not exact False, or text that says pass."""
    sites = []
    if isinstance(value, tuple) and hasattr(type(value), '_fields'):
        value = dict(zip(type(value)._fields, tuple.__iter__(value)))
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and _PASS_NAME.search(key):
                sites.append(f'{path}.{key}')
            if key == 'qualifying' and item is not False:
                sites.append(f'{path}.{key}={item!r}')
            sites += _pass_sites(item, f'{path}.{key}')
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            sites += _pass_sites(item, f'{path}[{index}]')
    elif isinstance(value, str) and _PASS_TEXT.search(value):
        sites.append(f'{path}={value[:80]!r}')
    return sites


def _unreachable():
    return pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)


def _reproduction_inputs():
    """The aggregates-only receipt: no divergence records or pair rows, 4,000 pairs asserted matched through turn 1,
    20 asserted directed hits per cause with no case records, and every equal-Speed order taken by p1."""
    return dict(
        source_commit='a' * 40,
        source_sha256=pgr.combine_source_hashes({'gpu_engine/pin_gate.py': 'b' * 64}),
        showdown_commit=pgr.SHOWDOWN_REVISION,
        pool_sha256='c' * 64,
        format_id=gate.SLEEP_CLAUSE_FORMAT,
        first_game=0,
        games=4000,
        constructor_range=list(_RANGE),
        status_counts={'MATCHED_THROUGH_TURN1': 4000},
        causes={cid: dict(random_triggers=0, directed_triggers=20, mismatches=0) for cid in pgr.CAUSE_IDS},
        equal_speed_order_counts={'p1_first': 20, 'p2_first': 0, 'phazing_drag_ties': 0},
        first_divergences=[],
        directed_first_divergences=[],
        unreachable_causes=_unreachable(),
        registered_range=list(_RANGE),
    )


def _reader(games):
    return dict(expected_pairs=games, registered_range=_RANGE, unreachable_declarations=_unreachable())


def _random_play(*, games, status, triggers, order, full_state=True, turn_cap=200):
    return dict(first_game=0, games=games, constructor_range=list(_RANGE), status_counts=status, triggers=triggers,
                mismatches_by_cause=gate.empty_trigger_counts(), order_counts=order, first_divergences=[],
                harness_errors=0, skips=0, unattributed_mismatches=0, full_state=full_state, turn_cap=turn_cap,
                workers=1, wall_seconds=1.0)


def _directed(*, triggers, order):
    return dict(triggers=triggers, mismatches_by_cause=gate.empty_trigger_counts(), order_counts=order,
                directed_first_divergences=[], additional_directed_checks={}, harness_errors=0, skips=0,
                scenario_count=30, total_cases=240, wall_seconds=1.0, status_counts={'EXACT': 240})


def _one_turn_summary():
    """The reproduction as the writer sees it: a summary comparison capped at one turn."""
    return (_random_play(games=4000, status={'MATCHED_THROUGH_TURN1': 4000}, triggers=gate.empty_trigger_counts(),
                         order={'p1_first': 0, 'p2_first': 0, 'phazing_drag_ties': 0}, full_state=False, turn_cap=1),
            _directed(triggers={cid: 20 for cid in gate.CAUSE_IDS}, order={'p1_first': 20, 'p2_first': 0, 'phazing_drag_ties': 0}))


def _real_shaped():
    """A full-protocol run: 200 pairs to battle end, every cause but Grudge directed 24 times."""
    rand_triggers = dict(gate.empty_trigger_counts(), equal_speed_switch_in=10)
    return (_random_play(games=200, status={'MATCHED_TERMINAL': 200}, triggers=rand_triggers,
                         order={'p1_first': 6, 'p2_first': 4, 'phazing_drag_ties': 0}),
            _directed(triggers={cid: (0 if cid == 'grudge_recoil_ko' else 24) for cid in gate.CAUSE_IDS},
                      order={'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 0}))


def _closed(random_play, directed):
    return gate.build_closed_receipt(
        source_commit='a' * 40, source_sha256=pgr.combine_source_hashes({'gpu_engine/pin_gate.py': 'b' * 64}),
        showdown_commit=pgr.SHOWDOWN_REVISION, pool_sha256='c' * 64, format_id=gate.SLEEP_CLAUSE_FORMAT,
        random_play=random_play, directed_scenarios=directed, unreachable_causes=_unreachable(),
        declared_mismatches=None, registered_range=list(_RANGE))


def _detail(random_play, directed, census):
    return gate.build_receipt(
        source_commit='a' * 40, showdown_root='/data/showdown-december', showdown_commit=pgr.SHOWDOWN_REVISION,
        team_pool='pool.npz', team_pool_sha256='c' * 64, format_id=gate.SLEEP_CLAUSE_FORMAT,
        random_play=random_play, directed_scenarios=directed, grudge_census=census)


def _public_callables(module):
    return {name for name, value in vars(module).items()
            if not name.startswith('_') and callable(value) and getattr(value, '__module__', None) == module.__name__}


# Every public callable, by what it does. The receipt readers and writers are called on the reproduction below; the
# rest compute no gate result (validators, loaders, detectors, runners), and the source scan covers them all.
RECEIPT_SURFACE = {
    'make_receipt': 'writes a closed receipt with a non-qualifying form check',
    'nonqualifying_form_check': 'form check; returns a FormCheck record',
    'validate_receipt': 'compatibility name; refuses with VerdictUnavailable',
}
RECEIPT_OTHER = {
    'Refused', 'VerdictUnavailable', 'exact_int', 'exact_nonneg_int', 'exact_pos_int', 'exact_bool', 'exact_str',
    'exact_seed', 'directed_key', 'exact_hex', 'nonempty_str', 'record_digest', 'CauseSpec', 'UnreachableCause',
    'DeclaredRandomMismatch', 'DeclaredDirectedMismatch', 'DeclaredMismatches', 'PinnedUnreachable', 'FormCheck',
    'validate_cause_spec', 'validate_unreachable_cause', 'validate_pinned_unreachable', 'census_proves_unreachable',
    'check_unreachable_declaration', 'validate_form_check', 'validate_declared_random_mismatch',
    'validate_declared_directed_mismatch', 'validate_declared_mismatches', 'validate_cause_registry',
    'check_exact_keys', 'reject_nonfinite_tree', 'is_matched_status', 'file_sha256', 'combine_source_hashes',
    'validate_registered_range', 'load_unreachable_declarations', 'declared_mismatches_from_json',
    'load_declared_mismatches',
}
GATE_SURFACE = {
    'build_closed_receipt': 'writes the closed receipt; refuses a run short of the full protocol',
    'build_receipt': 'detail report; summary is a non-qualifying form check',
    'render_receipt_markdown': 'Markdown report of the detail report',
    'main': 'command line: JSON, Markdown and exit status (the exit status is the witnessed verdict\'s)',
    'write_gate_verdict': 'the witnessed verdict (pin_gate_witness) over per-pair rows and directed case records',
}
GATE_OTHER = {
    'toid', 'sha256_file', 'source_file_hashes', 'combine_source_hashes', 'is_matched_status', 'empty_trigger_counts',
    'empty_order_counts', 'detect_initial_triggers', 'new_game_tracker_state', 'detect_step_triggers',
    'attribute_mismatch', 'GameStepObserver', 'ShowdownRevisionMismatch', 'SourceCommitMismatch', 'CompiledTreeMismatch',
    'source_commit_identity', 'run_grudge_census', 'run_random_play',
    'discover_directed_scenarios', 'directed_case_divergences', 'reconcile_directed_counts', 'run_directed_scenarios',
    'state_digest', 'legal_map_digest', 'chance_roles', 'detect_directed_case_triggers',
}


def _source_pass_sites(path):
    """Pass words in a module's source, outside docstrings and refusals: a dict key, keyword argument, subscript or
    attribute named for a pass or a verdict, or any other string constant that says pass."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            skipped.update(id(n) for n in ast.walk(node))
        # A membership test ('passed' in stored) reads a key in order to refuse it; it emits nothing.
        if isinstance(node, ast.Compare) and all(isinstance(op, (ast.In, ast.NotIn)) for op in node.ops):
            skipped.add(id(node.left))
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skipped.add(id(first.value))
    sites = []
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        names = []
        if isinstance(node, ast.Dict):
            names += [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif isinstance(node, ast.keyword) and node.arg:
            names.append(node.arg)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            names.append(node.slice.value)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _PASS_TEXT.search(node.value):
            sites.append(f'{Path(path).name}:{node.lineno}: {node.value[:60]!r}')
        sites += [f'{Path(path).name}:{node.lineno}: {name}' for name in names
                  if _PASS_NAME.search(name) and name != 'VerdictUnavailable']
    return sites


class NonQualifyingGateTests(unittest.TestCase):
    """No public function or command-line output of the gate reads as a pass."""

    def test_aggregates_only_reproduction_yields_no_pass_from_any_reader(self):
        receipt = pgr.make_receipt(**_reproduction_inputs())
        self.assertEqual(_pass_sites(receipt), [])
        self.assertEqual(receipt['schema'], 'pokezero.pin_gate_receipt.v3')
        self.assertIs(receipt['form_check']['qualifying'], False)
        self.assertEqual(receipt['form_check']['reason'], pgr.NONQUALIFYING_REASON)
        self.assertEqual(receipt['form_check']['findings'], [])
        # The form check succeeds on these aggregates and still says nothing that reads as a pass.
        form = pgr.nonqualifying_form_check(receipt, **_reader(4000))
        self.assertIs(type(form), pgr.FormCheck)
        self.assertEqual(_pass_sites(form), [])
        self.assertIs(form.qualifying, False)
        self.assertEqual(form.findings, ())
        self.assertEqual([f for f in pgr.FormCheck._fields if _PASS_NAME.search(f)], [])
        self.assertIn('per-pair rows', pgr.NONQUALIFYING_REASON)
        self.assertIn('NON-QUALIFYING', pgr.nonqualifying_form_check.__doc__)
        # Asking for a verdict is refused by name.
        with self.assertRaises(pgr.Refused) as refused:
            pgr.validate_receipt(receipt, **_reader(4000))
        self.assertIs(type(refused.exception), pgr.VerdictUnavailable)
        self.assertFalse(hasattr(pgr, 'evaluate_verdict'))
        # The same evidence in the previous schema, which stored an aggregate verdict, is refused on read.
        old = {k: v for k, v in receipt.items() if k != 'form_check'}
        old.update(schema='pokezero.pin_gate_receipt.v2',
                   verdict=dict(passed=True, failures=[], waived_random_observations=0, random_waiver_keys=0,
                                waived_directed_observations=0, directed_waiver_keys=0))
        with self.assertRaises(pgr.Refused) as refused:
            pgr.nonqualifying_form_check(old, **_reader(4000))
        self.assertIs(type(refused.exception), pgr.VerdictUnavailable)
        # A passed field inside the form check is refused too.
        stored_pass = dict(receipt, form_check=dict(receipt['form_check'], passed=True))
        with self.assertRaises(pgr.Refused) as refused:
            pgr.nonqualifying_form_check(stored_pass, **_reader(4000))
        self.assertIs(type(refused.exception), pgr.VerdictUnavailable)

    def test_public_surface_is_enumerated_and_none_returns_a_pass(self):
        self.assertEqual(_public_callables(pgr), set(RECEIPT_SURFACE) | RECEIPT_OTHER)
        self.assertEqual(_public_callables(gate), set(GATE_SURFACE) | GATE_OTHER)
        self.assertEqual([s for p in ('gpu_engine/pin_gate_receipt.py', 'gpu_engine/pin_gate.py')
                          for s in _source_pass_sites(ROOT / p)], [])
        # The receipt readers and writers, called on the reproduction.
        receipt = pgr.make_receipt(**_reproduction_inputs())
        self.assertEqual(_pass_sites(receipt), [])
        self.assertEqual(_pass_sites(pgr.nonqualifying_form_check(receipt, **_reader(4000))), [])
        with self.assertRaises(pgr.VerdictUnavailable):
            pgr.validate_receipt(receipt, **_reader(4000))
        with self.assertRaises(pgr.Refused):
            _closed(*_one_turn_summary())
        closed = _closed(*_real_shaped())
        self.assertEqual(_pass_sites(closed), [])
        for random_play, directed in (_one_turn_summary(), _real_shaped()):
            detail = _detail(random_play, directed, json.loads(gate.DEFAULT_GRUDGE_CENSUS.read_text()))
            self.assertEqual(_pass_sites(detail), [])
            self.assertEqual(_PASS_TEXT.findall(gate.render_receipt_markdown(detail)), [])

    def test_markdown_reproduction_with_loosely_typed_census_has_no_pass(self):
        random_play, directed = _real_shaped()
        for grudge_sets in (False, 0.0, 0):
            with self.subTest(grudge_sets=grudge_sets):
                census = dict(showdown_commit=pgr.SHOWDOWN_REVISION, species_count=220, roles_count=396,
                              grudge_sets=grudge_sets, conclusion='NO_SET_CARRIES_GRUDGE')
                detail = _detail(random_play, directed, census)
                self.assertEqual(_pass_sites(detail), [])
                self.assertIs(detail['summary']['qualifying'], False)
                markdown = gate.render_receipt_markdown(detail)
                self.assertEqual(_PASS_TEXT.findall(markdown), [])
                self.assertIn('non-qualifying form check', markdown)

    def test_one_turn_summary_is_refused_by_the_writer(self):
        summary, directed = _one_turn_summary()
        shapes = dict(
            summary_one_turn=summary,
            full_state_one_turn=dict(summary, full_state=True),
            summary_full_cap=dict(summary, turn_cap=200),
            full_state_full_cap_matched_through_turn_one=dict(summary, full_state=True, turn_cap=200),
            full_state_missing={k: v for k, v in summary.items() if k != 'full_state'},
            full_state_truthy_int=dict(summary, full_state=1, turn_cap=200),
        )
        for name, random_play in shapes.items():
            with self.subTest(shape=name):
                with self.assertRaises(pgr.Refused):
                    _closed(random_play, directed)
        closed = _closed(*_real_shaped())   # control: the full protocol is admitted
        self.assertIs(closed['protocol_completed'], True)
        self.assertEqual(closed['form_check']['findings'], [])
        self.assertIs(closed['form_check']['qualifying'], False)

    @contextlib.contextmanager
    def _cli(self, random_play, directed, *, head=pgr.SHOWDOWN_REVISION, source=('a' * 40, True), tree_pinned=True):
        """A gate command line over fake runners; yields run(extra_args) -> (exit status, outputs, stdout)."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            showdown = td / 'showdown'
            (showdown / '.git').mkdir(parents=True)
            (showdown / '.git/HEAD').write_text(head + '\n')
            pool = td / 'pool.npz'
            pool.write_bytes(b'pool')
            out = td / 'out'
            base = ['--team-pool', str(pool), '--showdown-root', str(showdown), '--out', str(out),
                    '--grudge-census', str(gate.DEFAULT_GRUDGE_CENSUS),
                    '--expected-pool-sha', hashlib.sha256(b'pool').hexdigest()]

            def run(*extra, replace=None):
                argv = list(base)
                for flag, value in (replace or {}).items():
                    index = argv.index(flag)
                    if value is None:
                        del argv[index:index + 2]
                    else:
                        argv[index + 1] = value
                stdout = io.StringIO()
                # The fake checkout has no simulator build; its compiled-tree check is stood in for here, and
                # exercised for real (no stand-in) by test_cli_refuses_a_checkout_whose_compiled_tree_is_not_pinned.
                tree = (patch.object(gate, '_require_engine_compiled_tree', return_value='tree') if tree_pinned
                        else contextlib.nullcontext())
                with patch.object(gate, 'run_random_play', return_value=random_play), \
                        patch.object(gate, 'run_directed_scenarios', return_value=directed), \
                        patch.object(gate, 'source_commit_identity', return_value=source), tree, \
                        contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                    try:
                        gate.main(argv + list(extra))
                    except SystemExit as exited:
                        code = exited.code
                    else:
                        code = None
                outputs = {name: (out / name).read_text(encoding='utf-8') for name in
                           ('pin_gate_receipt.json', 'pin_gate_receipt.md', 'pin_gate_detail.json') if (out / name).exists()}
                return code, outputs, stdout.getvalue()

            yield run, td

    def _run_main(self, random_play, directed):
        with self._cli(random_play, directed) as (run, _):
            code, outputs, stdout = run()
        return (code, json.loads(outputs['pin_gate_receipt.json']), outputs['pin_gate_receipt.md'],
                json.loads(outputs['pin_gate_detail.json']), stdout)

    def test_cli_json_markdown_and_exit_status_agree(self):
        # The exit status is the witnessed verdict's (write_gate_verdict); these runs have no per-pair rows, so it refuses.
        cases = dict(reproduction=(_one_turn_summary(), 1, False), real_shaped=(_real_shaped(), 1, True))
        for name, ((random_play, directed), expected_exit, closed) in cases.items():
            with self.subTest(case=name):
                code, written, markdown, detail, stdout = self._run_main(random_play, directed)
                # JSON: the closed receipt's form check, or the detail report when no closed receipt was admitted.
                self.assertEqual(_pass_sites(written), [])
                self.assertEqual(_pass_sites(detail), [])
                if closed:
                    self.assertEqual(written['schema'], pgr.SCHEMA)
                    self.assertIs(written['form_check']['qualifying'], False)
                    self.assertEqual(written['form_check']['reason'], pgr.NONQUALIFYING_REASON)
                else:
                    self.assertNotIn('form_check', written)
                    self.assertIn('closed receipt refused', stdout)
                self.assertIs(detail['summary']['qualifying'], False)
                # Markdown and standard output.
                self.assertEqual(_PASS_TEXT.findall(markdown), [])
                self.assertEqual(_PASS_TEXT.findall(stdout), [])
                self.assertIn('non-qualifying form check', markdown)
                self.assertIn('non-qualifying form check', stdout)
                # Exit status: never 0 on the gate path.
                self.assertEqual(code, expected_exit)
                self.assertNotEqual(code, 0)

    def test_cli_input_identities_are_checked_before_anything_runs(self):
        random_play, directed = _real_shaped()
        with self._cli(random_play, directed) as (run, td):
            # Control: the committed inputs at the engine's revision write a closed receipt; the exit status is the
            # witnessed verdict's, which refuses here (no per-pair rows).
            code, outputs, _ = run()
            self.assertEqual(code, 1)
            self.assertIs(json.loads(outputs['pin_gate_receipt.json'])['form_check']['qualifying'], False)
            # The pool digest is required and checked.
            self.assertEqual(run(replace={'--expected-pool-sha': None})[0], 2)
            with self.assertRaises(pgr.Refused):
                run(replace={'--expected-pool-sha': '0' * 64})
            # An explicit revision other than the checkout's is refused by name.
            with self.assertRaises(pgr.Refused) as refused:
                run('--showdown-commit', _OTHER_REVISION)
            self.assertIs(type(refused.exception), gate.ShowdownRevisionMismatch)
            # Declarations and directed scenarios come only from the committed files.
            copy = td / 'copy.json'
            copy.write_text(gate.DEFAULT_DECLARED_MISMATCHES_FILE.read_text())
            for flag in ('--declared-mismatches', '--unreachable-file', '--scenario-dir'):
                with self.subTest(flag=flag):
                    with self.assertRaises(pgr.Refused):
                        run(flag, str(copy))
            # A census taken at another revision is not bound to this run.
            census = json.loads(gate.DEFAULT_GRUDGE_CENSUS.read_text())
            other = td / 'other_census.json'
            other.write_text(json.dumps(dict(census, showdown_commit=_OTHER_REVISION)))
            with self.assertRaises(pgr.Refused):
                run(replace={'--grudge-census': str(other)})
            with self.assertRaises(pgr.Refused):
                run(replace={'--grudge-census': str(td / 'missing.json')})
        # A Showdown checkout at another revision is refused, whatever the arguments say.
        with self._cli(random_play, directed, head=_OTHER_REVISION) as (run, _):
            with self.assertRaises(pgr.Refused) as refused:
                run()
            self.assertIs(type(refused.exception), gate.ShowdownRevisionMismatch)
            with self.assertRaises(pgr.Refused):
                run('--showdown-commit', pgr.SHOWDOWN_REVISION)
        # Without a checkout the source commit is a claim: recorded as not verified, never as the identity.
        with self._cli(random_play, directed, source=('d' * 40, False)) as (run, _):
            code, outputs, _ = run()
            self.assertEqual(code, 1)
            self.assertIs(json.loads(outputs['pin_gate_receipt.json'])['source_commit_verified'], False)
            self.assertIs(json.loads(outputs['pin_gate_detail.json'])['source_commit_verified'], False)
            self.assertIn('claimed, not verified', outputs['pin_gate_receipt.md'])

    def test_cli_refuses_a_checkout_whose_compiled_tree_is_not_pinned(self):
        # git names the engine's commit, but the files the simulator runs are not the pinned build: refused by name,
        # before anything runs or writes.
        random_play, directed = _real_shaped()
        with self._cli(random_play, directed, tree_pinned=False) as (run, td):
            with self.assertRaises(pgr.Refused) as refused:
                run()
            self.assertIs(type(refused.exception), gate.CompiledTreeMismatch)
            (td / 'showdown/dist/data').mkdir(parents=True)
            (td / 'showdown/dist/data/moves.js').write_text('exports.Moves = {};\n')
            with self.assertRaises(pgr.Refused) as refused:
                run()
            self.assertIs(type(refused.exception), gate.CompiledTreeMismatch)
            self.assertIn(gate._measure_compiled_tree(td / 'showdown'), str(refused.exception))
            self.assertFalse((td / 'out').exists())

    def test_compiled_tree_is_measured_from_the_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'dist/sim').mkdir(parents=True)
            (root / 'dist/sim/battle.js').write_text('a\n')
            (root / 'dist/data').mkdir()
            (root / 'dist/data/moves.json').write_text('{}\n')
            (root / 'dist/README.md').write_text('not measured\n')
            first = gate._measure_compiled_tree(root)
            (root / 'dist/README.md').write_text('still not measured\n')
            self.assertEqual(gate._measure_compiled_tree(root), first)
            (root / 'dist/sim/battle.js').write_text('b\n')
            changed = gate._measure_compiled_tree(root)
            self.assertNotEqual(changed, first)
            (root / 'dist/sim/battle.js').rename(root / 'dist/sim/other.js')
            self.assertNotEqual(gate._measure_compiled_tree(root), changed)   # the path is measured too
            with self.assertRaises(pgr.Refused) as refused:
                gate._require_engine_compiled_tree(root)
            self.assertIs(type(refused.exception), gate.CompiledTreeMismatch)
            # the pin is the rule-set registry's record for the engine revision
            from pokezero import rulesets
            from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
            self.assertEqual(gate._engine_compiled_tree_pin(),
                             next(r.simulator_compiled_tree_sha256 for r in rulesets.RULESETS.values()
                                  if r.mechanics_revision == ENGINE_MECHANICS_REVISION))
            # the measure is the declared route's (gender_policy.cjs compiledTree), where Node is present
            node = os.environ.get('A_NODE') or shutil.which('node')
            if node:
                code = 'const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));'
                tree = json.loads(subprocess.check_output([node, '-e', code, str(ROOT / 'gpu_engine/gender_policy.cjs'),
                                                           str(root / 'dist')], text=True, timeout=120))
                self.assertEqual(tree['sha256'], gate._measure_compiled_tree(root))

    @unittest.skipUnless(os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'), 'the verified December checkout')
    def test_the_verified_december_checkout_measures_to_the_pin(self):
        root = Path(os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
        self.assertEqual(gate._require_engine_compiled_tree(root), gate._engine_compiled_tree_pin())

    def test_source_commit_claim_is_checked_against_a_checkout(self):
        with patch.object(gate, '_checkout_source_commit', return_value='e' * 40):
            with patch.dict(os.environ, {'V2_SOURCE_COMMIT': 'e' * 40}):
                self.assertEqual(gate.source_commit_identity(), ('e' * 40, True))
            with patch.dict(os.environ, {'V2_SOURCE_COMMIT': 'f' * 40}):
                with self.assertRaises(pgr.Refused) as refused:
                    gate.source_commit_identity()
                self.assertIs(type(refused.exception), gate.SourceCommitMismatch)
        with patch.object(gate, '_checkout_source_commit', return_value=None):
            with patch.dict(os.environ, {'V2_SOURCE_COMMIT': 'f' * 40}):
                self.assertEqual(gate.source_commit_identity(), ('f' * 40, False))

    def test_probe_and_fidelity_commands_require_the_pool_digest(self):
        from gpu_engine import effect_probe as probe
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as exited:
                probe.main(['scenario.json', '--team-pool', 'pool.npz', '--showdown-root', 'sd', '--out', 'out'])
        self.assertEqual(exited.exception.code, 2)
        self.assertIn('--expected-pool-sha', stderr.getvalue())
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src')]), PYTHONDONTWRITEBYTECODE='1')
        try:
            done = subprocess.run([sys.executable, '-m', 'gpu_engine.fidelity', '--team-pool', 'pool.npz',
                                   '--showdown-root', 'sd', '--out', 'out.json'], cwd=ROOT, env=env,
                                  capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired as error:
            self.fail(f'gpu_engine.fidelity did not parse its arguments within {error.timeout}s')
        self.assertEqual(done.returncode, 2, done.stderr[-2000:])
        self.assertIn('--expected-pool-sha', done.stderr)

    def test_explicit_revision_must_equal_the_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / '.git/refs/heads').mkdir(parents=True)
            (root / '.git/HEAD').write_text('ref: refs/heads/main\n')
            (root / '.git/refs/heads/main').write_text(pgr.SHOWDOWN_REVISION + '\n')
            self.assertEqual(gate._resolve_showdown_commit(root), pgr.SHOWDOWN_REVISION)
            self.assertEqual(gate._resolve_showdown_commit(root, pgr.SHOWDOWN_REVISION), pgr.SHOWDOWN_REVISION)
            with self.assertRaises(pgr.Refused) as refused:
                gate._resolve_showdown_commit(root, _OTHER_REVISION)
            self.assertIs(type(refused.exception), gate.ShowdownRevisionMismatch)
            with self.assertRaises(pgr.Refused) as refused:
                gate.run_grudge_census(root, showdown_commit=_OTHER_REVISION)
            self.assertIs(type(refused.exception), gate.ShowdownRevisionMismatch)
            # A checkout whose commit cannot be read does not take the argument instead.
            (root / '.git/refs/heads/main').unlink()
            with self.assertRaises(pgr.Refused) as refused:
                gate._resolve_showdown_commit(root, pgr.SHOWDOWN_REVISION)
            self.assertIs(type(refused.exception), gate.ShowdownRevisionMismatch)


if __name__ == '__main__':
    unittest.main()
