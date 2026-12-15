"""Mutation evidence for the random-play gate's fail-closed checks (gpu_engine/pin_gate_receipt.py, gpu_engine/pin_gate.py,
gpu_engine/pin_gate_witness.py).

Each row reinstates one earlier, fail-open behaviour in production code: a single exact source string (it must occur
exactly once) is rewritten when the module is imported in a child interpreter, and the row's named test is run there.
The child compiles the rewritten source in memory, writes no bytecode, and gets a fresh bytecode-cache prefix, so no
cached code of another mutant can run. Every test and subtest outcome is recorded in full and classified by cause and
location with tests/_mutation_evidence.py: a row counts only when the named test fails by its own assertions.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tests'))

import _mutation_evidence as evidence  # noqa: E402

TEST_FILE = REPO / 'tests' / 'test_gpu_engine_pin_gate.py'
WITNESS_TEST_FILE = REPO / 'tests' / 'test_gpu_engine_pin_gate_witness.py'
NONQUALIFYING_TEST_FILE = REPO / 'tests' / 'test_gpu_engine_pin_gate_nonqualifying.py'
TEST_FILES = (TEST_FILE, WITNESS_TEST_FILE, NONQUALIFYING_TEST_FILE)
T = 'tests.test_gpu_engine_pin_gate.'
TW = 'tests.test_gpu_engine_pin_gate_witness.WitnessedVerdictTests.'
NQ = 'tests.test_gpu_engine_pin_gate_nonqualifying.NonQualifyingGateTests.'
R = 'gpu_engine/pin_gate_receipt.py'
G = 'gpu_engine/pin_gate.py'
W = 'gpu_engine/pin_gate_witness.py'
TIMEOUT_SECONDS = 600

# (row id, file, exact original text, rewrite, named test)
ROWS = (
    ('stored form check not compared with the derived form check', R,
     '    if stored != derived:\n',
     '    if False:\n',
     T + 'GateReceiptFailClosedTests.test_form_check_refuses_an_edited_form_check'),
    ('unreachable lookup borrows the Grudge row for any cause name', R,
     '    pinned = PINNED_UNREACHABLE.get(value.cause)\n',
     "    pinned = PINNED_UNREACHABLE['grudge_recoil_ko']._replace(cause=value.cause)\n",
     T + 'GateReceiptFailClosedTests.test_a_borrowed_unreachable_declaration_refuses'),
    ('declaration compared with its pinned row without the reason', R,
     '    declared = (value.cause, value.reason, value.census_path, value.census_sha256)\n',
     '    declared = (value.cause, pinned.reason, value.census_path, value.census_sha256)\n',
     T + 'GateReceiptFailClosedTests.test_an_unreachable_declaration_must_equal_its_pinned_row'),
    ('unreachable exemption accepted at another Showdown revision', R,
     '    if showdown_commit is not None and showdown_commit != pinned.showdown_commit:\n',
     '    if False:\n',
     T + 'GateReceiptFailClosedTests.test_an_unreachable_declaration_must_equal_its_pinned_row'),
    ('census counts compared by equality only (false and 0.0 accepted)', R,
     "        _require(type(doc[key]) is int and doc[key] == 0, loc, f'{key} must be exact integer 0')\n",
     "        _require(doc[key] == 0, loc, f'{key} must be exact integer 0')\n",
     T + 'GateReceiptFailClosedTests.test_census_document_needs_exact_keys_and_types'),
    ('census document accepts unexpected keys', R,
     '    check_exact_keys(doc, GRUDGE_CENSUS_KEYS, loc)\n',
     '    check_exact_keys(doc, GRUDGE_CENSUS_KEYS | set(doc), loc)\n',
     T + 'GateReceiptFailClosedTests.test_census_document_needs_exact_keys_and_types'),
    ('additional directed check groups left out of mismatch accounting', R,
     "    accounting += [(f'directed check {g!r}', add_checks[g]['mismatches'], observed.get(g, 0)) for g in sorted(add_checks)]\n",
     '    accounting += []\n',
     T + 'GateReceiptFailClosedTests.test_check_group_mismatches_need_divergence_records'),
    ('mismatch accounting fires only when nothing was observed', R,
     '        if reported != seen:\n',
     '        if reported > 0 and not random_obs and not directed_obs:\n',
     T + 'GateReceiptFailClosedTests.test_cause_mismatches_need_one_record_per_case'),
    ('directed observations and waivers keyed by (scenario, step, field)', R,
     '    return (scenario, case, tuple(seed), step, field)\n',
     '    return (scenario, step, field)\n',
     T + 'GateReceiptFailClosedTests.test_directed_observations_are_kept_and_waived_per_case_and_seed'),
    ('directed records drop the case and seed identity', G,
     "    identity = dict(scenario=scenario, case=str(record['case_id']), seed=list(seed), check=check, step=step_num)\n",
     "    identity = dict(scenario=scenario, case='base', seed=[0, 0, 0, 0], check=check, step=step_num)\n",
     T + 'DirectedObservationTests.test_directed_divergence_records_are_kept_per_case_and_seed'),
    ('writer counts and records not reconciled', G,
     '    if dict(observed) != counted:\n',
     '    if False:\n',
     T + 'DirectedObservationTests.test_directed_divergence_records_are_kept_per_case_and_seed'),
    ('a directed case counts as a trigger without its cause detected', G,
     "                elif cause is not None and cause != 'equal_speed_switch_in' and not detected_cases[-1][cause]:\n",
     '                elif False:\n',
     T + 'DirectedObservationTests.test_a_directed_case_without_its_detected_cause_is_refused'),
    ('witnessed verdict trusts a stored total (stored aggregates not compared with the rows)', W,
     "    if not ok:\n        _refuse(f'stored aggregate {loc} disagrees with the rows and records')\n",
     "    if False:\n        _refuse(f'stored aggregate {loc} disagrees with the rows and records')\n",
     TW + 'test_totals_that_disagree_with_the_rows_are_refused'),
    ('witnessed verdict accepts missing rows (coverage of the roster not checked)', W,
     "    if [r['game_id'] for r in rows] != list(range(first_game, first_game + games)):\n",
     '    if False:\n',
     TW + 'test_one_missing_pair_address_is_refused'),
    ('witnessed verdict skips the case-record check for directed hits', W,
     "        directed_hits_have_records(directed['triggers'], dirx)\n",
     '        pass\n',
     TW + 'test_a_directed_hit_without_a_case_record_is_refused'),
    ('witnessed verdict counts a random hit without the observed flag', W,
     "            if f['observed']:\n                observed[f['cause']] += f['count']\n",
     "            if True:\n                observed[f['cause']] += f['count']\n",
     TW + 'test_unobserved_firings_do_not_count_toward_the_floor'),
    ('witnessed verdict counts a directed case whose cause the detector never observed', W,
     "            if not rec['detected'][cause]:\n",
     '            if False:\n',
     TW + 'test_a_directed_case_counts_only_when_its_cause_was_observed'),
    ('witnessed verdict passes with one equal-Speed order never observed', W,
     '        if ties[k] == 0:\n',
     '        if False:\n',
     TW + 'test_both_tie_orders_must_be_observed'),
    ('witnessed verdict passes at an unregistered comparison mode or cap', W,
     '        if settings[key] != value:\n',
     '        if False:\n',
     TW + 'test_mode_and_caps_are_registered_and_bound'),
    ('witnessed verdict does not require drag ties in both orders', W,
     "REQUIRED_TIE_ORDERS = ('p1_first', 'p2_first', 'ordinary_p1_first', 'ordinary_p2_first', 'drag_p1_first',\n"
     "                       'drag_p2_first')\n",
     "REQUIRED_TIE_ORDERS = ('p1_first', 'p2_first', 'ordinary_p1_first', 'ordinary_p2_first')\n",
     TW + 'test_drag_ties_required_in_both_orders'),
    ('witnessed verdict counts unobserved random firings toward a directed-only floor', W,
     "        q = dirx['triggers'][c] + (rand['observed_firings'][c] if rule == 'observed' else 0)\n",
     "        q = dirx['triggers'][c] + rand['triggers'][c]\n",
     TW + 'test_a_directed_only_cause_needs_twenty_observed_directed_cases'),
    ('form check returns a passed field', R,
     '    return record\n',
     '    return dict(_form_check_json(record), passed=not record.findings)\n',
     NQ + 'test_aggregates_only_reproduction_yields_no_pass_from_any_reader'),
    ('aggregate evaluator re-exported as evaluate_verdict', R,
     'def validate_receipt(*args, **kwargs):\n',
     'evaluate_verdict = _form_check_from_evidence\n\n\ndef validate_receipt(*args, **kwargs):\n',
     NQ + 'test_public_surface_is_enumerated_and_none_returns_a_pass'),
    ('previous-schema receipt with a stored verdict read as plain malformed', R,
     "    if type(data) is dict and (data.get('schema') == _AGGREGATE_VERDICT_SCHEMA or 'verdict' in data):\n",
     '    if False:\n',
     NQ + 'test_aggregates_only_reproduction_yields_no_pass_from_any_reader'),
    ('writer emits passed in the closed receipt', G,
     "            (args.out / 'pin_gate_receipt.json').write_text(json.dumps(closed, indent=2",
     "            (args.out / 'pin_gate_receipt.json').write_text(json.dumps(dict(closed, passed=not closed['form_check']['findings']), indent=2",
     NQ + 'test_cli_json_markdown_and_exit_status_agree'),
    ('detail summary carries a gate pass again', G,
     '            qualifying=False,\n',
     '            qualifying=False, gate_pass=(harness_errors == 0 and skips == 0),\n',
     NQ + 'test_markdown_reproduction_with_loosely_typed_census_has_no_pass'),
    ('Markdown reports a gate pass line again', G,
     'f"- Result: **non-qualifying form check** (',
     'f"- Gate pass: **True** (',
     NQ + 'test_markdown_reproduction_with_loosely_typed_census_has_no_pass'),
    ('closed receipt admits a run short of the full protocol', G,
     '    _require_full_protocol(random_play)\n',
     '    random_play = dict(random_play)\n',
     NQ + 'test_one_turn_summary_is_refused_by_the_writer'),
    ('explicit simulator revision taken from the argument alone', G,
     '        if actual is None or explicit != actual:\n            raise ShowdownRevisionMismatch(explicit, actual)\n',
     '        return explicit\n',
     NQ + 'test_explicit_revision_must_equal_the_checkout'),
)


def _test_file(test):
    """The test file that defines a named test (tests.<module>.<Class>.<method>)."""
    return REPO / 'tests' / (test.split('.')[1] + '.py')

_MUTATION_TEXT = r'''
import importlib.abc, importlib.machinery, importlib.util, json, sys
spec = json.loads(sys.argv[1])
applied = []
class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        source = self.get_data(self.path).decode('utf-8')
        if source.count(spec['old']) != 1:
            raise SystemExit('mutation text does not occur exactly once')
        mutated = source.replace(spec['old'], spec['new'])
        applied.append(dict(path=spec['path'], old=spec['old'], new=spec['new']))
        return compile(mutated, self.path, 'exec', dont_inherit=True)
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if spec['path'] and fullname == spec['path'][:-3].replace('/', '.'):
            loader = Loader(fullname, spec['repo'] + '/' + spec['path'])
            return importlib.util.spec_from_file_location(fullname, loader.path, loader=loader)
        return None
sys.meta_path.insert(0, Finder())
report = record_run(spec['tests'])
report['applied'] = applied
with open(spec['out'], 'w') as handle:
    json.dump(report, handle)
'''
_BOOTSTRAP = evidence.BOOTSTRAP_PREFIX + evidence.RECORDER + _MUTATION_TEXT
_TEST_TEXTS = {path.stem: path.read_text(encoding='utf-8') for path in TEST_FILES}


def _test_source(test_id):
    module, cls, method = test_id.split('.')[-3:]
    return evidence.function_source(_TEST_TEXTS[module], f'{cls}.{method}')


def _child_env(scratch):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPYCACHEPREFIX=str(Path(scratch) / 'pycache'),
               PYTHONPATH=os.pathsep.join([str(REPO), str(REPO / 'src')]))
    env.setdefault('JAX_PLATFORMS', 'cpu')
    return env


def run_row(row):
    """Run one row's named test with its rewrite applied; classify every failing record."""
    name, path, old, new, test = row
    original = (REPO / path).read_text(encoding='utf-8')
    if original.count(old) != 1:
        return dict(row=name, path=path, test=test, cls='BROKEN', findings=[dict(reason='text not found exactly once')])
    mutated = original.replace(old, new)
    started = time.monotonic()
    with tempfile.TemporaryDirectory() as scratch:
        out = str(Path(scratch) / 'report.json')
        spec = dict(path=path, old=old, new=new, tests=[test], repo=str(REPO), out=out)
        bootstrap = evidence.write_bootstrap(scratch, _BOOTSTRAP)
        try:
            process = subprocess.run([sys.executable, bootstrap, json.dumps(spec)], cwd=REPO, capture_output=True,
                                     text=True, env=_child_env(scratch), timeout=TIMEOUT_SECONDS)
            output = process.stdout + process.stderr
        except subprocess.TimeoutExpired as error:
            seconds = round(time.monotonic() - started, 1)
            return dict(row=name, path=path, test=test, cls='BROKEN', seconds=seconds,
                        findings=[dict(reason=f'timed out after {seconds}s running {test}')],
                        output=str(error.stdout or '') + str(error.stderr or ''))
        if not Path(out).exists():
            return dict(row=name, path=path, test=test, cls='BROKEN', findings=[dict(reason='no report')], output=output)
        report = json.loads(Path(out).read_text(encoding='utf-8'))
        test_file = _test_file(test)
        test_text = test_file.read_text(encoding='utf-8')
        mutant = evidence.Mutant(
            root=REPO, test_files=list(TEST_FILES), helpers=(),
            sources={str(REPO / path): mutated, bootstrap: _BOOTSTRAP},
            written={str(REPO / path): evidence.written_spans(original, mutated)}, whole=[bootstrap],
        )
        site = evidence.Site(f'{path}:{name}', name, old.strip(),
                             dict(harness='pin_gate', path=path, old=old, new=new,
                                  mutation=evidence.sha256_text(_MUTATION_TEXT)))
        cls, findings = evidence.classify(
            report, mutant, evidence.EMPTY, site, _test_source)
    return dict(row=name, path=path, test=test, cls=cls, findings=findings, report=report,
                seconds=round(time.monotonic() - started, 1), original=old, rewrite=new)


def run_control(tests):
    """The named tests with no rewrite: every one must pass."""
    with tempfile.TemporaryDirectory() as scratch:
        out = str(Path(scratch) / 'report.json')
        spec = dict(path='', old='', new='', tests=sorted(set(tests)), repo=str(REPO), out=out)
        bootstrap = evidence.write_bootstrap(scratch, _BOOTSTRAP)
        try:
            subprocess.run([sys.executable, bootstrap, json.dumps(spec)], cwd=REPO, capture_output=True, text=True,
                           env=_child_env(scratch), timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            return dict(records=[], run=0, loaded=False, timed_out=True)
        return json.loads(Path(out).read_text(encoding='utf-8')) if Path(out).exists() else dict(records=[], run=0)


class PinGateMutationTests(unittest.TestCase):
    """Every row's reinstated fail-open behaviour makes its named test fail by the test's own assertions."""

    def test_named_tests_pass_unmutated(self):
        report = run_control([row[4] for row in ROWS])
        self.assertTrue(report.get('loaded'))
        self.assertEqual(report.get('run'), len({row[4] for row in ROWS}))
        self.assertEqual([r for r in report['records'] if r['outcome'] != 'PASS'], [])

    def test_every_row_is_detected(self):
        results = [run_row(row) for row in ROWS]
        path = os.environ.get('POKEZERO_PIN_GATE_MUTATION_REPORT')
        if path:
            Path(path).write_text(json.dumps(results, indent=1, default=str), encoding='utf-8')
        self.assertEqual(len(results), len(ROWS))
        self.assertEqual([(r['row'], r['cls']) for r in results if r['cls'] != 'DETECTED'], [])


if __name__ == '__main__':
    unittest.main()
