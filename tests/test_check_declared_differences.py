"""Tests for scripts/check_declared_differences.py.

Covers:
- unnamed differences fail (exit 1) across every supported input (table gate leg 1 leaves,
  table gate leg 2 encoding channels, engine-tables leaf comparison, random-play receipt
  first-divergence list);
- named differences pass (exit 0), including combined multi-input checks and zero-difference runs;
- malformed declared-differences lists are refused (exit 2);
- malformed, inconsistent, or truncated comparison outputs are refused (exit 2);
- CLI exclusive report publication (--json) and zero-import boundary (no policy in comparators,
  no engine imports in the check script).
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'check_declared_differences.py'
sys.path.insert(0, str(ROOT / 'scripts'))
import check_declared_differences as CD  # noqa: E402


# ------------------------------------------------------------------------------------------------ synthetic fixtures

def declared_doc(**sections):
    return {
        'schema': CD.DECLARED_SCHEMA,
        'change': 'pin move f76228a1 -> 24c80eef',
        'declared': sections,
    }


def table_gate_leaves_report(differing=()):
    fam_diff_leaves = {'observation': 0, 'calculator': 0, 'binding': 0}
    fam_diff_bytes = {'observation': 0, 'calculator': 0, 'binding': 0}
    for d in differing:
        fam_diff_leaves[d['family']] += 1
        fam_diff_bytes[d['family']] += d['differing_bytes']
    return {
        'schema': CD.TABLE_GATE_REPORT_SCHEMA,
        'profile': 'tables',
        'manifest_version': 1,
        'leaves': 305,
        'bytes': 10000,
        'differing_leaves': len(differing),
        'identical': len(differing) == 0,
        'families': {
            'observation': {'leaves': 175, 'bytes': 6000,
                            'differing_leaves': fam_diff_leaves['observation'],
                            'differing_bytes': fam_diff_bytes['observation']},
            'calculator': {'leaves': 129, 'bytes': 3900,
                           'differing_leaves': fam_diff_leaves['calculator'],
                           'differing_bytes': fam_diff_bytes['calculator']},
            'binding': {'leaves': 1, 'bytes': 100,
                        'differing_leaves': fam_diff_leaves['binding'],
                        'differing_bytes': fam_diff_bytes['binding']},
        },
        'differing': list(differing),
    }


def table_gate_encoding_report(diff_channels=(), *, profile='encoder-only'):
    names = sorted(CD.TABLE_GATE_CHANNELS[profile])
    channels = {}
    differences = []
    total_bytes = total_diff = 0
    for name in names:
        diff_b = 4 if name in diff_channels else 0
        diff_s = 1 if name in diff_channels else 0
        channels[name] = {'bytes': 1000, 'differing_bytes': diff_b, 'differing_states': diff_s}
        total_bytes += 1000
        total_diff += diff_b
        if diff_b:
            differences.append({
                'channel': name, 'field': name, 'state': 0, 'game': 0, 'step': 0, 'seat': 0,
                'position': [0], 'a': 1, 'b': 2,
            })
    return {
        'schema': CD.TABLE_GATE_ENCODING_SCHEMA,
        'profile': profile,
        'states': 124,
        'bytes_compared': total_bytes,
        'differing_bytes': total_diff,
        'channels': channels,
        'differences': differences,
        'census': {'a': {}, 'b': {}},
    }


def engine_tables_report(differences=(), *, entries=240, limit=100, truncated=False):
    return {
        'schema': CD.ENGINE_TABLES_SCHEMA,
        'entries': entries,
        'equal': len(differences) == 0,
        'truncated': truncated,
        'limit': limit,
        'differences': list(differences),
    }


def random_play_trace(rows):
    counts = {}
    matched = 0
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
        if r['status'] in CD.MATCHED_STATUSES:
            matched += 1
    return {
        'schema': 'pokezero.gpu_fidelity_trace.v1',
        'protocol_completed': True,
        'status_counts': counts,
        'matched': matched,
        'remaining_or_nonmatched': len(rows) - matched,
        'rows': list(rows),
    }


def random_play_compact(games, first_divergences):
    mismatches = len(first_divergences)
    return {
        'schema': 'pokezero.random_play_receipt.v1',
        'protocol_completed': True,
        'truncated': False,
        'games': games,
        'matched': games - mismatches,
        'mismatches': mismatches,
        'first_divergences': list(first_divergences),
    }


# ------------------------------------------------------------------------------------------------ core pass / fail tests

class DeclaredDifferencesBehaviorTests(unittest.TestCase):

    def test_zero_differences_passes_with_empty_declarations(self):
        code, res = CD.check(
            declared_doc(),
            table_gate_reports=[('tg1.json', table_gate_leaves_report(), None),
                                ('tg2.json', table_gate_encoding_report(), None)],
            engine_tables_reports=[('et.json', engine_tables_report(), None)],
            random_play_reports=[('rp.json', random_play_trace([
                {'game_id': 50200, 'status': 'MATCHED_TERMINAL', 'first_divergence': None},
                {'game_id': 50201, 'status': 'MATCHED_THROUGH_TURN20', 'first_divergence': None},
            ]), None)],
        )
        self.assertEqual(code, 0)
        self.assertTrue(res['passed'])
        self.assertEqual(res['counts']['observed'], 0)
        self.assertEqual(res['counts']['unnamed'], 0)

    def test_table_gate_leaves_unnamed_fails_and_named_passes(self):
        leaf = {'family': 'observation', 'path': '.belief.law_valid', 'kinds': ['bytes'],
                'differing_bytes': 8, 'base_shape': [221], 'head_shape': [221]}
        report = table_gate_leaves_report([leaf])

        # Unnamed -> fails (exit 1)
        code, res = CD.check(declared_doc(), table_gate_reports=[('tg.json', report, None)])
        self.assertEqual(code, 1)
        self.assertFalse(res['passed'])
        self.assertEqual(res['counts']['unnamed'], 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], '.belief.law_valid')

        # Wrong family -> still fails
        wrong_fam = declared_doc(table_gate_leaves=[
            {'family': 'calculator', 'path': '.belief.law_valid', 'reason': 'wrong family'},
        ])
        code, _ = CD.check(wrong_fam, table_gate_reports=[('tg.json', report, None)])
        self.assertEqual(code, 1)

        # Named -> passes (exit 0)
        named = declared_doc(table_gate_leaves=[
            {'family': 'observation', 'path': '.belief.law_valid', 'reason': 'expected pin-move belief change'},
        ])
        code, res = CD.check(named, table_gate_reports=[('tg.json', report, None)])
        self.assertEqual(code, 0)
        self.assertTrue(res['passed'])
        self.assertEqual(res['counts']['matched'], 1)
        self.assertEqual(res['counts']['unnamed'], 0)

    def test_table_gate_encoding_unnamed_fails_and_named_passes(self):
        report = table_gate_encoding_report(['numeric_features', 'policy_logits'], profile='complete')
        # Only one of two differing channels declared -> fails on the unnamed one
        partial = declared_doc(table_gate_channels=[
            {'channel': 'numeric_features', 'reason': 'expected numeric shift'},
        ])
        code, res = CD.check(partial, table_gate_reports=[('enc.json', report, None)])
        self.assertEqual(code, 1)
        self.assertEqual([u['observed']['channel'] for u in res['unnamed']], ['policy_logits'])

        # Both named -> passes
        full = declared_doc(table_gate_channels=[
            {'channel': 'numeric_features', 'reason': 'expected numeric shift'},
            {'channel': 'policy_logits', 'reason': 'downstream actor shift'},
        ])
        code, res = CD.check(full, table_gate_reports=[('enc.json', report, None)])
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 2)

    def test_engine_tables_unnamed_fails_and_named_passes(self):
        diff_str = "tables['engine'].type_chart: bytes differ (int32 [18, 18]; first differing byte 4)"
        report = engine_tables_report([diff_str])

        code, res = CD.check(declared_doc(), engine_tables_reports=[('et.json', report, None)])
        self.assertEqual(code, 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], "tables['engine'].type_chart")

        named = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': '24c80eef type chart ghost->fairy/stellar'},
        ])
        code, res = CD.check(named, engine_tables_reports=[('et.json', report, None)])
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 1)

        # Structured dict form and pricer_tables form also work
        structured = engine_tables_report([{'path': "tables['engine'].type_chart", 'kind': 'bytes', 'detail': 'byte 4'}])
        code, _ = CD.check(named, engine_tables_reports=[('et_s.json', structured, None)])
        self.assertEqual(code, 0)

        pricer = {'bank_digest': 'a' * 64, 'entries': 240, 'live_equal': False, 'live_differences': [diff_str]}
        code, _ = CD.check(named, engine_tables_reports=[('pricer.json', pricer, None)])
        self.assertEqual(code, 0)

    def test_random_play_unnamed_fails_and_named_passes(self):
        trace = random_play_trace([
            {'game_id': 50200, 'status': 'MATCHED_TERMINAL', 'first_divergence': None},
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'first_divergence': [
                {'field': '0:0:hp', 'showdown': 120, 'gpu': 100},
                {'field': '0:0:status', 'showdown': '', 'gpu': 'par'},
            ]},
            {'game_id': 50202, 'status': 'UNRESOLVED_CHANCE_ROLE', 'first_divergence': None},
        ])

        # Declaring only one of two differing fields in game 50201 fails on the second field and game 50202
        partial = declared_doc(random_play=[
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'known'},
        ])
        code, res = CD.check(partial, random_play_reports=[('rp.json', trace, None)])
        self.assertEqual(code, 1)
        self.assertEqual(res['counts']['matched'], 1)
        self.assertEqual(res['counts']['unnamed'], 2)

        # Declaring all three passes
        full = declared_doc(random_play=[
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'cause 2'},
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:status', 'reason': 'cause 2'},
            {'game_id': 50202, 'status': 'UNRESOLVED_CHANCE_ROLE', 'field': None, 'reason': 'known role'},
        ])
        code, res = CD.check(full, random_play_reports=[('rp.json', trace, None)])
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 3)
        self.assertEqual(res['counts']['unnamed'], 0)

        # Compact receipt form works identically
        compact = random_play_compact(100, [
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'first_divergence': [
                {'field': '0:0:hp'}, {'field': '0:0:status'},
            ]},
            {'game_id': 50202, 'status': 'UNRESOLVED_CHANCE_ROLE', 'field': None},
        ])
        code, res = CD.check(full, random_play_reports=[('compact.json', compact, None)])
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 3)

    def test_unused_declarations_reported_and_strict_unused_fails(self):
        decl = declared_doc(engine_tables=[
            {'path': "tables['engine'].unused_leaf", 'reason': 'stale declaration'},
        ])
        code, res = CD.check(decl, engine_tables_reports=[('et.json', engine_tables_report(), None)])
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['unused_declarations'], 1)

        code, res = CD.check(decl, engine_tables_reports=[('et.json', engine_tables_report(), None)], strict_unused=True)
        self.assertEqual(code, 1)
        self.assertFalse(res['passed'])
        self.assertEqual(res['counts']['unused_declarations'], 1)


# ------------------------------------------------------------------------------------------------ refusal tests

class MalformedDeclaredListTests(unittest.TestCase):

    def _refuses(self, doc, label):
        with self.subTest(case=label):
            with self.assertRaises(CD.Refused):
                CD.validate_declared(doc)

    def test_top_level_and_section_malformations_refused(self):
        self._refuses(['not', 'a', 'dict'], 'not a dict')
        self._refuses({'schema': CD.DECLARED_SCHEMA, 'change': 'x'}, 'missing declared')
        self._refuses({**declared_doc(), 'extra': 1}, 'extra top-level key')
        self._refuses({**declared_doc(), 'schema': 'wrong.v1'}, 'wrong schema')
        self._refuses({**declared_doc(), 'change': '   '}, 'blank change')
        self._refuses({**declared_doc(), 'declared': []}, 'declared not a dict')
        self._refuses(declared_doc(unknown_section=[]), 'unknown section')
        self._refuses(declared_doc(engine_tables='not-a-list'), 'section not a list')
        self._refuses(declared_doc(engine_tables=['not-a-dict']), 'entry not a dict')

    def test_entry_malformations_and_wildcards_refused(self):
        # table_gate_leaves
        self._refuses(declared_doc(table_gate_leaves=[{'family': 'bogus', 'path': '.x', 'reason': 'r'}]), 'bad family')
        self._refuses(declared_doc(table_gate_leaves=[{'family': 'observation', 'path': '.belief.*', 'reason': 'r'}]), 'wildcard path')
        self._refuses(declared_doc(table_gate_leaves=[{'family': 'observation', 'path': ' .x ', 'reason': 'r'}]), 'unstripped path')
        self._refuses(declared_doc(table_gate_leaves=[{'family': 'observation', 'path': '.x', 'reason': ''}]), 'empty reason')
        self._refuses(declared_doc(table_gate_leaves=[{'family': 'observation', 'path': '.x', 'reason': 'r', 'extra': 1}]), 'extra entry key')
        self._refuses(declared_doc(table_gate_leaves=[
            {'family': 'observation', 'path': '.x', 'reason': 'r1'},
            {'family': 'observation', 'path': '.x', 'reason': 'r2'},
        ]), 'duplicate leaf')

        # table_gate_channels
        self._refuses(declared_doc(table_gate_channels=[{'channel': 'unknown', 'reason': 'r'}]), 'unknown channel')

        # engine_tables
        self._refuses(declared_doc(engine_tables=[{'path': 'tables.foo: bytes differ', 'reason': 'r'}]), 'colon-space in path')
        self._refuses(declared_doc(engine_tables=[{'path': 'tables.*', 'reason': 'r'}]), 'wildcard engine path')

        # random_play
        self._refuses(declared_doc(random_play=[{'game_id': True, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'r'}]), 'bool game_id')
        self._refuses(declared_doc(random_play=[{'game_id': -1, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'r'}]), 'negative game_id')
        self._refuses(declared_doc(random_play=[{'game_id': 1.0, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'r'}]), 'float game_id')
        self._refuses(declared_doc(random_play=[{'game_id': 1, 'status': 'HARNESS_ERROR', 'field': None, 'reason': 'r'}]), 'harness error declared')
        self._refuses(declared_doc(random_play=[{'game_id': 1, 'status': 'MATCHED_TERMINAL', 'field': None, 'reason': 'r'}]), 'matched status declared')
        self._refuses(declared_doc(random_play=[{'game_id': 1, 'status': 'STATE_MISMATCH', 'field': None, 'reason': 'r'}]), 'null field on STATE_MISMATCH')
        self._refuses(declared_doc(random_play=[{'game_id': 1, 'status': 'STATE_MISMATCH', 'field': '0:0:*', 'reason': 'r'}]), 'wildcard field')


class MalformedInputRefusalTests(unittest.TestCase):

    def test_table_gate_leaves_inconsistencies_refused(self):
        leaf = {'family': 'binding', 'path': '.binding', 'kinds': ['bytes'], 'differing_bytes': 4}
        base = table_gate_leaves_report([leaf])

        bad = copy.deepcopy(base); bad['identical'] = True
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['families']['binding']['differing_bytes'] = 99
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['leaves'] = 0
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['differing'] = [leaf, leaf]; bad['differing_leaves'] = 2
        bad['families']['binding']['differing_leaves'] = 2; bad['families']['binding']['differing_bytes'] = 8
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        # Float or bool in base_shape refused (Python compares [4.0] == [4] and [True] == [1])
        bad = copy.deepcopy(base); bad['differing'][0]['base_shape'] = [4.0]
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['differing'][0]['head_shape'] = [True]
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        # Located examples disagreeing with differing list refused
        bad = copy.deepcopy(base); bad['examples'] = 10; bad['differences'] = []
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

    def test_table_gate_encoding_inconsistencies_refused(self):
        base = table_gate_encoding_report(['numeric_features'])
        bad = copy.deepcopy(base); bad['differences'] = []  # differing channel with no example
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['differing_bytes'] = 999
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

        bad = copy.deepcopy(base); bad['states'] = True  # bool != int
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate(bad)

    def test_engine_tables_truncation_and_structure_break_refused(self):
        # Truncated flag
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report(['tables.a: bytes differ'], truncated=True))

        # Reached limit -> may be truncated
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report(['tables.a: bytes differ', 'tables.b: bytes differ'], limit=2))

        # pricer_tables hitting 20-item slice cap
        pricer_full = {'entries': 240, 'live_equal': False,
                       'live_differences': [f'tables.k{i}: bytes differ' for i in range(20)]}
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(pricer_full)

        # structure differs early break
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([
                'tables.a: structure differs (the other side has tables.b here)'
            ]))

        # Malformed diff string
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report(['no-colon-separator']))

        # Zero entries
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], entries=0))

    def test_random_play_inconsistencies_refused(self):
        # protocol_completed=False
        trace = random_play_trace([{'game_id': 1, 'status': 'MATCHED_TERMINAL', 'first_divergence': None}])
        trace['protocol_completed'] = False
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(trace)

        # HARNESS_ERROR row
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(random_play_trace([{'game_id': 1, 'status': 'HARNESS_ERROR', 'first_divergence': None}]))

        # STATE_MISMATCH with null first_divergence
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(random_play_trace([{'game_id': 1, 'status': 'STATE_MISMATCH', 'first_divergence': None}]))

        # Truncated compact receipt (len(first_divergences) != mismatches)
        bad_compact = random_play_compact(10, [{'game_id': 1, 'status': 'STATE_MISMATCH', 'field': '0:0:hp'}])
        bad_compact['mismatches'] = 2; bad_compact['matched'] = 8
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(bad_compact)


# ------------------------------------------------------------------------------------------------ CLI & boundary tests

class CommandLineAndBoundaryTests(unittest.TestCase):

    def _run(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)

    def test_cli_pass_fail_refused_and_exclusive_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            leaf = {'family': 'binding', 'path': '.binding', 'kinds': ['bytes'], 'differing_bytes': 4}
            tg = folder / 'tg.json'
            tg.write_text(json.dumps(table_gate_leaves_report([leaf])))

            # 1. Unnamed -> exit 1, writes --json
            decl_empty = folder / 'empty.json'
            decl_empty.write_text(json.dumps(declared_doc()))
            out_fail = folder / 'fail.json'
            p = self._run('--declared', str(decl_empty), '--table-gate', str(tg), '--json', str(out_fail))
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertTrue(out_fail.is_file())
            self.assertFalse(json.loads(out_fail.read_text())['passed'])

            # Refuses existing --json output (exit 2)
            p = self._run('--declared', str(decl_empty), '--table-gate', str(tg), '--json', str(out_fail))
            self.assertEqual(p.returncode, 2)

            # 2. Named -> exit 0, writes --json
            decl_named = folder / 'named.json'
            decl_named.write_text(json.dumps(declared_doc(table_gate_leaves=[
                {'family': 'binding', 'path': '.binding', 'reason': 'expected pin change'},
            ])))
            out_pass = folder / 'pass.json'
            p = self._run('--declared', str(decl_named), '--table-gate', str(tg), '--json', str(out_pass))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(out_pass.is_file())
            self.assertTrue(json.loads(out_pass.read_text())['passed'])

            # 3. Malformed declared list (duplicate JSON key) -> exit 2, writes NO report
            decl_dup = folder / 'dup.json'
            decl_dup.write_text('{"schema": "pokezero.declared-differences.v1", "change": "a", "change": "b", "declared": {}}')
            out_ref = folder / 'refused.json'
            p = self._run('--declared', str(decl_dup), '--table-gate', str(tg), '--json', str(out_ref))
            self.assertEqual(p.returncode, 2)
            self.assertFalse(out_ref.exists())

            # 4. Zero inputs -> exit 2
            p = self._run('--declared', str(decl_named))
            self.assertEqual(p.returncode, 2)

    def test_no_engine_imports_and_no_policy_in_comparison_tools(self):
        tree = ast.parse(SCRIPT.read_text(encoding='utf-8'))
        forbidden = {'gpu_engine', 'pokezero', 'jax', 'numpy'}
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        self.assertEqual(imported & forbidden, set())

        comparators = [
            ROOT / 'gpu_engine' / 'table_gate.py',
            ROOT / 'gpu_engine' / 'table_gate_tables.py',
            ROOT / 'gpu_engine' / 'table_gate_rule.py',
            ROOT / 'gpu_engine' / 'table_gate_world.py',
            ROOT / 'gpu_engine' / 'constructor_worlds.py',
            ROOT / 'gpu_engine' / 'fidelity.py',
        ]
        for path in comparators:
            text = path.read_text(encoding='utf-8')
            self.assertNotIn('check_declared_differences', text, f'policy leaked into {path}')
            self.assertNotIn('declared-differences', text, f'policy leaked into {path}')


if __name__ == '__main__':
    unittest.main()
