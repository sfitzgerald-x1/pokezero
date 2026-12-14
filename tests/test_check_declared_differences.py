"""Tests for scripts/check_declared_differences.py.

Covers every fail-closed rule, every protocol-reviewer counterexample, and every deleted path:
- ONE mode only: all three legs mandatory (--mode and reduced modes deleted and refused);
- Random-play leg deleted entirely: --random-play, --expected-pairs, --registered-range,
  parse_random_play, and random_play sections/legs are unreachable and refuse (exit 2);
- Encoding leg admits ONLY profile="complete" (encoder-only deleted and refused), closes
  census.{a,b} to exact keys {belief_tokens_known, reason_2, conflict}, and records profile
  and compared channels in the receipt;
- Engine-tables leg accepts ONLY native "<path>: <detail>" strings (structured dict form
  deleted and refused), refuses "structure differs" and "present on one side only", and
  enforces len(differences) <= entries_base;
- Table-gate leaves leg reconciles shapes, kinds == ["bytes"], measured % prod(shape) == 0,
  entry bounds, base/head descriptors, and exact K1 leaf/byte/row/differing totals;
- Repeated CLI arguments refused for every option;
- Non-finite floats (NaN, Infinity, 1e999), duplicate JSON keys, exact booleans, duplicate
  observed leaves, real file SHA-256 digests, exclusive output creation without truncation,
  zero tolerance anywhere, pure stdlib (zero engine/gpu_engine/src imports), no policy in
  comparison tools, and mutation-site uniqueness.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.append(str(ROOT / 'scripts'))
import check_declared_differences as CD  # noqa: E402

SCRIPT = Path(CD.__file__).resolve()


# ------------------------------------------------------------------------------------------------ closed synthetic fixtures

def declared_doc(**sections):
    return {
        'schema': CD.DECLARED_SCHEMA,
        'change': 'pin move f76228a1 -> 24c80eef',
        'declared': sections,
    }


def table_gate_leaves_report(differing=()):
    measured = {
        'observation': {
            '.belief.law_valid': 221,
            '.belief.law_logp': 884,
            '.belief.law_p1': 884,
            '.belief.law_count': 442,
        },
        'calculator': {'k.species_class': 442, 'c.eff_e': 289},
        'binding': {'.binding': 32},
    }
    shapes = {
        'observation': {
            '.belief.law_valid': [221],
            '.belief.law_logp': [221],
            '.belief.law_p1': [221],
            '.belief.law_count': [221],
        },
        'calculator': {'k.species_class': [221, 2], 'c.eff_e': [289]},
        'binding': {'.binding': [8]},
    }
    dtypes = {
        'observation': {
            '.belief.law_valid': 'uint8',
            '.belief.law_logp': 'float32',
            '.belief.law_p1': 'float32',
            '.belief.law_count': 'uint16',
        },
        'calculator': {'k.species_class': 'uint8', 'c.eff_e': 'uint8'},
        'binding': {'.binding': 'uint32'},
    }
    fam_diff_leaves = {'observation': 0, 'calculator': 0, 'binding': 0}
    fam_diff_bytes = {'observation': 0, 'calculator': 0, 'binding': 0}
    k1_diff_leaves = 0
    k1_diff_bytes = 0
    examples = []
    for d in differing:
        fam, path = d['family'], d['path']
        fam_diff_leaves[fam] += 1
        fam_diff_bytes[fam] += d['differing_bytes']
        if CD._is_k1(fam, path):
            k1_diff_leaves += 1
            k1_diff_bytes += d['differing_bytes']
        if len(examples) < 10:
            sh = d['base_shape']
            dt = dtypes.get(fam, {}).get(path, 'uint8')
            examples.append({
                'family': fam,
                'path': path,
                'kinds': list(d['kinds']),
                'differing_bytes': d['differing_bytes'],
                'entry': [0] * len(sh) if sh else None,
                'base': f'{dt}{sh}',
                'head': f'{dt}{d["head_shape"]}',
            })
    families = {}
    total_leaves = total_bytes = 0
    for fam, leaves in measured.items():
        fl, fb = len(leaves), sum(leaves.values())
        total_leaves += fl
        total_bytes += fb
        families[fam] = {
            'leaves': fl,
            'bytes': fb,
            'differing_leaves': fam_diff_leaves[fam],
            'differing_bytes': fam_diff_bytes[fam],
        }
    k1_leaves = [(f, p) for f in CD.TABLE_GATE_FAMILIES for p in measured[f] if CD._is_k1(f, p)]
    return {
        'schema': CD.TABLE_GATE_REPORT_SCHEMA,
        'profile': 'tables',
        'manifest_version': 1,
        'commits': {'base': '1' * 40, 'head': '2' * 40},
        'trees': {'base': '3' * 40, 'head': '4' * 40},
        'folder_trees': {'base': {'gpu_engine': '5' * 40}, 'head': {'gpu_engine': '6' * 40}},
        'submodules': {'base': {}, 'head': {}},
        'simulator': {'commit': '7' * 40},
        'leaves': total_leaves,
        'bytes': total_bytes,
        'differing_leaves': len(differing),
        'identical': len(differing) == 0,
        'families': families,
        'k1': {
            'leaves': len(k1_leaves),
            'rows': 221,
            'bytes': sum(measured[f][p] for f, p in k1_leaves),
            'differing_leaves': k1_diff_leaves,
            'differing_bytes': k1_diff_bytes,
        },
        'differing': list(differing),
        'examples': 10,
        'differences': examples,
        'measured': measured,
        'shapes': shapes,
    }


def table_gate_encoding_report(diff_channels=(), *, profile='complete'):
    names = sorted(CD.ENCODING_CHANNELS) if profile == 'complete' else ['categorical_ids', 'numeric_features', 'structure']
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
            field = CD.ENCODING_CHANNEL_OUTPUTS[name][0]
            differences.append({
                'channel': name, 'field': field, 'state': 0, 'game': 0, 'step': 0, 'seat': 0,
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
        'census': {
            'a': {'belief_tokens_known': 50, 'reason_2': 4, 'conflict': 1},
            'b': {'belief_tokens_known': 50, 'reason_2': 4, 'conflict': 1},
        },
    }


def engine_tables_report(differences=(), *, entries_base=240, entries_head=240,
                         base_digest='a' * 64, head_digest=None,
                         uncapped=True, truncated=False, limit=None):
    if head_digest is None:
        head_digest = base_digest if not differences else 'b' * 64
    return {
        'schema': CD.ENGINE_TABLES_SCHEMA,
        'entries_base': entries_base,
        'entries_head': entries_head,
        'base_digest': base_digest,
        'head_digest': head_digest,
        'equal': len(differences) == 0,
        'uncapped': uncapped,
        'truncated': truncated,
        'limit': limit,
        'differences': list(differences),
    }


def full_reports(*, leaves=None, encoding=None, engine=None):
    return [
        ('table_gate_leaves', 'leaves.json', table_gate_leaves_report() if leaves is None else leaves, '1' * 64),
        ('table_gate_channels', 'encoding.json', table_gate_encoding_report() if encoding is None else encoding, '2' * 64),
        ('engine_tables', 'engine.json', engine_tables_report() if engine is None else engine, '3' * 64),
    ]


# ------------------------------------------------------------------------------------------------ core pass / fail tests

class DeclaredDifferencesBehaviorTests(unittest.TestCase):

    def test_zero_differences_passes_and_records_full_receipt_metadata(self):
        code, res = CD.check(declared_doc(), full_reports())
        self.assertEqual(code, 0)
        self.assertTrue(res['passed'])
        self.assertNotIn('mode', res)
        self.assertEqual(res['required_legs'], list(CD.SECTIONS))
        self.assertEqual(res['required_legs'], ['table_gate_leaves', 'table_gate_channels', 'engine_tables'])
        self.assertEqual(res['encoding_profile'], 'complete')
        self.assertEqual(res['encoding_channels_compared'], sorted(CD.ENCODING_CHANNELS))
        self.assertEqual(res['encoding_channel_policy'],
                         'a declared channel authorises a change to any output in that channel')
        self.assertEqual(res['encoding_channel_outputs']['structure'], [
            'token_type_ids', 'attention_mask', 'legal_action_mask',
            'switch_targets', 'move_targets', 'error',
        ])
        self.assertEqual(res['counts']['observed'], 0)
        self.assertEqual(res['counts']['unnamed'], 0)
        self.assertEqual(res['counts']['unused_required'], 0)

    def test_table_gate_leaves_unnamed_fails_and_named_passes(self):
        leaf = {'family': 'observation', 'path': '.belief.law_valid', 'kinds': ['bytes'],
                'differing_bytes': 8, 'base_shape': [221], 'head_shape': [221]}
        reports = full_reports(leaves=table_gate_leaves_report([leaf]))

        code, res = CD.check(declared_doc(), reports)
        self.assertEqual(code, 1)
        self.assertEqual(res['counts']['unnamed'], 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], '.belief.law_valid')

        wrong_fam = declared_doc(table_gate_leaves=[
            {'family': 'calculator', 'path': '.belief.law_valid', 'reason': 'wrong family'},
        ])
        code, _ = CD.check(wrong_fam, reports)
        self.assertEqual(code, 1)

        named = declared_doc(table_gate_leaves=[
            {'family': 'observation', 'path': '.belief.law_valid', 'reason': 'expected pin-move belief change'},
        ])
        code, res = CD.check(named, reports)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 1)

    def test_table_gate_encoding_unnamed_fails_and_named_passes(self):
        reports = full_reports(encoding=table_gate_encoding_report(['structure', 'policy_logits']))
        partial = declared_doc(table_gate_channels=[
            {'channel': 'structure', 'reason': 'expected structure shift'},
        ])
        code, res = CD.check(partial, reports)
        self.assertEqual(code, 1)
        self.assertEqual([u['observed']['channel'] for u in res['unnamed']], ['policy_logits'])

        full = declared_doc(table_gate_channels=[
            {'channel': 'structure', 'reason': 'expected structure shift'},
            {'channel': 'policy_logits', 'reason': 'downstream actor shift'},
        ])
        code, res = CD.check(full, reports)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 2)

    def test_engine_tables_unnamed_fails_and_named_passes(self):
        diff_str = "tables['engine'].type_chart: bytes differ (int32 [18, 18]; first differing byte 4)"
        reports = full_reports(engine=engine_tables_report([diff_str]))

        code, res = CD.check(declared_doc(), reports)
        self.assertEqual(code, 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], "tables['engine'].type_chart")

        named = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': '24c80eef type chart change'},
        ])
        code, res = CD.check(named, reports)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 1)

    def test_unused_required_declaration_fails_and_optional_passes_with_receipt(self):
        decl_req = declared_doc(engine_tables=[
            {'path': "tables['engine'].unused_leaf", 'reason': 'stale declaration'},
        ])
        code, res = CD.check(decl_req, full_reports())
        self.assertEqual(code, 1)
        self.assertFalse(res['passed'])
        self.assertEqual(res['counts']['unused_required'], 1)

        diff_str = "tables['engine'].type_chart: bytes differ (int32 [18, 18]; first differing byte 4)"
        decl_opt = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': 'expected type chart shift',
             'optional': True, 'optional_reason': 'fires only when type chart is rebuilt'},
            {'path': "tables['engine'].rare_leaf", 'reason': 'conditional shift',
             'optional': True, 'optional_reason': 'only fires on optional feature flag'},
        ])
        code, res = CD.check(decl_opt, full_reports(engine=engine_tables_report([diff_str])))
        self.assertEqual(code, 0)
        self.assertTrue(res['passed'])
        self.assertEqual(res['counts']['optional_total'], 2)
        self.assertEqual(res['counts']['optional_observed'], 1)
        self.assertEqual(res['counts']['optional_unobserved'], 1)
        by_path = {entry['declared']['path']: entry['observed'] for entry in res['optional_declarations']}
        self.assertEqual(by_path, {
            "tables['engine'].type_chart": True,
            "tables['engine'].rare_leaf": False,
        })


# ------------------------------------------------------------------------------------------------ protocol-reviewer counterexamples & refusals

class VerdictCounterexampleRefusalTests(unittest.TestCase):

    def _run_cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)

    # Deleted path: random-play leg, options, and module are completely removed and refuse (exit 2)
    def test_counterexample_random_play_leg_deleted_and_options_refused(self):
        self.assertFalse(hasattr(CD, 'parse_random_play'))
        self.assertNotIn('random_play', CD.SECTIONS)
        # The random-play gate's own receipt module (gpu_engine/pin_gate_receipt.py) belongs to that gate, not to this
        # script: the script must not import or reach it.
        self.assertNotIn('pin_gate_receipt', SCRIPT.read_text())

        # random_play declared section -> Refused
        with self.assertRaises(CD.Refused):
            CD.validate_declared(declared_doc(random_play=[]))

        # random_play leg in check() -> Refused
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports() + [('random_play', 'rp.json', {}, '4' * 64)])

        # Unknown random-play CLI options -> exit 2
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            for name, obj in (('d.json', declared_doc()), ('l.json', table_gate_leaves_report()),
                              ('e.json', table_gate_encoding_report()), ('g.json', engine_tables_report()),
                              ('r.json', {})):
                (f / name).write_text(json.dumps(obj), encoding='utf-8')
            base = [
                '--declared', str(f / 'd.json'),
                '--table-gate-leaves', str(f / 'l.json'),
                '--table-gate-encoding', str(f / 'e.json'),
                '--engine-tables', str(f / 'g.json'),
            ]
            for extra in (
                ('--random-play', str(f / 'r.json')),
                ('--expected-pairs', '200'),
                ('--registered-range', '3508000000', '3508020000'),
            ):
                with self.subTest(option=extra[0]):
                    p = self._run_cli(*base, *extra)
                    self.assertEqual(p.returncode, 2, f'{extra[0]} must refuse with exit 2')

    # Reviewer counterexample 1: encoder-only encoding report must REFUSE (deleted path)
    def test_counterexample_encoder_only_report_refused(self):
        enc_only = table_gate_encoding_report(profile='encoder-only')
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc_only)
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports(encoding=enc_only))
        disguised = copy.deepcopy(enc_only)
        disguised['profile'] = 'complete'
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(disguised)

    # Reviewer counterexample 2: structured engine diffs and >entries_base differences must REFUSE
    def test_counterexample_engine_structured_diff_and_excess_count_refused(self):
        structured = engine_tables_report([
            {'path': "tables['engine'].type_chart", 'kind': 'bytes', 'detail': 'first differing byte 4'},
        ])
        named = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': 'declared'},
        ])
        with self.assertRaises(CD.Refused):
            CD.check(named, full_reports(engine=structured))

        for bad_detail in ('structure differs (other side has b)', 'present on one side only (2 vs 1)'):
            rep = engine_tables_report([{'path': "tables['engine'].a", 'kind': 'bytes', 'detail': bad_detail}])
            with self.subTest(detail=bad_detail), self.assertRaises(CD.Refused):
                CD.parse_engine_tables(rep)

        two_for_one = engine_tables_report(
            [
                "tables['engine'].a: bytes differ (uint8 [4]; first differing byte 0)",
                "tables['engine'].b: bytes differ (uint8 [4]; first differing byte 0)",
            ],
            entries_base=1,
            entries_head=1,
        )
        decl_both = declared_doc(engine_tables=[
            {'path': "tables['engine'].a", 'reason': 'a'},
            {'path': "tables['engine'].b", 'reason': 'b'},
        ])
        with self.assertRaises(CD.Refused):
            CD.check(decl_both, full_reports(engine=two_for_one))

        rep_ws = engine_tables_report(["tables['engine'].a:  structure differs (x)"])
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep_ws)

    # Reviewer counterexample 3a: extra key / missing key / invalid counts inside census
    def test_counterexample_census_nested_extra_key_or_missing_key_refused(self):
        enc_extra = table_gate_encoding_report()
        enc_extra['census']['a']['extra_field'] = 1
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc_extra)

        enc_missing = table_gate_encoding_report()
        del enc_missing['census']['b']['conflict']
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc_missing)

        enc_null = table_gate_encoding_report()
        enc_null['census']['a'] = None
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc_null)

        enc_subset = table_gate_encoding_report()
        enc_subset['census']['a']['reason_2'] = 51
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc_subset)

    # Reviewer counterexample 3f + Ruling F: K1 leaf count 99,999, leaf kinds/shapes/entry reconciliation
    def test_counterexample_k1_leaf_count_99999_and_shape_kind_reconciliation_refused(self):
        rep_k1 = table_gate_leaves_report()
        rep_k1['k1']['leaves'] = 99999
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_k1)

        rep_k1_b = table_gate_leaves_report()
        rep_k1_b['k1']['bytes'] = 1
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_k1_b)

        rep_k1_r = table_gate_leaves_report()
        rep_k1_r['k1']['rows'] = 222
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_k1_r)

        bad_kind = {'family': 'binding', 'path': '.binding', 'kinds': ['shape', 'bytes'],
                    'differing_bytes': 4, 'base_shape': [8], 'head_shape': [8]}
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(table_gate_leaves_report([bad_kind]))

        good_leaf = {'family': 'binding', 'path': '.binding', 'kinds': ['bytes'],
                     'differing_bytes': 4, 'base_shape': [8], 'head_shape': [8]}
        rep_bad_shape = table_gate_leaves_report([good_leaf])
        rep_bad_shape['differing'][0]['base_shape'] = [16]
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_bad_shape)

        rep_float_shape = table_gate_leaves_report([good_leaf])
        rep_float_shape['differing'][0]['base_shape'] = [8.0]
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_float_shape)

        rep_entry = table_gate_leaves_report([good_leaf])
        rep_entry['differences'][0]['entry'] = [8]
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_entry)

        rep_mult = table_gate_leaves_report()
        rep_mult['measured']['binding']['.binding'] = 33
        rep_mult['families']['binding']['bytes'] = 33
        rep_mult['bytes'] += 1
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep_mult)

    # Reviewer counterexample: reduced modes deleted and --mode flag refused
    def test_counterexample_reduced_modes_deleted_and_mode_flag_refused(self):
        self.assertFalse(hasattr(CD, 'MODES'))
        with self.assertRaises(TypeError):
            CD.check(declared_doc(), full_reports()[:2], mode='tables-only')
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            for name, obj in (('d.json', declared_doc()), ('l.json', table_gate_leaves_report()),
                              ('e.json', table_gate_encoding_report()), ('g.json', engine_tables_report())):
                (f / name).write_text(json.dumps(obj), encoding='utf-8')
            base = [
                '--declared', str(f / 'd.json'),
                '--table-gate-leaves', str(f / 'l.json'),
                '--table-gate-encoding', str(f / 'e.json'),
                '--engine-tables', str(f / 'g.json'),
            ]
            for mode_arg in ('full', 'tables-only', 'random-play-only'):
                p = self._run_cli(*base, '--mode', mode_arg)
                self.assertEqual(p.returncode, 2, f'--mode {mode_arg} must refuse')

    # Ruling G: repeated CLI arguments refuse for EVERY option
    def test_counterexample_repeated_cli_arguments_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)
            for name, obj in (('d.json', declared_doc()), ('l.json', table_gate_leaves_report()),
                              ('e.json', table_gate_encoding_report()), ('g.json', engine_tables_report())):
                (f / name).write_text(json.dumps(obj), encoding='utf-8')
            base = [
                '--declared', str(f / 'd.json'),
                '--table-gate-leaves', str(f / 'l.json'),
                '--table-gate-encoding', str(f / 'e.json'),
                '--engine-tables', str(f / 'g.json'),
            ]
            repeats = (
                ('--declared', str(f / 'd.json')),
                ('--table-gate-leaves', str(f / 'l.json')),
                ('--table-gate-encoding', str(f / 'e.json')),
                ('--engine-tables', str(f / 'g.json')),
                ('--json', str(f / 'out1.json'), '--json', str(f / 'out2.json')),
            )
            for extra in repeats:
                with self.subTest(repeat=extra[0]):
                    p = self._run_cli(*base, *extra)
                    self.assertEqual(p.returncode, 2, f'repeated {extra[0]} must refuse')

    def test_missing_leg_refused(self):
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports()[:2])

    def test_duplicate_leg_refused_before_matching(self):
        reps = full_reports()
        reps.append(reps[0])
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), reps)

    def test_contradictory_pricer_and_ordinary_forms_refused(self):
        mixed = engine_tables_report([])
        mixed['live_equal'] = False
        mixed['live_differences'] = ["tables['engine'].type_chart: bytes differ (byte 0)"]
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(mixed)

        pricer_only = {
            'bank_digest': 'a' * 64,
            'entries': 240,
            'live_equal': True,
            'live_differences': [],
            'recorded_live_digest_equal': False,
        }
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(pricer_only)

    def test_engine_tables_present_on_one_side_only_refused(self):
        rep = engine_tables_report([
            "tables['engine'].extra_leaf: present on one side only (241 against 240 entries)",
        ])
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep)

    def test_engine_tables_structure_differs_refused(self):
        rep = engine_tables_report([
            "tables['engine'].a: structure differs (the other side has tables['engine'].b here)",
        ])
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep)

    def test_engine_tables_no_limit_or_truncated_evidence_refused(self):
        for drop in ('uncapped', 'truncated', 'limit'):
            rep = engine_tables_report([])
            del rep[drop]
            with self.subTest(missing=drop), self.assertRaises(CD.Refused):
                CD.parse_engine_tables(rep)
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], uncapped=False))
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], truncated=True))
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], entries_base=240, entries_head=240, limit=20))

    def test_engine_tables_unequal_digest_beside_empty_list_refused(self):
        rep = engine_tables_report([], base_digest='a' * 64, head_digest='b' * 64)
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep)
        rep2 = engine_tables_report(
            ["tables['engine'].type_chart: bytes differ (byte 0)"],
            base_digest='a' * 64, head_digest='a' * 64,
        )
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep2)

    def test_engine_tables_unequal_lengths_refused(self):
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], entries_base=240, entries_head=239))

    def test_engine_tables_truncated_int_one_refused(self):
        for bad_val in (1, 0):
            rep = engine_tables_report([])
            rep['truncated'] = bad_val
            with self.subTest(truncated=bad_val), self.assertRaises(CD.Refused):
                CD.parse_engine_tables(rep)

    def test_table_gate_leaves_unclosed_unknown_keys_refused(self):
        rep = table_gate_leaves_report()
        rep['decision'] = 'pass'
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep)

        rep2 = table_gate_leaves_report()
        rep2['families']['binding']['extra'] = 0
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep2)

        enc = table_gate_encoding_report()
        enc['extra'] = True
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc)

    def test_nonfinite_overflow_1e999_refused(self):
        for raw in (
            '{"schema": "pokezero.declared-differences.v1", "change": "x", "declared": {}, "x": 1e999}',
            '{"a": -1e999}',
            '{"a": NaN}',
            '{"a": Infinity}',
        ):
            with self.subTest(raw=raw), self.assertRaises(CD.Refused):
                CD.parse_json_text(raw)

        enc = table_gate_encoding_report(['numeric_features'])
        enc['differences'][0]['a'] = float('inf')
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc)

    def test_duplicate_observed_table_leaves_refused(self):
        leaf = {'family': 'observation', 'path': '.belief.law_valid', 'kinds': ['bytes'],
                'differing_bytes': 8, 'base_shape': [221], 'head_shape': [221]}
        rep = table_gate_leaves_report([leaf, copy.deepcopy(leaf)])
        self.assertEqual(rep['families']['observation']['leaves'], 4)
        self.assertEqual(rep['families']['observation']['differing_leaves'], 2)
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep)

    def test_malformed_declared_list_and_optional_guards_refused(self):
        bad_docs = [
            (['not', 'a', 'dict'], 'not a dict'),
            ({'schema': CD.DECLARED_SCHEMA, 'change': 'x'}, 'missing declared'),
            ({**declared_doc(), 'extra': 1}, 'extra top-level key'),
            ({**declared_doc(), 'schema': 'wrong.v1'}, 'wrong schema'),
            ({**declared_doc(), 'change': '   '}, 'blank change'),
            (declared_doc(unknown_section=[]), 'unknown section'),
            (declared_doc(table_gate_leaves=[{'family': 'observation', 'path': '.belief.*', 'reason': 'r'}]), 'wildcard'),
            (declared_doc(table_gate_leaves=[
                {'family': 'observation', 'path': '.x', 'reason': 'r1'},
                {'family': 'observation', 'path': '.x', 'reason': 'r2'},
            ]), 'duplicate declaration'),
            (declared_doc(engine_tables=[{'path': 'tables.a', 'reason': 'r', 'optional': True}]), 'optional without reason'),
            (declared_doc(engine_tables=[{'path': 'tables.a', 'reason': 'r', 'optional': True, 'optional_reason': '  '}]), 'blank optional_reason'),
            (declared_doc(engine_tables=[{'path': 'tables.a', 'reason': 'r', 'optional': False, 'optional_reason': 'dangling'}]), 'optional_reason on false'),
            (declared_doc(engine_tables=[{'path': 'tables.a', 'reason': 'r', 'optional': 1, 'optional_reason': 'int bool'}]), 'optional as int 1'),
        ]
        for doc, label in bad_docs:
            with self.subTest(case=label), self.assertRaises(CD.Refused):
                CD.validate_declared(doc)


# ------------------------------------------------------------------------------------------------ CLI, digests, exclusive write & boundary

class CommandLineAndBoundaryTests(unittest.TestCase):

    def _run(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)

    def test_write_exclusive_refuses_existing_file_without_truncating(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'report.json'
            target.write_text('original-content\n', encoding='utf-8')
            with self.assertRaises(CD.Refused):
                CD.write_exclusive(target, 'overwritten\n')
            self.assertEqual(target.read_text(encoding='utf-8'), 'original-content\n')

            fresh = Path(tmp) / 'fresh.json'
            CD.write_exclusive(fresh, 'fresh-content\n')
            self.assertEqual(fresh.read_text(encoding='utf-8'), 'fresh-content\n')

    def test_receipt_digests_match_actual_file_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {
                'declared': folder / 'declared.json',
                'leaves': folder / 'leaves.json',
                'encoding': folder / 'encoding.json',
                'engine': folder / 'engine.json',
            }
            files['declared'].write_text(json.dumps(declared_doc()), encoding='utf-8')
            files['leaves'].write_text(json.dumps(table_gate_leaves_report()), encoding='utf-8')
            files['encoding'].write_text(json.dumps(table_gate_encoding_report()), encoding='utf-8')
            files['engine'].write_text(json.dumps(engine_tables_report()), encoding='utf-8')
            out = folder / 'receipt.json'
            p = self._run(
                '--declared', str(files['declared']),
                '--table-gate-leaves', str(files['leaves']),
                '--table-gate-encoding', str(files['encoding']),
                '--engine-tables', str(files['engine']),
                '--json', str(out),
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            receipt = json.loads(out.read_text(encoding='utf-8'))
            sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(receipt['declared_sha256'], sha(files['declared']))
            by_leg = {item['leg']: item['sha256'] for item in receipt['inputs']}
            self.assertEqual(by_leg, {
                'table_gate_leaves': sha(files['leaves']),
                'table_gate_channels': sha(files['encoding']),
                'engine_tables': sha(files['engine']),
            })

    def test_cli_pass_fail_refused_and_missing_or_bad_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            leaf = {'family': 'binding', 'path': '.binding', 'kinds': ['bytes'],
                    'differing_bytes': 4, 'base_shape': [8], 'head_shape': [8]}
            f_leaves = folder / 'leaves.json'
            f_enc = folder / 'enc.json'
            f_eng = folder / 'eng.json'
            f_leaves.write_text(json.dumps(table_gate_leaves_report([leaf])))
            f_enc.write_text(json.dumps(table_gate_encoding_report()))
            f_eng.write_text(json.dumps(engine_tables_report()))

            decl_empty = folder / 'empty.json'
            decl_empty.write_text(json.dumps(declared_doc()))
            base_args = [
                '--table-gate-leaves', str(f_leaves),
                '--table-gate-encoding', str(f_enc),
                '--engine-tables', str(f_eng),
            ]

            # Unnamed difference -> exit 1
            out_fail = folder / 'fail.json'
            p = self._run('--declared', str(decl_empty), *base_args, '--json', str(out_fail))
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertTrue(out_fail.is_file())
            self.assertFalse(json.loads(out_fail.read_text())['passed'])

            # Existing --json -> exit 2
            p = self._run('--declared', str(decl_empty), *base_args, '--json', str(out_fail))
            self.assertEqual(p.returncode, 2)

            # Named difference -> exit 0
            decl_named = folder / 'named.json'
            decl_named.write_text(json.dumps(declared_doc(table_gate_leaves=[
                {'family': 'binding', 'path': '.binding', 'reason': 'expected pin change'},
            ])))
            out_pass = folder / 'pass.json'
            p = self._run('--declared', str(decl_named), *base_args, '--json', str(out_pass))
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertTrue(json.loads(out_pass.read_text())['passed'])

            # Missing leg -> exit 2, writes no report
            out_missing = folder / 'missing.json'
            p = self._run('--declared', str(decl_named),
                          '--table-gate-leaves', str(f_leaves),
                          '--table-gate-encoding', str(f_enc),
                          '--json', str(out_missing))
            self.assertEqual(p.returncode, 2)
            self.assertFalse(out_missing.exists())

            # 1e999 in JSON file on CLI -> exit 2, writes no report
            decl_inf = folder / 'inf.json'
            decl_inf.write_text('{"schema": "pokezero.declared-differences.v1", "change": "x", "declared": {"k": 1e999}}')
            out_inf = folder / 'inf_out.json'
            p = self._run('--declared', str(decl_inf), *base_args, '--json', str(out_inf))
            self.assertEqual(p.returncode, 2)
            self.assertFalse(out_inf.exists())

            # Duplicate JSON key -> exit 2
            decl_dup = folder / 'dup.json'
            decl_dup.write_text('{"schema": "pokezero.declared-differences.v1", "change": "a", "change": "b", "declared": {}}')
            p = self._run('--declared', str(decl_dup), *base_args)
            self.assertEqual(p.returncode, 2)

    def test_no_tolerance_and_zero_engine_imports_and_no_policy_in_comparators(self):
        script_src = SCRIPT.read_text(encoding='utf-8')
        self.assertIsNone(re.search(r'\b1e-\d+\b|isclose', script_src), 'tolerance found in script')

        # Pure stdlib: zero imports from gpu_engine, pokezero, jax, numpy
        tree = ast.parse(script_src)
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

    def test_mutation_table_sites_are_unique(self):
        import check_declared_differences_mutations as M
        src = SCRIPT.read_text(encoding='utf-8')
        for row in M.MUTATIONS:
            with self.subTest(mutation=row['id']):
                self.assertEqual(src.count(row['old']), 1, f"{row['id']}: site must match exactly once")
                if 'extra' in row:
                    self.assertEqual(src.count(row['extra'][0]), 1, f"{row['id']}: extra site must match exactly once")


if __name__ == '__main__':
    unittest.main()
