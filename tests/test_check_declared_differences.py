"""Tests for scripts/check_declared_differences.py.

Covers every fail-closed rule and counterexample:
- mandatory 4-leg full mode and explicit named reduced modes (missing leg, extra leg,
  duplicate leg refused before matching);
- unnamed differences fail (exit 1) and named differences pass (exit 0) across all four
  legs (table gate leaves, table gate encoding channels, engine tables, random play);
- unused required declarations fail by default (exit 1); per-entry optional declarations
  require a non-empty optional_reason and are recorded in the receipt with observed status;
- closed schemas per leg (unknown keys refused at top and nested levels);
- contradictory dual representations (pricer + ordinary forms) refused;
- every incompleteness marker refused: truncation, limit reached, missing limit/truncated/
  uncapped evidence, "structure differs", "present on one side only", unequal lengths,
  unequal digest beside empty difference list;
- random play requires expected_pairs (written in receipt), full totals/completion/
  status_counts consistency (1 matched row of 200 refused, contradictory status_counts
  refused, compact field vs first_divergence refused);
- non-finite numbers however spelled (NaN, Infinity, 1e999, -1e999) and wrong boolean
  types (truncated: 1, optional: 1) refused;
- encoding channel policy and per-channel output lists verified in receipt;
- the three mutation-table catches: duplicate observed table leaves (with family leaves >= 2),
  receipt SHA-256 digests verified against actual file bytes, and write_exclusive exercised
  directly against an existing file without truncation;
- zero-import / no-policy-in-comparators boundary and mutation-table site uniqueness.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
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
        'observation': {'.belief.law_valid': 221, '.belief.law_count': 221},
        'calculator': {'k.species_class': 442},
        'binding': {'.binding': 64},
    }
    shapes = {
        'observation': {'.belief.law_valid': [221], '.belief.law_count': [221]},
        'calculator': {'k.species_class': [221, 2]},
        'binding': {'.binding': [16]},
    }
    fam_diff_leaves = {'observation': 0, 'calculator': 0, 'binding': 0}
    fam_diff_bytes = {'observation': 0, 'calculator': 0, 'binding': 0}
    examples = []
    for d in differing:
        fam_diff_leaves[d['family']] += 1
        fam_diff_bytes[d['family']] += d['differing_bytes']
        if len(examples) < 10:
            examples.append({
                'family': d['family'],
                'path': d['path'],
                'kinds': list(d['kinds']),
                'differing_bytes': d['differing_bytes'],
                'entry': [0],
                'base': f"uint8{d['base_shape']}",
                'head': f"uint8{d['head_shape']}",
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
            'leaves': 2,
            'rows': 221,
            'bytes': 442,
            'differing_leaves': fam_diff_leaves['observation'],
            'differing_bytes': fam_diff_bytes['observation'],
        },
        'differing': list(differing),
        'examples': 10,
        'differences': examples,
        'measured': measured,
        'shapes': shapes,
    }


def table_gate_encoding_report(diff_channels=(), *, profile='complete'):
    names = sorted(CD.TABLE_GATE_PROFILE_CHANNELS[profile])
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
        'census': {'a': {'belief_tokens_known': 0}, 'b': {'belief_tokens_known': 0}},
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


def fidelity_row(game_id, status='MATCHED_TERMINAL', first_divergence=None):
    return {
        'game_id': game_id,
        'team_ids': [2 * game_id, 2 * game_id + 1],
        'steps': [],
        'status': status,
        'first_divergence': first_divergence,
        'gpu_ordinary_turns': 12,
    }


def random_play_trace(rows):
    counts = {}
    matched = 0
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
        if r['status'] in CD.MATCHED_STATUSES:
            matched += 1
    total = len(rows)
    rem = total - matched
    return {
        'schema': CD.FIDELITY_TRACE_SCHEMA,
        'source_commit': '9' * 40,
        'source_sha256': {'gpu_engine/transition.py': '8' * 64},
        'pool_sha256': '7' * 64,
        'roster': {'first_game': 50200, 'games': total},
        'format': 'gen3customgame@@@sleepclausemod',
        'format_id': 'gen3customgame@@@sleepclausemod',
        'chance_tape_schema': 'pokezero.gpu_chance_tape.v6',
        'ordinary_turn_cap': 20,
        'request_cap': 200,
        'action_law': 'uniform',
        'chance': 'coupled',
        'scope': 'unfiltered',
        'jax': '0.12.0',
        'backend': 'cpu',
        'protocol_completed': True,
        'status_counts': counts,
        'rows': list(rows),
        'matched': matched,
        'remaining_or_nonmatched': rem,
        'upper_nonmatch_fraction': rem / total if total else 0.0,
        'gate': 'NOT_QUALIFIED_PENDING_MECHANIC_CLASSIFICATION',
    }


def random_play_compact(games, first_divergences):
    counts = {}
    mismatches = len(first_divergences)
    matched = games - mismatches
    if matched:
        counts['MATCHED_TERMINAL'] = matched
    for entry in first_divergences:
        counts[entry['status']] = counts.get(entry['status'], 0) + 1
    return {
        'schema': CD.COMPACT_RANDOM_PLAY_SCHEMA,
        'protocol_completed': True,
        'truncated': False,
        'games': games,
        'matched': matched,
        'mismatches': mismatches,
        'status_counts': counts,
        'first_divergences': list(first_divergences),
    }


def full_reports(*, leaves=None, encoding=None, engine=None, random_play=None):
    return [
        ('table_gate_leaves', 'leaves.json', table_gate_leaves_report() if leaves is None else leaves, '1' * 64),
        ('table_gate_channels', 'encoding.json', table_gate_encoding_report() if encoding is None else encoding, '2' * 64),
        ('engine_tables', 'engine.json', engine_tables_report() if engine is None else engine, '3' * 64),
        ('random_play', 'random.json',
         random_play_trace([fidelity_row(50200), fidelity_row(50201)]) if random_play is None else random_play,
         '4' * 64),
    ]


# ------------------------------------------------------------------------------------------------ core pass / fail tests

class DeclaredDifferencesBehaviorTests(unittest.TestCase):

    def test_full_mode_zero_differences_passes_and_records_receipt_metadata(self):
        code, res = CD.check(declared_doc(), full_reports(), mode='full', expected_pairs=2)
        self.assertEqual(code, 0)
        self.assertTrue(res['passed'])
        self.assertEqual(res['mode'], 'full')
        self.assertEqual(res['required_legs'], list(CD.MODES['full']))
        self.assertEqual(res['expected_random_play_pairs'], 2)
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

        code, res = CD.check(declared_doc(), reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 1)
        self.assertEqual(res['counts']['unnamed'], 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], '.belief.law_valid')

        wrong_fam = declared_doc(table_gate_leaves=[
            {'family': 'calculator', 'path': '.belief.law_valid', 'reason': 'wrong family'},
        ])
        code, _ = CD.check(wrong_fam, reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 1)

        named = declared_doc(table_gate_leaves=[
            {'family': 'observation', 'path': '.belief.law_valid', 'reason': 'expected pin-move belief change'},
        ])
        code, res = CD.check(named, reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 1)

    def test_table_gate_encoding_unnamed_fails_and_named_passes(self):
        reports = full_reports(encoding=table_gate_encoding_report(['structure', 'policy_logits']))
        partial = declared_doc(table_gate_channels=[
            {'channel': 'structure', 'reason': 'expected structure shift'},
        ])
        code, res = CD.check(partial, reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 1)
        self.assertEqual([u['observed']['channel'] for u in res['unnamed']], ['policy_logits'])

        full = declared_doc(table_gate_channels=[
            {'channel': 'structure', 'reason': 'expected structure shift'},
            {'channel': 'policy_logits', 'reason': 'downstream actor shift'},
        ])
        code, res = CD.check(full, reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 2)

    def test_engine_tables_unnamed_fails_and_named_passes(self):
        diff_str = "tables['engine'].type_chart: bytes differ (int32 [18, 18]; first differing byte 4)"
        reports = full_reports(engine=engine_tables_report([diff_str]))

        code, res = CD.check(declared_doc(), reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 1)
        self.assertEqual(res['unnamed'][0]['observed']['path'], "tables['engine'].type_chart")

        named = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': '24c80eef type chart ghost->fairy/stellar'},
        ])
        code, res = CD.check(named, reports, mode='full', expected_pairs=2)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 1)

        # Structured closed dict form also works
        structured = engine_tables_report([
            {'path': "tables['engine'].type_chart", 'kind': 'bytes', 'detail': 'first differing byte 4'},
        ])
        code, _ = CD.check(named, full_reports(engine=structured), mode='full', expected_pairs=2)
        self.assertEqual(code, 0)

    def test_random_play_unnamed_fails_and_named_passes(self):
        trace = random_play_trace([
            fidelity_row(50200, 'MATCHED_TERMINAL', None),
            fidelity_row(50201, 'STATE_MISMATCH', [
                {'field': '0:0:hp', 'showdown': 120, 'gpu': 100},
                {'field': '0:0:status', 'showdown': '', 'gpu': 'par'},
            ]),
            fidelity_row(50202, 'UNRESOLVED_CHANCE_ROLE', None),
        ])
        reports = full_reports(random_play=trace)

        partial = declared_doc(random_play=[
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'known'},
        ])
        code, res = CD.check(partial, reports, mode='full', expected_pairs=3)
        self.assertEqual(code, 1)
        self.assertEqual(res['counts']['matched'], 1)
        self.assertEqual(res['counts']['unnamed'], 2)

        full = declared_doc(random_play=[
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'cause 2'},
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:status', 'reason': 'cause 2'},
            {'game_id': 50202, 'status': 'UNRESOLVED_CHANCE_ROLE', 'field': None, 'reason': 'known role'},
        ])
        code, res = CD.check(full, reports, mode='full', expected_pairs=3)
        self.assertEqual(code, 0)
        self.assertEqual(res['counts']['matched'], 3)

        # Compact receipt in named random-play-only mode
        compact = random_play_compact(100, [
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'first_divergence': [
                {'field': '0:0:hp'}, {'field': '0:0:status'},
            ]},
            {'game_id': 50202, 'status': 'UNRESOLVED_CHANCE_ROLE', 'field': None},
        ])
        code, res = CD.check(full, [('random_play', 'compact.json', compact, '4' * 64)],
                             mode='random-play-only', expected_pairs=100)
        self.assertEqual(code, 0)
        self.assertEqual(res['mode'], 'random-play-only')
        self.assertEqual(res['expected_random_play_pairs'], 100)
        self.assertEqual(res['counts']['matched'], 3)

    def test_unused_required_declaration_fails_and_optional_passes_with_receipt(self):
        # Ruling 2: unused required declaration FAILS by default (exit 1)
        decl_req = declared_doc(engine_tables=[
            {'path': "tables['engine'].unused_leaf", 'reason': 'stale declaration'},
        ])
        code, res = CD.check(decl_req, full_reports(), mode='full', expected_pairs=2)
        self.assertEqual(code, 1)
        self.assertFalse(res['passed'])
        self.assertEqual(res['counts']['unused_required'], 1)
        self.assertEqual(len(res['unused_declarations']), 1)

        # Per-entry optional=True with non-empty optional_reason passes and is listed in receipt with observed status
        diff_str = "tables['engine'].type_chart: bytes differ (int32 [18, 18]; first differing byte 4)"
        decl_opt = declared_doc(engine_tables=[
            {'path': "tables['engine'].type_chart", 'reason': 'expected type chart shift',
             'optional': True, 'optional_reason': 'fires only when type chart is rebuilt'},
            {'path': "tables['engine'].rare_leaf", 'reason': 'conditional shift',
             'optional': True, 'optional_reason': 'only fires on optional feature flag'},
        ])
        code, res = CD.check(decl_opt, full_reports(engine=engine_tables_report([diff_str])),
                             mode='full', expected_pairs=2)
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

    def test_tables_only_named_mode_passes_without_random_play(self):
        reports = full_reports()[:3]
        code, res = CD.check(declared_doc(), reports, mode='tables-only')
        self.assertEqual(code, 0)
        self.assertEqual(res['mode'], 'tables-only')
        self.assertEqual(res['required_legs'], ['table_gate_leaves', 'table_gate_channels', 'engine_tables'])
        self.assertIsNone(res['expected_random_play_pairs'])


# ------------------------------------------------------------------------------------------------ counterexample refusal tests

class VerdictCounterexampleRefusalTests(unittest.TestCase):

    def test_missing_leg_refused(self):
        # Full mode with only 3 of 4 legs -> Refused
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports()[:3], mode='full', expected_pairs=2)
        # Missing expected_pairs in full mode -> Refused
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports(), mode='full', expected_pairs=None)
        # Extra leg in tables-only mode -> Refused
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), full_reports(), mode='tables-only')

    def test_duplicate_leg_refused_before_matching(self):
        reps = full_reports()
        reps.append(reps[0])  # duplicate table_gate_leaves
        with self.assertRaises(CD.Refused):
            CD.check(declared_doc(), reps, mode='full', expected_pairs=2)

    def test_contradictory_pricer_and_ordinary_forms_refused(self):
        # Report carrying both pricer-form and ordinary-form keys -> Refused
        mixed = engine_tables_report([])
        mixed['live_equal'] = False
        mixed['live_differences'] = ["tables['engine'].type_chart: bytes differ (byte 0)"]
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(mixed)

        # Standalone pricer form without closed engine-tables schema -> Refused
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

        rep_obj = engine_tables_report([
            {'path': "tables['engine'].extra_leaf", 'kind': 'present_on_one_side_only', 'detail': '241 vs 240'},
        ])
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep_obj)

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

        # uncapped=False refused
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], uncapped=False))

        # truncated=True refused
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], truncated=True))

        # limit <= entries_base refused (e.g. default cap 20 over 240 entries)
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(engine_tables_report([], entries_base=240, entries_head=240, limit=20))

    def test_engine_tables_unequal_digest_beside_empty_list_refused(self):
        # Unequal digests with equal=True and empty differences -> Refused
        rep = engine_tables_report([], base_digest='a' * 64, head_digest='b' * 64)
        with self.assertRaises(CD.Refused):
            CD.parse_engine_tables(rep)

        # Equal digests beside non-empty differences -> Refused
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
        # Python compares 1 == True and 0 == False; exact bool type is required
        for bad_val in (1, 0):
            rep = engine_tables_report([])
            rep['truncated'] = bad_val
            with self.subTest(truncated=bad_val), self.assertRaises(CD.Refused):
                CD.parse_engine_tables(rep)

    def test_random_play_one_matched_row_of_200_refused(self):
        # Report with 1 matched row when expected_pairs=200 -> Refused
        one_row = random_play_trace([fidelity_row(50200, 'MATCHED_TERMINAL', None)])
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(one_row, expected_pairs=200)

        # Compact receipt claiming games=1 when expected_pairs=200 -> Refused
        one_compact = random_play_compact(1, [])
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(one_compact, expected_pairs=200)

    def test_random_play_contradictory_status_counts_refused(self):
        # Trace whose status_counts disagrees with rows
        trace = random_play_trace([
            fidelity_row(50200, 'MATCHED_TERMINAL', None),
            fidelity_row(50201, 'STATE_MISMATCH', [{'field': '0:0:hp', 'showdown': 10, 'gpu': 9}]),
        ])
        trace['status_counts'] = {'MATCHED_TERMINAL': 1, 'LEGAL_ACTION_MISMATCH': 1}
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(trace, expected_pairs=2)

        # Compact receipt whose per-status counts disagree with first_divergences
        compact = random_play_compact(2, [
            {'game_id': 50201, 'status': 'STATE_MISMATCH', 'field': '0:0:hp'},
        ])
        compact['status_counts'] = {'MATCHED_TERMINAL': 1, 'LEGAL_ACTION_MISMATCH': 1}
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(compact, expected_pairs=2)

    def test_random_play_compact_field_vs_first_divergence_refused(self):
        compact = random_play_compact(2, [
            {
                'game_id': 50201,
                'status': 'STATE_MISMATCH',
                'field': '0:0:hp',
                'first_divergence': [{'field': '0:0:status'}],
            },
        ])
        with self.assertRaises(CD.Refused):
            CD.parse_random_play(compact, expected_pairs=2)

    def test_table_gate_leaves_unclosed_unknown_keys_refused(self):
        # Top-level unknown key
        rep = table_gate_leaves_report()
        rep['decision'] = 'pass'
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep)

        # Nested unknown key inside families
        rep2 = table_gate_leaves_report()
        rep2['families']['binding']['extra'] = 0
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_leaves(rep2)

        # Encoding report unknown key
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

        # Also refused for in-memory Python floats passed directly to parsers
        enc = table_gate_encoding_report(['numeric_features'])
        enc['differences'][0]['a'] = float('inf')
        with self.assertRaises(CD.Refused):
            CD.parse_table_gate_encoding(enc)

    def test_duplicate_observed_table_leaves_refused(self):
        # Family 'observation' has 2 measured leaves (.belief.law_valid, .belief.law_count),
        # so differing_leaves=2 <= leaves=2 and all family/byte sums hold; ONLY the duplicate-leaf
        # guard catches [leaf, leaf].
        leaf = {'family': 'observation', 'path': '.belief.law_valid', 'kinds': ['bytes'],
                'differing_bytes': 8, 'base_shape': [221], 'head_shape': [221]}
        rep = table_gate_leaves_report([leaf, copy.deepcopy(leaf)])
        self.assertEqual(rep['families']['observation']['leaves'], 2)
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
            (declared_doc(random_play=[{'game_id': True, 'status': 'STATE_MISMATCH', 'field': '0:0:hp', 'reason': 'r'}]), 'bool game_id'),
            (declared_doc(random_play=[{'game_id': 1, 'status': 'HARNESS_ERROR', 'field': None, 'reason': 'r'}]), 'HARNESS_ERROR declared'),
            (declared_doc(random_play=[{'game_id': 1, 'status': 'MATCHED_TERMINAL', 'field': None, 'reason': 'r'}]), 'matched status declared'),
            (declared_doc(random_play=[{'game_id': 1, 'status': 'STATE_MISMATCH', 'field': None, 'reason': 'r'}]), 'null field on STATE_MISMATCH'),
        ]
        for doc, label in bad_docs:
            with self.subTest(case=label), self.assertRaises(CD.Refused):
                CD.validate_declared(doc)


# ------------------------------------------------------------------------------------------------ CLI, digests, exclusive write & boundary

class CommandLineAndBoundaryTests(unittest.TestCase):

    def _run(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)

    def test_write_exclusive_refuses_existing_file_without_truncating(self):
        # Exercises write_exclusive directly so replacing O_CREAT|O_EXCL with O_CREAT|O_TRUNC fails by assertion.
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
        # Verifies declared_sha256 and every input sha256 match actual file bytes (catches zeroed digests).
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = {
                'declared': folder / 'declared.json',
                'leaves': folder / 'leaves.json',
                'encoding': folder / 'encoding.json',
                'engine': folder / 'engine.json',
                'random': folder / 'random.json',
            }
            files['declared'].write_text(json.dumps(declared_doc()), encoding='utf-8')
            files['leaves'].write_text(json.dumps(table_gate_leaves_report()), encoding='utf-8')
            files['encoding'].write_text(json.dumps(table_gate_encoding_report()), encoding='utf-8')
            files['engine'].write_text(json.dumps(engine_tables_report()), encoding='utf-8')
            files['random'].write_text(
                json.dumps(random_play_trace([fidelity_row(50200), fidelity_row(50201)])),
                encoding='utf-8',
            )
            out = folder / 'receipt.json'
            p = self._run(
                '--declared', str(files['declared']),
                '--table-gate-leaves', str(files['leaves']),
                '--table-gate-encoding', str(files['encoding']),
                '--engine-tables', str(files['engine']),
                '--random-play', str(files['random']),
                '--expected-pairs', '2',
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
                'random_play': sha(files['random']),
            })

    def test_cli_full_pass_fail_refused_and_duplicate_or_missing_leg(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            leaf = {'family': 'binding', 'path': '.binding', 'kinds': ['bytes'],
                    'differing_bytes': 4, 'base_shape': [16], 'head_shape': [16]}
            f_leaves = folder / 'leaves.json'
            f_enc = folder / 'enc.json'
            f_eng = folder / 'eng.json'
            f_rp = folder / 'rp.json'
            f_leaves.write_text(json.dumps(table_gate_leaves_report([leaf])))
            f_enc.write_text(json.dumps(table_gate_encoding_report()))
            f_eng.write_text(json.dumps(engine_tables_report()))
            f_rp.write_text(json.dumps(random_play_trace([fidelity_row(50200), fidelity_row(50201)])))

            decl_empty = folder / 'empty.json'
            decl_empty.write_text(json.dumps(declared_doc()))
            base_args = [
                '--table-gate-leaves', str(f_leaves),
                '--table-gate-encoding', str(f_enc),
                '--engine-tables', str(f_eng),
                '--random-play', str(f_rp),
                '--expected-pairs', '2',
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

            # Missing leg in full mode -> exit 2, writes no report
            out_missing = folder / 'missing.json'
            p = self._run('--declared', str(decl_named),
                          '--table-gate-leaves', str(f_leaves),
                          '--table-gate-encoding', str(f_enc),
                          '--engine-tables', str(f_eng),
                          '--json', str(out_missing))
            self.assertEqual(p.returncode, 2)
            self.assertFalse(out_missing.exists())

            # Duplicate leg on CLI -> exit 2
            p = self._run('--declared', str(decl_named), *base_args, '--table-gate-leaves', str(f_leaves))
            self.assertEqual(p.returncode, 2)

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

    def test_mutation_table_sites_are_unique(self):
        import check_declared_differences_mutations as M
        src = SCRIPT.read_text(encoding='utf-8')
        for row in M.MUTATIONS:
            with self.subTest(mutation=row['id']):
                self.assertEqual(src.count(row['old']), 1, f"{row['id']}: site must match exactly once")


if __name__ == '__main__':
    unittest.main()
