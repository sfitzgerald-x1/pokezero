"""The witnessed verdict (gpu_engine/pin_gate_witness.py): the only qualifying verdict of the random-play gate,
derived from per-pair rows and directed case records, with every stored total checked against them."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

import numpy as np  # noqa: E402

from gpu_engine import pin_gate as gate  # noqa: E402
from gpu_engine import pin_gate_receipt as pgr  # noqa: E402
from gpu_engine import pin_gate_witness as witness  # noqa: E402

GAMES = 8
RANGE = [3508020000, 3508020000 + 2 * GAMES]
SOURCE_HEAD = 'b' * 40
DIRECTED_CAUSES = [c for c in gate.CAUSE_IDS if c not in ('grudge_recoil_ko', 'equal_speed_switch_in')]


def make_row(game, *, status='MATCHED_TERMINAL', ties=(1, 1), drag=(0, 0), observed=True, extra=None,
             cause=None, diffs=None, step=None):
    """A row shaped as the gate's workers write it: equal-Speed ties at step 2, other firings at step 5."""
    triggers = {c: 0 for c in gate.CAUSE_IDS}
    firings = []
    eq = ties[0] + ties[1]
    if eq:
        triggers['equal_speed_switch_in'] = eq
        fields = ['active_party_indices'] if observed else []
        firings.append(dict(cause='equal_speed_switch_in', step=2, count=eq, observed=bool(fields), fields=fields))
    for c, n in (extra or {}).items():
        triggers[c] += n
        fields = [gate.CONSEQUENTIAL_FIELDS[c][0]] if observed and gate.CONSEQUENTIAL_FIELDS[c] else []
        firings.append(dict(cause=c, step=5, count=n, observed=bool(fields), fields=fields))
    return dict(
        game_id=game, status=status, ordinary_turns=40, request_steps=48, attributed_cause=cause,
        first_divergence=diffs, mismatch_step=step, triggers=triggers,
        order_counts=dict(gate.empty_order_counts(), p1_first=ties[0], p2_first=ties[1],
                          phazing_drag_ties=drag[0] + drag[1], drag_p1_first=drag[0], drag_p2_first=drag[1]),
        unresolved_roles=[], comparison_digest=hashlib.sha256(f'pair {game}'.encode()).hexdigest(),
        digest_steps=49, firings=firings,
    )


def make_case(scenario, i, *, cause=None, check=None, status='EXACT', detected=True, orders=(0, 0), drag=(0, 0)):
    det = {c: 0 for c in gate.CAUSE_IDS}
    if cause is not None and cause != 'equal_speed_switch_in' and detected:
        det[cause] = 1
    return dict(scenario=scenario, case=f'k={i}', seed=[1, 2, 3, i], cause=cause, check=check, status=status,
                detected=det, orders=dict(gate.empty_order_counts(), p1_first=orders[0], p2_first=orders[1],
                                          phazing_drag_ties=drag[0] + drag[1],
                                          drag_p1_first=drag[0], drag_p2_first=drag[1]))


def directed_totals(records, divergences=()):
    """The directed run's own totals, as run_directed_scenarios reports them."""
    triggers = {c: 0 for c in gate.CAUSE_IDS}
    mm = {c: 0 for c in gate.CAUSE_IDS}
    orders = gate.empty_order_counts()
    status = {}
    for r in records:
        status[r['status']] = status.get(r['status'], 0) + 1
        for k in orders:
            orders[k] += r['orders'][k]
        triggers['equal_speed_switch_in'] += r['orders']['p1_first'] + r['orders']['p2_first']
        if r['cause'] not in (None, 'equal_speed_switch_in'):
            triggers[r['cause']] += 1
        if r['status'] in gate.DIRECTED_MISMATCH_STATUSES and r['cause'] is not None:
            mm[r['cause']] += 1
    return dict(case_records=list(records), directed_first_divergences=list(divergences), triggers=triggers,
                mismatches_by_cause=mm, order_counts=orders, status_counts=status, total_cases=len(records),
                harness_errors=sum(r['status'] in gate.DIRECTED_HARNESS_ERROR_STATUSES for r in records), skips=0,
                additional_directed_checks={})


def clean_directed():
    records = [make_case(f'pin_{c}', i, cause=c) for c in DIRECTED_CAUSES for i in range(24)]
    records += [make_case('pin_eqspeed', i, cause='equal_speed_switch_in', orders=(i % 2, 1 - i % 2))
                for i in range(8)]
    records += [make_case('pin_drag', 0, cause='equal_speed_switch_in', orders=(1, 0), drag=(1, 0)),
                make_case('pin_drag', 1, cause='equal_speed_switch_in', orders=(0, 1), drag=(0, 1))]
    return directed_totals(records)


def random_summary(rows, first_game=0):
    """The workers' totals for these rows, summed independently of the verifier."""
    status, triggers, orders, mm = {}, {c: 0 for c in gate.CAUSE_IDS}, gate.empty_order_counts(), {c: 0 for c in gate.CAUSE_IDS}
    fdiv, unatt = [], 0
    for r in rows:
        status[r['status']] = status.get(r['status'], 0) + 1
        for c, v in r['triggers'].items():
            triggers[c] += v
        for k in orders:
            orders[k] += r['order_counts'][k]
        if not pgr.is_matched_status(r['status']):
            for d in r['first_divergence'] or [dict(field=r['status'])]:
                fdiv.append(dict(pair=r['game_id'], step=r['mismatch_step'] or 0, field=d['field'],
                                 cause=r['attributed_cause']))
            if r['attributed_cause']:
                mm[r['attributed_cause']] += 1
            else:
                unatt += 1
    matched = sum(v for k, v in status.items() if pgr.is_matched_status(k))
    return dict(first_game=first_game, games=len(rows), status_counts=status, matched=matched,
                nonmatched=len(rows) - matched, harness_errors=0, skips=0, triggers=triggers, order_counts=orders,
                mismatches_by_cause=mm, unattributed_mismatches=unatt, first_divergences=fdiv,
                constructor_range=list(RANGE), turn_cap=200, request_cap=1000, full_state=True)


class WitnessCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pool = self.tmp / 'pool.npz'
        np.savez(self.pool, seeds=np.arange(RANGE[0], RANGE[1], dtype=np.int64))
        self.showdown = self.tmp / 'showdown'
        (self.showdown / '.git').mkdir(parents=True)
        (self.showdown / '.git/HEAD').write_text(pgr.SHOWDOWN_REVISION + '\n')
        self.source = self.tmp / 'source'
        (self.source / '.git').mkdir(parents=True)
        (self.source / '.git/HEAD').write_text(SOURCE_HEAD + '\n')
        patcher = patch.object(witness, 'SOURCE_ROOT', self.source)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self._tmp.cleanup)

    def write_rows(self, rows, name='random_play.jsonl'):
        path = self.tmp / name
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        return path

    def clean_rows(self):
        return [make_row(g) for g in range(GAMES)]

    def run_witness(self, rows_path, directed, *, stored=None, settings=None, games=GAMES, first_game=0, **kw):
        """Run the non-qualifying mechanics diagnostic over the small test roster."""
        return witness.verify_mechanics_diagnostic(
            rows_path=rows_path, pool_path=self.pool, showdown_root=self.showdown, first_game=first_game,
            games=games, registered_range=list(RANGE), directed=directed,
            settings=dict(witness.REGISTERED_SETTINGS, **(settings or {})), stored=stored, **kw)


class WitnessedVerdictTests(WitnessCase):
    def test_undersized_eight_pair_roster_refuses_qualifying_verdict_and_diagnostic_is_nonqualifying(self):
        rows = self.clean_rows()
        path = self.write_rows(rows)
        directed = clean_directed()
        # 8 pairs (and 3 pairs) with every floor met MUST refuse the qualifying verdict by name.
        with self.assertRaises(witness.UnregisteredRoster):
            witness.verify_witnessed_run(
                rows_path=path, pool_path=self.pool, showdown_root=self.showdown, first_game=0,
                games=GAMES, registered_range=list(RANGE), directed=directed,
                settings=dict(witness.REGISTERED_SETTINGS), stored=dict(random_play=random_summary(rows)))
        three_pool = self.tmp / 'pool3.npz'
        three_range = [3508020000, 3508020006]
        np.savez(three_pool, seeds=np.arange(three_range[0], three_range[1], dtype=np.int64))
        with self.assertRaises(witness.UnregisteredRoster):
            witness.verify_witnessed_run(
                rows_path=self.write_rows(rows[:3], 'three.jsonl'), pool_path=three_pool,
                showdown_root=self.showdown, first_game=0, games=3, registered_range=three_range,
                directed=directed, settings=dict(witness.REGISTERED_SETTINGS))
        # Wrong starting pair or wrong constructor range refuses by name too.
        with self.assertRaises(witness.UnregisteredRoster):
            witness.verify_witnessed_run(
                rows_path=path, pool_path=self.pool, showdown_root=self.showdown, first_game=1,
                games=witness.REGISTERED_GAMES, registered_range=list(witness.REGISTERED_CONSTRUCTOR_RANGE),
                directed=directed, settings=dict(witness.REGISTERED_SETTINGS))
        with self.assertRaises(witness.UnregisteredRoster):
            witness.verify_witnessed_run(
                rows_path=path, pool_path=self.pool, showdown_root=self.showdown, first_game=0,
                games=witness.REGISTERED_GAMES, registered_range=[3508000000, 3508020000],
                directed=directed, settings=dict(witness.REGISTERED_SETTINGS))
        # The separately named diagnostic result checks every floor and invariant, is always non-qualifying,
        # carries no `passed` field, and never exits 0.
        diag = self.run_witness(path, directed, stored=dict(random_play=random_summary(rows)))
        self.assertEqual(diag['schema'], witness.DIAGNOSTIC_SCHEMA)
        self.assertIs(diag['qualifying'], False)
        self.assertEqual(diag['reason'], witness.DIAGNOSTIC_REASON)
        self.assertNotIn('passed', diag)
        self.assertIs(diag['mechanics_ok'], True, diag['failures'])
        self.assertEqual(diag['failures'], [])
        self.assertEqual(witness.exit_status(diag), 1)
        md = witness.render_markdown(diag)
        self.assertIn('NON-QUALIFYING DIAGNOSTIC', md)
        self.assertNotIn('- Verdict: **PASS**', md)
        b = diag['bindings']
        self.assertEqual(b['rows_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(b['source_commit'], SOURCE_HEAD)
        self.assertEqual(b['showdown_commit'], pgr.SHOWDOWN_REVISION)
        self.assertEqual(b['pool_sha256'], gate.sha256_file(self.pool))
        self.assertEqual(b['unreachable_causes'], ['grudge_recoil_ko'])
        self.assertIsNone(b['roster_sha256'])
        self.assertRegex(b['addresses_sha256'], r'^[0-9a-f]{64}$')
        self.assertRegex(b['directed_records_sha256'], r'^[0-9a-f]{64}$')
        ev = diag['evidence']
        self.assertEqual(ev['matched'], GAMES)
        self.assertEqual(ev['causes']['equal_speed_switch_in']['qualifying_hits'], 2 * GAMES + 8 + 2)
        self.assertEqual(ev['equal_speed_ties']['p1_first'], GAMES + 4 + 1)
        self.assertEqual((ev['equal_speed_ties']['drag_p1_first'], ev['equal_speed_ties']['drag_p2_first']), (1, 1))
        self.assertEqual(ev['causes']['knock_off_then_trick']['floor_rule'], 'observed')
        self.assertEqual(diag['roster'], dict(first_game=0, games=GAMES, constructor_range=RANGE))
        self.assertEqual(diag['settings'], witness.REGISTERED_SETTINGS)
        # The diagnostic reader re-derives the same document from caller-supplied roster and settings.
        self.assertEqual(witness.check_mechanics_diagnostic(
            diag, rows_path=path, pool_path=self.pool, showdown_root=self.showdown, first_game=0, games=GAMES,
            registered_range=list(RANGE), directed=directed, settings=dict(witness.REGISTERED_SETTINGS),
            stored=dict(random_play=random_summary(rows))), diag)
        # The qualifying reader refuses both the diagnostic document and a forged 8-pair verdict document.
        with self.assertRaises(witness.WitnessRefused):
            witness.check_witnessed_verdict(
                diag, rows_path=path, pool_path=self.pool, showdown_root=self.showdown, directed=directed)
        forged_small = dict(
            schema=witness.SCHEMA, passed=True, failures=[], bindings=dict(b, roster_sha256=witness.REGISTERED_ROSTER_SHA256),
            roster=dict(first_game=0, games=GAMES, constructor_range=RANGE),
            settings=dict(witness.REGISTERED_SETTINGS), evidence=ev)
        with self.assertRaises(witness.UnregisteredRoster):
            witness.check_witnessed_verdict(
                forged_small, rows_path=path, pool_path=self.pool, showdown_root=self.showdown, directed=directed)

    def test_reviewer_reproduction_without_rows_is_refused(self):
        # No rows; totals asserted as 4,000 matched pairs; 20 directed hits per cause with no case record; one order.
        path = self.write_rows([])
        asserted = dict(first_game=0, games=4000, status_counts={'MATCHED_THROUGH_TURN1': 4000}, matched=4000,
                        nonmatched=0, harness_errors=0, skips=0, unattributed_mismatches=0,
                        triggers={c: 0 for c in gate.CAUSE_IDS}, mismatches_by_cause={c: 0 for c in gate.CAUSE_IDS},
                        order_counts={'p1_first': 20, 'p2_first': 0}, first_divergences=[])
        directed = dict(case_records=[], directed_first_divergences=[], triggers={c: 20 for c in gate.CAUSE_IDS},
                        order_counts={'p1_first': 20, 'p2_first': 0}, mismatches_by_cause={c: 0 for c in gate.CAUSE_IDS})
        pool = self.tmp / 'pool4000.npz'
        wide = [RANGE[0], RANGE[0] + 8000]
        np.savez(pool, seeds=np.arange(wide[0], wide[1], dtype=np.int64))
        for rows_path in (path, self.tmp / 'absent.jsonl'):
            with self.subTest(rows=rows_path.name):
                with self.assertRaises(witness.UnregisteredRoster):
                    witness.verify_witnessed_run(
                        rows_path=rows_path, pool_path=pool, showdown_root=self.showdown, first_game=0, games=4000,
                        registered_range=wide, directed=directed, settings=dict(witness.REGISTERED_SETTINGS),
                        stored=dict(random_play=asserted))
                with self.assertRaisesRegex(witness.WitnessRefused, 'no per-pair rows'):
                    witness.verify_mechanics_diagnostic(
                        rows_path=rows_path, pool_path=pool, showdown_root=self.showdown, first_game=0, games=4000,
                        registered_range=wide, directed=directed, settings=dict(witness.REGISTERED_SETTINGS),
                        stored=dict(random_play=asserted))
        # With real rows beside them, the asserted directed hits are still refused for want of case records.
        with self.assertRaisesRegex(witness.WitnessRefused, 'carries no per-case records|not the case records'):
            self.run_witness(self.write_rows(self.clean_rows()), dict(directed, case_records=[]))

    def test_one_missing_pair_address_is_refused(self):
        rows = self.clean_rows()
        del rows[5]
        with self.assertRaisesRegex(witness.WitnessRefused, r'coverage: 1 registered pairs have no row \(first \[5\]\)'):
            self.run_witness(self.write_rows(rows), clean_directed())

    def test_a_duplicate_pair_address_is_refused(self):
        rows = self.clean_rows()
        rows[6] = make_row(5)
        with self.assertRaisesRegex(witness.WitnessRefused, r'pair 5 duplicated \(first at row 6\)'):
            self.run_witness(self.write_rows(rows), clean_directed())

    def test_a_pair_outside_the_roster_is_refused(self):
        rows = self.clean_rows()
        rows[7] = make_row(GAMES)
        with self.assertRaisesRegex(witness.WitnessRefused, 'not an int inside the registered roster'):
            self.run_witness(self.write_rows(rows), clean_directed())

    def test_totals_that_disagree_with_the_rows_are_refused(self):
        rows = self.clean_rows()
        path = self.write_rows(rows)
        for key, value in (('matched', GAMES + 1), ('status_counts', {'MATCHED_TERMINAL': GAMES - 1, 'STATE_MISMATCH': 1}),
                           ('triggers', dict(random_summary(rows)['triggers'], knock_off_then_trick=20)),
                           ('matched', True if GAMES == 1 else float(GAMES))):
            with self.subTest(key=key, value=value):
                summary = dict(random_summary(rows), **{key: value})
                with self.assertRaisesRegex(witness.WitnessRefused, f'stored aggregate random_play.{key} disagrees'):
                    self.run_witness(path, clean_directed(), stored=dict(random_play=summary))

    def test_seat_counts_not_derivable_from_rows_are_refused(self):
        rows = self.clean_rows()
        summary = dict(random_summary(rows), order_counts={'p1_first': 20, 'p2_first': 0})
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate random_play.order_counts disagrees'):
            self.run_witness(self.write_rows(rows), clean_directed(), stored=dict(random_play=summary))
        directed = clean_directed()
        directed['order_counts'] = {'p1_first': 20, 'p2_first': 0}
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate directed.order_counts disagrees'):
            self.run_witness(self.write_rows(rows), directed)

    def test_a_directed_hit_without_a_case_record_is_refused(self):
        directed = clean_directed()
        directed['case_records'] = [r for r in directed['case_records'] if r['cause'] != 'knock_off_then_trick']
        directed['total_cases'] = len(directed['case_records'])
        directed['status_counts'] = {'EXACT': len(directed['case_records'])}
        with self.assertRaisesRegex(witness.WitnessRefused, 'directed hits of knock_off_then_trick .* case records'):
            self.run_witness(self.write_rows(self.clean_rows()), directed)
        with self.assertRaisesRegex(witness.WitnessRefused, 'carries no per-case records'):
            self.run_witness(self.write_rows(self.clean_rows()),
                             {k: v for k, v in clean_directed().items() if k != 'case_records'})

    def test_a_directed_case_counts_only_when_its_cause_was_observed(self):
        directed = clean_directed()
        rec = directed['case_records'][0]
        rec['detected'] = {c: 0 for c in gate.CAUSE_IDS}
        with self.assertRaisesRegex(witness.WitnessRefused, 'the detector never observed'):
            self.run_witness(self.write_rows(self.clean_rows()), directed)

    def test_rows_with_an_extra_key_or_a_bool_for_an_int_are_refused(self):
        forged = {
            'extra key': dict(make_row(3), note='x'),
            'bool trigger': dict(make_row(3), triggers=dict(make_row(3)['triggers'], knock_off_then_trick=True)),
            'bool game_id': dict(make_row(3), game_id=True),
            'bool ordinary_turns': dict(make_row(3), ordinary_turns=True),
            'float digest_steps': dict(make_row(3), digest_steps=49.0),
            'int observed flag': dict(make_row(3), firings=[dict(make_row(3)['firings'][0], observed=1)]),
        }
        patterns = {'extra key': 'not the registered row keys', 'bool trigger': 'triggers must map',
                    'bool game_id': 'not an int inside the registered roster',
                    'bool ordinary_turns': 'ordinary_turns must be a non-negative int',
                    'float digest_steps': 'digest_steps must be a non-negative int',
                    'int observed flag': 'inexact type'}
        for name, row in forged.items():
            with self.subTest(forged=name):
                rows = self.clean_rows()
                rows[3] = row
                with self.assertRaisesRegex(witness.WitnessRefused, patterns[name]):
                    self.run_witness(self.write_rows(rows), clean_directed())
        rows = self.clean_rows()
        path = self.write_rows(rows)
        path.write_text(path.read_text().replace('"status": "MATCHED_TERMINAL",', '"status": "MATCHED_TERMINAL", '
                                                 '"status": "MATCHED_TERMINAL",', 1))
        with self.assertRaisesRegex(witness.WitnessRefused, 'duplicate key'):
            self.run_witness(path, clean_directed())

    def test_inconsistent_rows_are_refused(self):
        bad = {
            'firings short of triggers': (dict(make_row(2), triggers=dict(make_row(2)['triggers'], equal_speed_switch_in=3)),
                                          'do not account for the triggers'),
            'orders short of ties': (dict(make_row(2), order_counts=dict(make_row(2)['order_counts'], p2_first=0)),
                                     r'p1_first \+ p2_first'),
            'drag beyond its order': (make_row(2, drag=(0, 2)), 'drag ties exceed'),
            'matched with a divergence': (make_row(2, diffs=[dict(field='0:0:hp')]), 'matched row records a divergence'),
            'observed without a field': (dict(make_row(2), firings=[dict(make_row(2)['firings'][0], observed=True, fields=[])]),
                                         'observed must mean'),
        }
        for name, (row, pattern) in bad.items():
            with self.subTest(case=name):
                rows = self.clean_rows()
                rows[2] = row
                with self.assertRaisesRegex(witness.WitnessRefused, pattern):
                    self.run_witness(self.write_rows(rows), clean_directed())

    def test_unobserved_firings_do_not_count_toward_the_floor(self):
        directed = clean_directed()
        directed = directed_totals([r for r in directed['case_records'] if r['cause'] != 'knock_off_then_trick'])
        rows = [make_row(g, extra={'knock_off_then_trick': 3}) for g in range(GAMES)]
        observed = self.run_witness(self.write_rows(rows), directed)
        self.assertIs(observed['mechanics_ok'], True, observed['failures'])
        rows = [make_row(g, extra={'knock_off_then_trick': 3})
                if g % 2 else dict(make_row(g, extra={'knock_off_then_trick': 3}),
                                   firings=[make_row(g)['firings'][0],
                                            dict(cause='knock_off_then_trick', step=5, count=3, observed=False, fields=[])])
                for g in range(GAMES)]
        verdict = self.run_witness(self.write_rows(rows), directed)
        self.assertEqual(verdict['evidence']['causes']['knock_off_then_trick']['random_triggers'], 24)
        self.assertEqual(verdict['evidence']['causes']['knock_off_then_trick']['random_observed_firings'], 12)
        self.assertIs(verdict['mechanics_ok'], False)
        self.assertIn("cause 'knock_off_then_trick' has only 12 qualifying hits (minimum 20)", verdict['failures'])

    def test_both_tie_orders_must_be_observed(self):
        directed = directed_totals([r for r in clean_directed()['case_records'] if r['cause'] != 'equal_speed_switch_in']
                                   + [make_case('pin_eqspeed', i, cause='equal_speed_switch_in', orders=(1, 0))
                                      for i in range(8)])
        rows = [make_row(g, ties=(3, 0)) for g in range(GAMES)]
        verdict = self.run_witness(self.write_rows(rows), directed)
        self.assertIs(verdict['mechanics_ok'], False)
        self.assertIn('equal-Speed order p2_first never observed', verdict['failures'])
        self.assertIn('equal-Speed order ordinary_p2_first never observed', verdict['failures'])
        # Ties whose firing the comparator never observed do not count as observed orders either.
        rows = [make_row(g, ties=(2, 1), observed=(g != 0)) for g in range(GAMES)]
        verdict = self.run_witness(self.write_rows(rows), directed)
        self.assertEqual(verdict['evidence']['random_order_counts']['p2_first'], GAMES)
        self.assertEqual(verdict['evidence']['random_observed_order_counts']['p2_first'], GAMES - 1)
        # Drag ties are recomputed by order and an ordinary order made only of drag ties is not observed.
        rows = [make_row(g, ties=(1, 1), drag=(0, 1)) for g in range(GAMES)]
        verdict = self.run_witness(self.write_rows(rows), directed)
        ties = verdict['evidence']['equal_speed_ties']
        self.assertEqual((ties['drag_p1_first'], ties['drag_p2_first']), (0, GAMES))
        self.assertEqual(ties['ordinary_p2_first'], 0)
        self.assertIn('equal-Speed order ordinary_p2_first never observed', verdict['failures'])

    def test_drag_ties_required_in_both_orders(self):
        base = [r for r in clean_directed()['case_records'] if r['scenario'] != 'pin_drag']
        rows = self.clean_rows()
        verdict = self.run_witness(self.write_rows(rows), directed_totals(base))
        self.assertIs(verdict['mechanics_ok'], False)
        self.assertIn('equal-Speed order drag_p1_first never observed', verdict['failures'])
        self.assertIn('equal-Speed order drag_p2_first never observed', verdict['failures'])
        # A random drag tie the comparator observed supplies its order; an unobserved one does not.
        rows[0] = make_row(0, drag=(1, 0))
        rows[1] = make_row(1, drag=(0, 1), observed=False)
        verdict = self.run_witness(self.write_rows(rows), directed_totals(base))
        self.assertNotIn('equal-Speed order drag_p1_first never observed', verdict['failures'])
        self.assertEqual(verdict['failures'], ['equal-Speed order drag_p2_first never observed'])
        self.assertEqual(verdict['evidence']['random_order_counts']['drag_p2_first'], 1)
        # A directed drag-tie case supplies the missing order the same way a directed case supplies a hit.
        drag2 = make_case('pin_drag', 1, cause='equal_speed_switch_in', orders=(0, 1), drag=(0, 1))
        verdict = self.run_witness(self.write_rows(rows), directed_totals(base + [drag2]))
        self.assertIs(verdict['mechanics_ok'], True, verdict['failures'])
        self.assertEqual(verdict['evidence']['equal_speed_ties']['drag_p2_first'], 1)
        # A drag-tie case that ended in a harness error supplies nothing.
        verdict = self.run_witness(self.write_rows(rows), directed_totals(base + [dict(drag2, status='UNRESOLVED')]))
        self.assertIn('equal-Speed order drag_p2_first never observed', verdict['failures'])
        # A case record whose drag ties exceed its order refuses.
        with self.assertRaisesRegex(witness.WitnessRefused, 'drag ties exceed'):
            self.run_witness(self.write_rows(rows), directed_totals(base + [dict(drag2, orders=dict(
                drag2['orders'], p2_first=0))]))

    def test_a_directed_only_cause_needs_twenty_observed_directed_cases(self):
        self.assertEqual(witness.floor_rule('truant_two_state'), 'directed_only')
        self.assertEqual(witness.floor_rule('knock_off_then_trick'), 'observed')
        with patch.object(gate, 'CONSEQUENTIAL_FIELDS', dict(gate.CONSEQUENTIAL_FIELDS, unnamed_cause=())):
            with self.assertRaisesRegex(witness.WitnessRefused, 'no named floor rule'):
                witness.floor_rule('unnamed_cause')
        registered = gate.CAUSE_IDS if 'truant_two_state' in gate.CAUSE_IDS else gate.CAUSE_IDS + ('truant_two_state',)
        with patch.object(gate, 'CAUSE_IDS', registered):
            rows = [make_row(g, extra={'truant_two_state': 5}) for g in range(GAMES)]
            path = self.write_rows(rows)
            base = [r for r in clean_directed()['case_records'] if r['cause'] != 'truant_two_state']
            nineteen = [make_case('pin_truant', i, cause='truant_two_state') for i in range(19)]
            verdict = self.run_witness(path, directed_totals(base + nineteen))
            truant = verdict['evidence']['causes']['truant_two_state']
            self.assertEqual((truant['floor_rule'], truant['random_triggers'], truant['random_observed_firings'],
                              truant['qualifying_hits']), ('directed_only', 5 * GAMES, 0, 19))
            self.assertIs(verdict['mechanics_ok'], False)
            self.assertEqual(len(verdict['failures']), 1, verdict['failures'])
            self.assertTrue(verdict['failures'][0].startswith(
                "cause 'truant_two_state' has only 19 observed directed cases (minimum 20;"), verdict['failures'])
            twenty = nineteen + [make_case('pin_truant', 19, cause='truant_two_state')]
            verdict = self.run_witness(path, directed_totals(base + twenty))
            self.assertIs(verdict['mechanics_ok'], True, verdict['failures'])

    def test_mode_and_caps_are_registered_and_bound(self):
        path = self.write_rows(self.clean_rows())
        for key, value in (('request_cap', 600), ('full_state', False), ('turn_cap', 100)):
            with self.subTest(key=key):
                verdict = self.run_witness(path, clean_directed(), settings={key: value})
                self.assertIs(verdict['mechanics_ok'], False)
                self.assertIn(f'{key}={value!r} is not the registered {witness.REGISTERED_SETTINGS[key]!r}',
                              verdict['failures'])
                self.assertEqual(verdict['settings'][key], value)
        rows = self.clean_rows()
        rows[1] = dict(make_row(1), request_steps=1001)
        with self.assertRaisesRegex(witness.WitnessRefused, 'exceed the request cap'):
            self.run_witness(self.write_rows(rows), clean_directed())
        rows = self.clean_rows()
        rows[1] = make_row(1, status='MATCHED_THROUGH_TURN150')
        with self.assertRaisesRegex(witness.WitnessRefused, 'contradicts the turn cap 200'):
            self.run_witness(self.write_rows(rows), clean_directed())
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate random_play.request_cap disagrees'):
            self.run_witness(self.write_rows(self.clean_rows()), clean_directed(),
                             stored=dict(random_play=dict(random_summary(self.clean_rows()), request_cap=600)))

    def test_corrected_initial_failure_rows_are_structurally_valid_and_fail_empty_waiver(self):
        # Both initial failure branches (UNRESOLVED_INITIAL_CHANCE and INITIAL_CONTRACT_MISMATCH)
        # carry request_steps=0, digest_steps=1, mismatch_step=None, and their respective evidence;
        # the untouched witness reader accepts them structurally AND the empty-waiver verdict fails.
        base_init_row = dict(
            make_row(0),
            ordinary_turns=0,
            request_steps=0,
            digest_steps=1,
            mismatch_step=None,
            attributed_cause=None,
            triggers=gate.empty_trigger_counts(),
            order_counts=dict(gate.empty_order_counts(), drag_p1_first=0, drag_p2_first=0),
            firings=[],
        )
        for label, patch_fields in (
            (
                'UNRESOLVED_INITIAL_CHANCE',
                dict(status='UNRESOLVED_INITIAL_CHANCE', first_divergence=None, unresolved_roles=['None']),
            ),
            (
                'INITIAL_CONTRACT_MISMATCH',
                dict(
                    status='INITIAL_CONTRACT_MISMATCH',
                    first_divergence=[dict(field='0:0:hp', showdown=99, gpu=100)],
                    unresolved_roles=[],
                ),
            ),
        ):
            with self.subTest(status=label):
                rows = self.clean_rows()
                rows[0] = dict(base_init_row, **patch_fields)
                path = self.write_rows(rows)
                verdict = self.run_witness(path, clean_directed())
                self.assertIs(verdict['mechanics_ok'], False)
                self.assertTrue(verdict['failures'])
                # Untouched reader still refuses a malformed initial row missing request_steps.
                bad_rows = self.clean_rows()
                bad_rows[0] = dict(rows[0], request_steps=None)
                with self.assertRaisesRegex(witness.WitnessRefused, 'request_steps must be a non-negative int'):
                    self.run_witness(self.write_rows(bad_rows), clean_directed())

    def test_provenance_is_read_from_the_checkouts_and_files(self):
        path = self.write_rows(self.clean_rows())
        other = 'f76228a1' + '0' * 32
        (self.showdown / '.git/HEAD').write_text(other + '\n')
        verdict = self.run_witness(path, clean_directed())
        self.assertEqual(verdict['bindings']['showdown_commit'], other)
        self.assertIs(verdict['mechanics_ok'], False)
        self.assertIn(f'simulator revision {other} is not the registered {pgr.SHOWDOWN_REVISION}', verdict['failures'])
        self.assertTrue(any("exemption for 'grudge_recoil_ko' not admitted" in f for f in verdict['failures']))
        (self.showdown / '.git/HEAD').unlink()
        verdict = self.run_witness(path, clean_directed())
        self.assertIsNone(verdict['bindings']['showdown_commit'])
        self.assertIn('simulator revision could not be read from its checkout', verdict['failures'])
        (self.showdown / '.git/HEAD').write_text(pgr.SHOWDOWN_REVISION + '\n')
        (self.source / '.git/HEAD').unlink()
        verdict = self.run_witness(path, clean_directed())
        self.assertIsNone(verdict['bindings']['source_commit'])
        self.assertIn('source commit could not be read from a checkout or a matching source archive', verdict['failures'])

    def test_caller_named_commits_and_digests_are_checked_against_independent_sources(self):
        rows = self.clean_rows()
        path = self.write_rows(rows)
        receipt = dict(schema=pgr.SCHEMA, source_commit=SOURCE_HEAD, showdown_commit='f76228a1' + '0' * 32)
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate receipt.showdown_commit disagrees'):
            self.run_witness(path, clean_directed(), stored=dict(receipt=receipt))
        receipt = dict(schema=pgr.SCHEMA, source_commit='c' * 40)
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate receipt.source_commit disagrees'):
            self.run_witness(path, clean_directed(), stored=dict(receipt=receipt))
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate random_play.pool_sha256 disagrees'):
            self.run_witness(path, clean_directed(), stored=dict(random_play=dict(random_summary(rows), pool_sha256='d' * 64)))
        with self.assertRaisesRegex(witness.WitnessRefused, 'stored aggregate directed.pool_sha256 disagrees'):
            self.run_witness(path, dict(clean_directed(), pool_sha256='d' * 64))
        np.savez(self.pool, seeds=np.arange(RANGE[0] + 2, RANGE[1] + 2, dtype=np.int64))
        with self.assertRaisesRegex(witness.WitnessRefused, 'not the registered'):
            self.run_witness(path, clean_directed())

    def test_a_verdict_document_is_re_derived_by_its_reader(self):
        rows = self.clean_rows()
        path = self.write_rows(rows)
        directed = clean_directed()
        diag = self.run_witness(path, directed)
        reader = dict(rows_path=path, pool_path=self.pool, showdown_root=self.showdown, first_game=0, games=GAMES,
                      registered_range=list(RANGE), directed=directed, settings=dict(witness.REGISTERED_SETTINGS))
        for name, forged in (('mechanics_ok', dict(diag, mechanics_ok=False)),
                             ('qualifying', dict(diag, qualifying=True)),
                             ('rows digest', dict(diag, bindings=dict(diag['bindings'], rows_sha256='e' * 64))),
                             ('source commit', dict(diag, bindings=dict(diag['bindings'], source_commit='c' * 40)))):
            with self.subTest(forged=name):
                with self.assertRaises(witness.WitnessRefused):
                    witness.check_mechanics_diagnostic(forged, **reader)
        rows[0] = make_row(0, ties=(2, 0))
        self.write_rows(rows)
        with self.assertRaisesRegex(witness.WitnessRefused, 'differs from the result its evidence gives'):
            witness.check_mechanics_diagnostic(diag, **reader)

    def test_source_commit_from_an_archive_checked_against_the_tree(self):
        (self.source / '.git/HEAD').unlink()
        body = b'print(1)\n'
        files = {'gpu_engine/x.py': hashlib.sha256(body).hexdigest()}

        def archive(content, commit='a' * 40):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w:gz', format=tarfile.PAX_FORMAT,
                              pax_headers={'comment': commit}) as tf:
                info = tarfile.TarInfo('gpu_engine/x.py')
                info.size = len(content)
                tf.addfile(info, io.BytesIO(content))
            path = self.tmp / 'src.tgz'
            path.write_bytes(buf.getvalue())
            return path

        rows = self.write_rows(self.clean_rows())
        with patch.object(witness.PG, 'source_file_hashes', return_value=files):
            verdict = self.run_witness(rows, clean_directed(), source_archive=archive(body))
            self.assertEqual(verdict['bindings']['source_commit'], 'a' * 40)
            self.assertEqual(verdict['bindings']['source_basis'], 'archive')
            self.assertIs(verdict['mechanics_ok'], True, verdict['failures'])
            with self.assertRaisesRegex(witness.WitnessRefused, 'source archive differs from the tree'):
                self.run_witness(rows, clean_directed(), source_archive=archive(b'print(2)\n'))
            with self.assertRaisesRegex(witness.WitnessRefused, 'records no commit'):
                self.run_witness(rows, clean_directed(), source_archive=archive(body, commit='not a commit'))

    def test_checkout_head_is_read_through_refs_and_linked_worktrees(self):
        repo = self.tmp / 'repo'
        (repo / '.git/refs/heads').mkdir(parents=True)
        (repo / '.git/HEAD').write_text('ref: refs/heads/main\n')
        (repo / '.git/refs/heads/main').write_text('1' * 40 + '\n')
        self.assertEqual(witness.read_checkout_head(repo), '1' * 40)
        (repo / '.git/refs/heads/main').unlink()
        (repo / '.git/packed-refs').write_text('# pack-refs\n' + '2' * 40 + ' refs/heads/main\n')
        self.assertEqual(witness.read_checkout_head(repo), '2' * 40)
        wt = self.tmp / 'wt'
        (repo / '.git/worktrees/wt').mkdir(parents=True)
        (repo / '.git/worktrees/wt/HEAD').write_text('ref: refs/heads/main\n')
        (repo / '.git/worktrees/wt/commondir').write_text('../..\n')
        wt.mkdir()
        (wt / '.git').write_text(f'gitdir: {repo / ".git/worktrees/wt"}\n')
        self.assertEqual(witness.read_checkout_head(wt), '2' * 40)
        self.assertIsNone(witness.read_checkout_head(self.tmp / 'nowhere'))

    def test_waived_and_unnamed_divergences(self):
        rows = self.clean_rows()
        rows[4] = make_row(4, status='STATE_MISMATCH', cause='sleep_skipped_time_switch_out',
                           diffs=[dict(field='0:5:status_counter', showdown=2, gpu=1)], step=47,
                           extra={'sleep_skipped_time_switch_out': 1})
        path = self.write_rows(rows)
        verdict = self.run_witness(path, clean_directed(), stored=dict(random_play=random_summary(rows)))
        self.assertIs(verdict['mechanics_ok'], False)
        self.assertIn('unnamed random-play mismatch: pair=4 step=47 field=0:5:status_counter', verdict['failures'])
        declared = self.tmp / 'declared.json'
        declared.write_text(json.dumps(dict(schema=pgr.DECLARED_MISMATCHES_SCHEMA, directed_mismatches=[],
                                            random_mismatches=[dict(pair=4, step=47, field='0:5:status_counter',
                                                                    reason='known', optional=False, optional_reason='')])))
        verdict = self.run_witness(path, clean_directed(), declared_mismatches_file=declared)
        self.assertIs(verdict['mechanics_ok'], True, verdict['failures'])
        self.assertEqual(verdict['evidence']['waived_random_observations'], 1)
        self.assertEqual(verdict['bindings']['declared_mismatches_sha256'], gate.sha256_file(declared))
        # A diverging directed case needs its divergence record, and a divergence record its case.
        directed = clean_directed()
        directed['case_records'][0]['status'] = 'MISMATCH'
        directed = directed_totals(directed['case_records'])
        with self.assertRaisesRegex(witness.WitnessRefused, 'without divergence records'):
            self.run_witness(path, directed, declared_mismatches_file=declared)
        div = dict(scenario='pin_nowhere', case='k=0', seed=[1, 2, 3, 0], check='knock_off_then_trick', step=1,
                   field='0:0:item')
        with self.assertRaisesRegex(witness.WitnessRefused, 'no diverging case record'):
            self.run_witness(path, directed_totals(clean_directed()['case_records'], [div]),
                             declared_mismatches_file=declared)

    def test_complete_pool_seed_vector_is_validated(self):
        rows_path = self.write_rows(self.clean_rows())
        directed = clean_directed()
        lo, hi = RANGE
        # Matching endpoints [lo, hi-1] with a corrupted interior seed refuses by name.
        corrupt = np.arange(lo, hi, dtype=np.int64)
        corrupt[5] = corrupt[5] + 1
        np.savez(self.pool, seeds=corrupt)
        with self.assertRaises(witness.InvalidPoolSeeds):
            self.run_witness(rows_path, directed)
        # Matching endpoints with wrong length refuses by name.
        np.savez(self.pool, seeds=np.array([lo, hi - 1], dtype=np.int64))
        with self.assertRaises(witness.InvalidPoolSeeds):
            self.run_witness(rows_path, directed)
        # Duplicated interior seed refuses by name.
        dup = np.arange(lo, hi, dtype=np.int64)
        dup[4] = dup[3]
        np.savez(self.pool, seeds=dup)
        with self.assertRaises(witness.InvalidPoolSeeds):
            self.run_witness(rows_path, directed)
        # Float dtype, 2-D array, and empty array all refuse by name.
        for bad_seeds in (np.arange(lo, hi, dtype=np.float64), np.arange(lo, hi, dtype=np.int64).reshape(-1, 2),
                          np.array([], dtype=np.int64)):
            np.savez(self.pool, seeds=bad_seeds)
            with self.assertRaises(witness.InvalidPoolSeeds):
                self.run_witness(rows_path, directed)

    def test_fail_open_observations_and_closed_status_sets_are_refused(self):
        directed = clean_directed()
        # 1. Observed firing outside compared steps (including zero digest_steps and step 999) refuses by name.
        row_zero_digest = dict(make_row(0), digest_steps=0, request_steps=0,
                               firings=[dict(cause='equal_speed_switch_in', step=999, count=2,
                                             observed=True, fields=['active_party_indices'])])
        rows = self.clean_rows()
        rows[0] = row_zero_digest
        with self.assertRaises(witness.InvalidObservation):
            self.run_witness(self.write_rows(rows), directed)

        # Boundary: digest_steps=10 compares steps [-1..8]; step=9 is outside, step=8 is inside.
        row_step9 = dict(make_row(0), request_steps=9, digest_steps=10,
                         firings=[dict(cause='equal_speed_switch_in', step=9, count=2,
                                       observed=True, fields=['active_party_indices'])])
        rows = self.clean_rows()
        rows[0] = row_step9
        with self.assertRaises(witness.InvalidObservation):
            self.run_witness(self.write_rows(rows), directed)
        rows[0] = dict(row_step9, firings=[dict(row_step9['firings'][0], step=8)])
        self.assertIs(self.run_witness(self.write_rows(rows), directed)['mechanics_ok'], True)

        # 2. Completion invariants on random-play rows.
        bad_rows = {
            'unknown status SKIPPED': dict(make_row(1), status='SKIPPED'),
            'matched with 0 request steps': dict(make_row(1), request_steps=0, digest_steps=1, firings=[],
                                                 triggers=gate.empty_trigger_counts(),
                                                 order_counts=dict(gate.empty_order_counts(), drag_p1_first=0, drag_p2_first=0)),
            'matched with mismatched digest_steps': dict(make_row(1), request_steps=48, digest_steps=20),
            'matched with unresolved_roles': dict(make_row(1), unresolved_roles=['hit']),
            'MATCHED_THROUGH_TURN200 with ordinary_turns=40': make_row(1, status='MATCHED_THROUGH_TURN200'),
            'REQUEST_CAP below request_cap': dict(make_row(1, status='REQUEST_CAP'), request_steps=48, digest_steps=49),
            'STATE_MISMATCH without first_divergence': make_row(1, status='STATE_MISMATCH', diffs=[], step=47),
            'STATE_MISMATCH with wrong mismatch_step': make_row(
                1, status='STATE_MISMATCH', diffs=[dict(field='0:0:hp')], step=48),
        }
        for name, bad_row in bad_rows.items():
            with self.subTest(bad_row=name):
                rows = self.clean_rows()
                rows[1] = bad_row
                with self.assertRaises(witness.InvalidObservation):
                    self.run_witness(self.write_rows(rows), directed)

        # 3. Directed record with status SKIPPED and positive detector count refuses by name (closed status set).
        rows_path = self.write_rows(self.clean_rows())
        skipped_dir = clean_directed()
        skipped_dir['case_records'][0]['status'] = 'SKIPPED'
        skipped_dir = directed_totals(skipped_dir['case_records'])
        with self.assertRaises(witness.InvalidObservation):
            self.run_witness(rows_path, skipped_dir)

        # Directed record with neither cause nor check group refuses by name.
        orphan_dir = clean_directed()
        orphan_dir['case_records'].append(make_case('pin_orphan', 0, cause=None, check=None))
        with self.assertRaises(witness.InvalidObservation):
            self.run_witness(rows_path, directed_totals(orphan_dir['case_records']))

        # 4. Closed receipt refuses unknown status SKIPPED and enforces REGISTERED_CONSTRUCTOR_RANGE when omitted.
        clean_causes = {c: dict(random_triggers=0, directed_triggers=(0 if c == 'grudge_recoil_ko' else 24),
                                mismatches=0) for c in pgr.CAUSE_IDS}
        unreach = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        with self.assertRaises(pgr.Refused):
            pgr.make_receipt(
                source_commit='a' * 40, source_sha256='b' * 64, showdown_commit=pgr.SHOWDOWN_REVISION,
                pool_sha256='c' * 64, format_id=gate.SLEEP_CLAUSE_FORMAT, first_game=0, games=200,
                constructor_range=list(pgr.REGISTERED_CONSTRUCTOR_RANGE),
                status_counts={'MATCHED_TERMINAL': 199, 'SKIPPED': 1}, causes=clean_causes,
                equal_speed_order_counts={'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 0},
                first_divergences=[dict(pair=0, step=1, field='SKIPPED', cause=None)],
                unreachable_causes=unreach)
        # Sweep (i): omitting registered_range in make_receipt must enforce REGISTERED_CONSTRUCTOR_RANGE, not echo cr.
        with self.assertRaises(pgr.Refused):
            pgr.make_receipt(
                source_commit='a' * 40, source_sha256='b' * 64, showdown_commit=pgr.SHOWDOWN_REVISION,
                pool_sha256='c' * 64, format_id=gate.SLEEP_CLAUSE_FORMAT, first_game=0, games=200,
                constructor_range=[3508000000, 3508020000],
                status_counts={'MATCHED_TERMINAL': 200}, causes=clean_causes,
                equal_speed_order_counts={'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 0},
                first_divergences=[], unreachable_causes=unreach)


class DirectedCaseRecordTests(unittest.TestCase):
    """The directed runner leaves one case record per case, and its own totals are exactly what the records give."""

    def test_runner_totals_equal_the_totals_of_its_case_records(self):
        from gpu_engine import effect_probe as probe
        from tests.test_gpu_engine_pin_gate import _battle, _detector_step, _mon, _white_herb_case

        def eq_case(i, raw):
            b = _battle([_mon('Jolteon')], [_mon('Raikou')])
            step = _detector_step(1, b, b, [])
            step['coupled'] = [('entry_tie', 0, raw), ('run_switch_tie', 0, raw)]
            if i == 3:
                step['coupled'].append(('drag_entry_tie', 1, 1))
            return dict(case_id=f'k={i}', status='EXACT', initial_diffs=[], initial_detector=dict(battle=b, log=[]),
                        steps=[step], initial_audit=[])

        eq_cases = [eq_case(i, i % 2) for i in range(4)]
        eq_cases[0]['initial_audit'] = [dict(kind='COUPLED_INITIAL', role='initial_tie', raw=r)
                                        for r in (0, 0, 1, 1, 1, 1, 0, 0)]
        herb_cases = [_white_herb_case('dmg=0'), _white_herb_case('dmg=1', fires=False),
                      _white_herb_case('dmg=2', diffs=('1:0:hp',))]
        scenarios = [(Path('a.json'), dict(move='pin_eqspeed', pin_cause='equal_speed_switch_in', seed=[1, 2, 3, 5])),
                     (Path('b.json'), dict(move='pin_whiteherb', pin_cause='white_herb_intimidate', seed=[1, 2, 3, 4]))]
        results = {'pin_eqspeed': eq_cases, 'pin_whiteherb': herb_cases}
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=scenarios), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases',
                             side_effect=lambda sc: [dict(case_id=c['case_id']) for c in results[sc['move']]]), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario',
                             side_effect=lambda sc, *a, **k: dict(results=results[sc['move']], status_counts={})):
            out = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(len(out['case_records']), 7)
        def o(p1, p2, d2=0):
            return dict(gate.empty_order_counts(), p1_first=p1, p2_first=p2, phazing_drag_ties=d2,
                        drag_p1_first=0, drag_p2_first=d2)
        self.assertEqual([r['orders'] for r in out['case_records'][:4]], [o(2, 0), o(0, 2), o(1, 1), o(1, 2, 1)])
        self.assertEqual(out['case_records'][5]['status'], gate.DIRECTED_TRIGGER_NOT_OBSERVED)
        dirx = witness.aggregate_directed(out)
        self.assertEqual(dirx['triggers']['equal_speed_switch_in'], 9)
        self.assertEqual(dirx['observed_order_counts']['drag_p2_first'], 1)
        self.assertEqual(dirx['triggers']['white_herb_intimidate'], 2)
        self.assertEqual(dirx['triggers'], out['triggers'])
        self.assertEqual({k: dirx['order_counts'][k] for k in out['order_counts']}, out['order_counts'])
        self.assertEqual(dirx['harness_errors'], out['harness_errors'])
        witness.check_stored_directed(dict(out, pool_sha256='d' * 64), dirx, dict(pool_sha256='d' * 64))


class OneVerdictOutputTests(WitnessCase):
    """One verified verdict drives the JSON, the Markdown and the exit status of the gate's command."""

    def gate_verdict(self, rows, directed, *, pool_path=None, registered_range=None, diagnostic=False,
                     out_name='out', **random_extra):
        path = self.write_rows(rows)
        use_pool = self.pool if pool_path is None else pool_path
        use_range = RANGE if registered_range is None else list(registered_range)
        summary = dict(random_summary(rows), constructor_range=list(use_range), jsonl_path=str(path),
                       pool_sha256=gate.sha256_file(use_pool), **random_extra)
        out = self.tmp / out_name
        out.mkdir(exist_ok=True)
        status = gate.write_gate_verdict(
            out, random_play=summary, directed=directed, closed_receipt=None, pool_path=use_pool,
            showdown_root=self.showdown, registered_range=use_range,
            declared_mismatches_file=gate.DEFAULT_DECLARED_MISMATCHES_FILE, format_id=gate.SLEEP_CLAUSE_FORMAT,
            diagnostic=diagnostic)
        doc = json.loads((out / 'pin_gate_witnessed_verdict.json').read_text())
        md = (out / 'pin_gate_witnessed_verdict.md').read_text()
        return status, doc, md, out, path

    def test_undersized_cli_writer_refuses_and_diagnostic_never_exits_zero(self):
        status, doc, md, out, _ = self.gate_verdict(self.clean_rows(), clean_directed(), diagnostic=True)
        self.assertEqual((status, doc['schema'], doc['passed']), (1, witness.REFUSAL_SCHEMA, False))
        self.assertIn('- Verdict: **REFUSED**', md)
        self.assertIn('unregistered acceptance roster', doc['refused'])
        diag = json.loads((out / 'pin_gate_mechanics_diagnostic.json').read_text())
        diag_md = (out / 'pin_gate_mechanics_diagnostic.md').read_text()
        self.assertEqual(diag['schema'], witness.DIAGNOSTIC_SCHEMA)
        self.assertIs(diag['qualifying'], False)
        self.assertIs(diag['mechanics_ok'], True)
        self.assertNotIn('passed', diag)
        self.assertIn('NON-QUALIFYING DIAGNOSTIC', diag_md)
        self.assertNotIn('- Verdict: **PASS**', diag_md)
        # Only a witnessed document with SCHEMA and passed exactly true gives exit status 0.
        self.assertEqual(witness.exit_status(diag), 1)
        self.assertEqual(witness.exit_status(dict(schema=witness.REFUSAL_SCHEMA, passed=True)), 1)
        self.assertEqual(witness.exit_status(dict(doc, schema=witness.SCHEMA, passed=1)), 1)

    def test_full_40000_pair_witnessed_verdict_round_trip_and_waiver_pinning(self):
        # Pinned roster constants self-check against the registered 40,000-pair acceptance roster.
        self.assertEqual(witness.REGISTERED_FIRST_GAME, 0)
        self.assertEqual(witness.REGISTERED_GAMES, 40000)
        self.assertEqual(witness.REGISTERED_CONSTRUCTOR_RANGE, (3508020000, 3508220000))
        self.assertEqual(dict(witness.REGISTERED_LAYOUT),
                         dict(shards=10, per_shard=4000, chunk=125, chunks_per_shard=32))
        self.assertEqual(witness.REGISTERED_ROSTER_SHA256,
                         '484d29c69a35a8b9e1d8d360d49a532171f82dffd803ed3bda0c907541facf14')
        self.assertEqual(witness.addresses_sha256([p for p in range(40000) if p % 10 == 3]),
                         witness.REGISTERED_BRIDGE['addresses_sha256'])

        # Real 200,000-seed pool for [3508020000, 3508220000) and real 40,000-row JSONL file.
        reg_lo, reg_hi = witness.REGISTERED_CONSTRUCTOR_RANGE
        full_pool = self.tmp / 'pool_40k.npz'
        np.savez(full_pool, seeds=np.arange(reg_lo, reg_hi, dtype=np.uint32))
        n = witness.REGISTERED_GAMES
        base_triggers = {c: 0 for c in gate.CAUSE_IDS}
        eq_triggers = dict(base_triggers, equal_speed_switch_in=2)
        base_orders = dict(gate.empty_order_counts(), p1_first=0, p2_first=0, drag_p1_first=0, drag_p2_first=0)
        eq_orders = dict(gate.empty_order_counts(), p1_first=1, p2_first=1, drag_p1_first=0, drag_p2_first=0)
        eq_firings = [dict(cause='equal_speed_switch_in', step=2, count=2, observed=True,
                           fields=['active_party_indices'])]
        digest_hex = '0' * 64
        rows_path = self.tmp / 'rows_40k.jsonl'
        with rows_path.open('w', encoding='utf-8') as stream:
            for g in range(n):
                if g < 10:
                    row = dict(game_id=g, status='MATCHED_TERMINAL', ordinary_turns=20, request_steps=24,
                               attributed_cause=None, first_divergence=None, mismatch_step=None,
                               triggers=eq_triggers, order_counts=eq_orders, unresolved_roles=[],
                               comparison_digest=digest_hex, digest_steps=25, firings=eq_firings)
                else:
                    row = dict(game_id=g, status='MATCHED_TERMINAL', ordinary_turns=20, request_steps=24,
                               attributed_cause=None, first_divergence=None, mismatch_step=None,
                               triggers=base_triggers, order_counts=base_orders, unresolved_roles=[],
                               comparison_digest=digest_hex, digest_steps=25, firings=[])
                stream.write(json.dumps(row) + '\n')

        directed = clean_directed()
        full_summary = dict(
            first_game=0, games=n, status_counts={'MATCHED_TERMINAL': n}, matched=n, nonmatched=0,
            harness_errors=0, skips=0, triggers=dict(base_triggers, equal_speed_switch_in=20),
            order_counts={'p1_first': 10, 'p2_first': 10, 'phazing_drag_ties': 0},
            mismatches_by_cause=dict(base_triggers), unattributed_mismatches=0, first_divergences=[],
            constructor_range=[reg_lo, reg_hi], turn_cap=200, request_cap=1000, full_state=True,
            jsonl_path=str(rows_path), pool_sha256=gate.sha256_file(full_pool),
        )

        # Positive round trip: writer -> JSON, Markdown, exit status 0 -> independent reader agrees identically.
        out_pos = self.tmp / 'out_40k_pos'
        out_pos.mkdir()
        status = gate.write_gate_verdict(
            out_pos, random_play=full_summary, directed=directed, closed_receipt=None, pool_path=full_pool,
            showdown_root=self.showdown, registered_range=[reg_lo, reg_hi],
            declared_mismatches_file=gate.DEFAULT_DECLARED_MISMATCHES_FILE, format_id=gate.SLEEP_CLAUSE_FORMAT)
        doc_text = (out_pos / 'pin_gate_witnessed_verdict.json').read_text(encoding='utf-8')
        doc = json.loads(doc_text)
        md = (out_pos / 'pin_gate_witnessed_verdict.md').read_text(encoding='utf-8')
        self.assertEqual((status, doc['schema'], doc['passed']), (0, witness.SCHEMA, True))
        self.assertIn('- Verdict: **PASS**', md)
        self.assertEqual(witness.witness_outputs(doc), (doc_text, md, 0))
        self.assertEqual(doc['bindings']['roster_sha256'], witness.REGISTERED_ROSTER_SHA256)
        self.assertEqual(doc['bindings']['addresses_sha256'], witness.REGISTERED_ADDRESSES_SHA256)
        self.assertEqual(doc['bindings']['declared_mismatches_sha256'], witness.REGISTERED_DECLARED_MISMATCHES_SHA256)
        reread = witness.check_witnessed_verdict(
            doc, rows_path=rows_path, pool_path=full_pool, showdown_root=self.showdown, directed=directed,
            stored=dict(random_play=full_summary))
        self.assertEqual(reread, doc)

        # Negative reader checks: edited verdict fields refuse; caller-selected waiver file refuses by name.
        reader_kw = dict(rows_path=rows_path, pool_path=full_pool, showdown_root=self.showdown, directed=directed)
        for name, forged in (
            ('passed flipped', dict(doc, passed=False)),
            ('rows digest edited', dict(doc, bindings=dict(doc['bindings'], rows_sha256='e' * 64))),
            ('source commit edited', dict(doc, bindings=dict(doc['bindings'], source_commit='c' * 40))),
            ('settings edited', dict(doc, settings=dict(doc['settings'], request_cap=600))),
        ):
            with self.subTest(forged=name):
                with self.assertRaises(witness.WitnessRefused):
                    witness.check_witnessed_verdict(forged, **reader_kw)
        with self.assertRaises(witness.UnregisteredRoster):
            witness.check_witnessed_verdict(
                dict(doc, roster=dict(first_game=0, games=8, constructor_range=[reg_lo, reg_lo + 16])), **reader_kw)

        # Waiver file pinning: even an identical copy at another path refuses by name in both writer and reader.
        waiver_copy = self.tmp / 'copy_declared.json'
        waiver_copy.write_bytes(gate.DEFAULT_DECLARED_MISMATCHES_FILE.read_bytes())
        with self.assertRaises(witness.UnregisteredWaiverFile):
            witness.verify_witnessed_run(
                rows_path=rows_path, pool_path=full_pool, showdown_root=self.showdown,
                directed=directed, declared_mismatches_file=waiver_copy)
        with self.assertRaises(witness.UnregisteredWaiverFile):
            witness.check_witnessed_verdict(doc, declared_mismatches_file=waiver_copy, **reader_kw)
        with patch.object(witness, 'REGISTERED_DECLARED_MISMATCHES_SHA256', '0' * 64):
            with self.assertRaises(witness.UnregisteredWaiverFile):
                witness.verify_witnessed_run(
                    rows_path=rows_path, pool_path=full_pool, showdown_root=self.showdown, directed=directed)
            with self.assertRaises(witness.UnregisteredWaiverFile):
                witness.check_witnessed_verdict(doc, **reader_kw)

        # Negative round trip (FAIL): unregistered request_cap=600 -> JSON, Markdown, exit status 1 agree.
        out_fail = self.tmp / 'out_40k_fail'
        out_fail.mkdir()
        fail_summary = dict(full_summary, request_cap=600)
        status_fail = gate.write_gate_verdict(
            out_fail, random_play=fail_summary, directed=directed, closed_receipt=None, pool_path=full_pool,
            showdown_root=self.showdown, registered_range=[reg_lo, reg_hi],
            declared_mismatches_file=gate.DEFAULT_DECLARED_MISMATCHES_FILE, format_id=gate.SLEEP_CLAUSE_FORMAT)
        fail_text = (out_fail / 'pin_gate_witnessed_verdict.json').read_text(encoding='utf-8')
        fail_doc = json.loads(fail_text)
        fail_md = (out_fail / 'pin_gate_witnessed_verdict.md').read_text(encoding='utf-8')
        self.assertEqual((status_fail, fail_doc['schema'], fail_doc['passed']), (1, witness.SCHEMA, False))
        self.assertIn('- Verdict: **FAIL**', fail_md)
        self.assertNotIn('PASS', fail_md)
        self.assertEqual(witness.witness_outputs(fail_doc), (fail_text, fail_md, 1))
        # Qualifying reader never learns settings from the document: refuses the unregistered-settings document.
        with self.assertRaisesRegex(witness.WitnessRefused, 'not the registered'):
            witness.check_witnessed_verdict(fail_doc, **reader_kw)

        # Negative round trip (REFUSED): 39,999 rows (1 missing) -> REFUSAL_SCHEMA, Markdown, exit status 1 agree.
        short_rows = self.tmp / 'rows_39999.jsonl'
        lines = rows_path.read_bytes().splitlines(keepends=True)
        short_rows.write_bytes(b''.join(lines[:-1]))
        out_ref = self.tmp / 'out_40k_ref'
        out_ref.mkdir()
        status_ref = gate.write_gate_verdict(
            out_ref, random_play=dict(full_summary, jsonl_path=str(short_rows)), directed=directed,
            closed_receipt=None, pool_path=full_pool, showdown_root=self.showdown,
            registered_range=[reg_lo, reg_hi], declared_mismatches_file=gate.DEFAULT_DECLARED_MISMATCHES_FILE,
            format_id=gate.SLEEP_CLAUSE_FORMAT)
        ref_text = (out_ref / 'pin_gate_witnessed_verdict.json').read_text(encoding='utf-8')
        ref_doc = json.loads(ref_text)
        ref_md = (out_ref / 'pin_gate_witnessed_verdict.md').read_text(encoding='utf-8')
        self.assertEqual((status_ref, ref_doc['schema'], ref_doc['passed']), (1, witness.REFUSAL_SCHEMA, False))
        self.assertIn('- Verdict: **REFUSED**', ref_md)
        self.assertEqual(witness.witness_outputs(ref_doc), (ref_text, ref_md, 1))

    def test_the_detail_report_renders_no_pass(self):
        directed = clean_directed()
        rand = dict(random_summary(self.clean_rows()), workers=1, wall_seconds=1.0, role_counts={})
        detail = gate.build_receipt(
            source_commit='a' * 40, showdown_root='/data/showdown-december', showdown_commit=pgr.SHOWDOWN_REVISION,
            team_pool='pool.npz', team_pool_sha256='c' * 64, format_id=gate.SLEEP_CLAUSE_FORMAT,
            random_play=rand, directed_scenarios=dict(directed, scenario_count=1, wall_seconds=1.0, role_counts={}),
            grudge_census=None)
        self.assertNotIn('gate_pass', detail['summary'])
        md = gate.render_receipt_markdown(detail)
        self.assertNotIn('Gate pass', md)
        self.assertNotIn('PASS**', md)


if __name__ == '__main__':
    unittest.main()
