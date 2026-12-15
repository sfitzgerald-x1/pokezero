"""Nightly: the re-simulation source guard's checker pieces on synthetic battles (no simulator, no readers).

Covers the three outcomes (a reader mismatch never retries or reclassifies), the reach predicate's ordering, request
and payment guards, assignment binding, the real-slot reader bijection, the effective-request check, the population
accounting and the witness check.
"""
import unittest

from gpu_engine import a2_source_guard_run as R
from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM

ROW_OURS = {'variant_id': 'ours-1', 'display': 'Venomoth', 'species': 'venomoth', 'index': 0, 'level': 87,
            'ability': 'shielddust', 'item': 'leftovers', 'moves': ['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb']}
ROW_FOE = {'variant_id': 'foe-1', 'display': 'Suicune', 'species': 'suicune', 'index': 0, 'level': 74,
           'ability': 'pressure', 'item': 'leftovers', 'moves': ['calmmind', 'icebeam', 'substitute', 'surf']}
ROWS = {r['variant_id']: r for r in (ROW_OURS, ROW_FOE)}
MON = lambda side, name: {'side': side, 'member': 0, 'name': name}


def job(move='psychic'):
    return {'roles': {'OURS': {'side': 'p1', 'index': 0, 'variant_id': 'ours-1'},
                      'FOE': {'side': 'p2', 'index': 0, 'variant_id': 'foe-1'}},
            'bench': [], 'move': move, 'call': None, 'move_holder': 'OURS', 'setup': 0, 'attempt': 0}


def identity(row, name=None):
    return {'name': name or row['display'], 'species': row['display'], 'level': row['level'], 'ability': row['ability'],
            'item': row['item'], 'gender': 'N', 'moves': list(row['moves'])}


def battle(events, log, boundaries, choices=()):
    return {'sets': {'p1': [identity(ROW_OURS)], 'p2': [identity(ROW_FOE)]}, 'events': events, 'log': log,
            'boundaries': boundaries, 'choices': list(choices), 'errors': [], 'lines': [], 'raw_lines': [], 'seed': [1, 2, 3, 4],
            'tweaks': [],
            'trace': trace(events, log, boundaries)}


def trace(events, log, boundaries):
    """A synthetic ordered trace: each event or request sits after the log lines before its stated position ('at'),
    events before requests at a shared position (the order these synthetic battles intend)."""
    marks = sorted([(e['at'], 0, n, {'kind': 'event', 'event': n}) for n, e in enumerate(events)]
                   + [(b['at'], 1, n, {'kind': 'request', 'side': 'p1', 'boundary': n, 'wait': False}) for n, b in enumerate(boundaries)],
                   key=lambda m: m[:3])
    out, j = [], 0
    for at, _, _, entry in marks:
        while j < min(at, len(log)):
            out.append({'kind': 'line', 'at': j})
            j += 1
        out.append(dict(entry))
    out += [{'kind': 'line', 'at': k} for k in range(j, len(log))]
    return [dict(e, seq=n) for n, e in enumerate(out)]


def pay(at, ability='pressure', move='psychic', copied=False, seq=2, action=0, paid=1):
    """A base payment (event schema v2), in root action 0."""
    return {'k': 'pay', 'at': at, 'seq': seq, 'action': action, 'mon': MON('p1', 'Venomoth'), 'move': move,
            'amount': 1, 'paid': paid, 'slot': 1, 'base_slot': -1 if copied else 1, 'pp_before': 16, 'pp_after': 16 - paid,
            'base_before': 16, 'base_after': 16 if copied else 16 - paid, 'copied': copied,
            'foe': MON('p2', 'Suicune'), 'foe_ability': ability, 'surcharge_of': [], 'nominal_extra': 0}


def paid_against(at, ability='pressure', copied=False, paid=1):
    """One root action: the action, its run marker, the base payment and (against Pressure) its linked surcharge."""
    events = [{'k': 'action', 'at': at, 'seq': 0, 'aid': 0, 'kind': 'run', 'parent': None, 'root': 0, 'action': None,
               'mon': MON('p1', 'Venomoth'), 'move': 'psychic', 'source': None, 'slot': 1, 'pp_before': 16},
              dict(run_ev(at), seq=1, action=0),
              pay(at, ability=ability, copied=copied, paid=paid)]
    if ability == 'pressure':
        events.append({'k': 'pressure', 'at': at, 'seq': 3, 'action': 0, 'holder': MON('p2', 'Suicune'),
                       'holder_ability': 'pressure', 'user': MON('p1', 'Venomoth'), 'move': 'psychic', 'extra': 1,
                       'surcharge_seq': 4, 'charged_move': 'psychic', 'charged_slot': 1})
        events.append(dict(pay(at, ability=ability, copied=copied, seq=4), amount=1, pp_before=16 - paid,
                           pp_after=15 - paid, surcharge_of=[3], nominal_extra=1))
    return events


def run_ev(at, move='psychic'):
    return {'k': 'run', 'at': at, 'mon': MON('p1', 'Venomoth'), 'move': move}


SCRIPT = S.Script('T', 'T', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic', lambda r: [],
                  lambda r: [S.run('OURS'), S.pay('OURS', ctx='pressure'), S.NOREQ, S.faint('OURS'), S.req()],
                  ctx='pressure')
AFTER = {'at': 3, 'request': {}, 'truth': {}}   # the reconstruction request after the faint
FAINT = '|faint|p1a: Venomoth'


class ReachTests(unittest.TestCase):
    def test_reached_when_paid_against_pressure_then_faint_then_request(self):
        b = battle(paid_against(1), ['|turn|1', '|move|p1a: Venomoth|Psychic|p2a: Suicune', FAINT], [AFTER])
        self.assertTrue(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_no_reconstruction_request_after_the_payment_is_not_reached(self):
        b = battle(paid_against(1), ['|turn|1', '|x', FAINT], [])
        self.assertFalse(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_a_request_between_payment_and_faint_is_not_reached(self):
        b = battle(paid_against(1), ['|turn|1', '|x', FAINT], [{'at': 2, 'request': {}, 'truth': {}}, AFTER])
        verdict = S.reach(SCRIPT, job(), b, ROWS)
        self.assertFalse(verdict['reached'])
        self.assertIn('request before', verdict['step'])

    def test_the_effective_foe_ability_at_payment_decides_the_context(self):
        b = battle(paid_against(1, ability='innerfocus'), ['|turn|1', '|x', FAINT], [AFTER])
        self.assertFalse(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_a_missing_or_unlinked_surcharge_is_not_reached(self):
        events = paid_against(1)
        events[3]['surcharge_seq'] = None          # the DeductPP event has no linked deduction
        self.assertFalse(S.reach(SCRIPT, job(), battle(events, ['|turn|1', '|x', FAINT], [AFTER]), ROWS)['reached'])
        self.assertFalse(S.reach(SCRIPT, job(), battle(paid_against(1)[:3], ['|turn|1', '|x', FAINT], [AFTER]), ROWS)['reached'])

    def test_a_zero_payment_is_not_a_payment(self):
        b = battle(paid_against(1, paid=0), ['|turn|1', '|x', FAINT], [AFTER])
        self.assertFalse(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_a_copied_slot_payment_does_not_witness_a_real_one(self):
        b = battle(paid_against(1, copied=True), ['|turn|1', '|x', FAINT], [AFTER])
        self.assertFalse(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_a_simulator_error_is_never_reached(self):
        b = battle(paid_against(1), ['|turn|1', '|x', FAINT], [AFTER])
        b['errors'] = ['p1 step 0 refused move 9']
        self.assertFalse(S.reach(SCRIPT, job(), b, ROWS)['reached'])

    def test_no_payment_covers_the_whole_attempted_action_window(self):
        script = S.Script('U', 'U', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic', lambda r: [],
                          lambda r: [S.line(r'^\|-start\|{OURS}\|confusion'), S.nopay('OURS'),
                                     S.line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] confusion'), S.NOREQ, S.faint('OURS')])
        log = ['|turn|1', '|t', '|-start|p1a: Venomoth|confusion', '|t2', '|-damage|p1a: Venomoth|0 fnt|[from] confusion', FAINT]
        before_request = battle([pay(1)], log, [{'at': 1, 'request': {}, 'truth': {}}])   # an earlier action's payment
        self.assertTrue(S.reach(script, job(), before_request, ROWS)['reached'])
        in_window = battle([pay(2)], log, [{'at': 1, 'request': {}, 'truth': {}}])        # before the confusion line,
        self.assertFalse(S.reach(script, job(), in_window, ROWS)['reached'])               # but in the same window


class BindingTests(unittest.TestCase):
    def test_bound_when_sets_match_and_the_assigned_slot_was_chosen(self):
        b = battle([], [], [], choices=[{'step': 0, 'side': 'p1', 'mon': 'Venomoth', 'slot': 1, 'move': 'psychic', 'copied': False}])
        self.assertEqual(S.binding(job(), b, ROWS), [])

    def test_a_different_item_is_a_binding_problem(self):
        # The selected slot is bound positively by assignment_binding (tests/test_gpu_engine_a2_source_guard_c1.py).
        b = battle([], [], [], choices=[{'step': 0, 'side': 'p1', 'mon': 'Venomoth', 'slot': 2, 'move': 'psychic', 'copied': False}])
        b['sets']['p1'][0]['item'] = 'Choice Band'
        problems = S.binding(job(), b, ROWS)
        self.assertTrue(any('item' in p for p in problems))


class ReaderTests(unittest.TestCase):
    truth = {'p1': {'Venomoth': {'base': [['hiddenpowerfire', 24, 24], ['psychic', 15, 16], ['signalbeam', 24, 24],
                                          ['sludgebomb', 16, 16]]}}}

    def compare(self, labels, pps):
        b = {'boundaries': [{'line': 0, 'request': {}, 'truth': self.truth}], 'lines': ['x']}
        return R.compare_readers(job(), b, {'r': lambda lines, request, top: {'venomoth': (labels, pps)}}, lambda k: 0)

    def test_exact_roster_and_pp(self):
        c = self.compare(['Hidden Power Fire', 'Psychic', 'Signal Beam', 'Sludge Bomb'], (24, 15, 24, 16))
        self.assertEqual((c['roster'], c['mismatches']), ([], []))
        self.assertEqual(len(c['observed_values']), 4)
        self.assertEqual(c['observed_values'][0],
                         ((0, 'r', 'venomoth', 'hiddenpowerfire'), R.SlotValue('hiddenpowerfire', 24, True)))

    def test_observed_values_preserves_duplicates_and_invalid_pp(self):
        dup = self.compare(['psychic', 'psychic', 'signalbeam', 'sludgebomb'], (15, 15, 24, 16))
        self.assertEqual(len(dup['observed_values']), 4)
        self.assertEqual(sum(1 for k, _ in dup['observed_values'] if k[3] == 'psychic'), 2)
        inv = self.compare(['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'], None)
        self.assertTrue(all(v.pp is None and v.valid is False for _, v in inv['observed_values']))

    def test_untyped_hidden_power_is_rejected_as_roster_and_pp_mismatch(self):
        c = self.compare(['hiddenpower', 'psychic', 'signalbeam', 'sludgebomb'], (24, 15, 24, 16))
        self.assertEqual(c['roster'][0]['kind'], 'wrong')
        self.assertTrue(any(m['move'] == 'hiddenpower' and m['expected'] is None for m in c['mismatches']))

    def test_extra_reader_member_is_rejected(self):
        b = {'boundaries': [{'line': 0, 'request': {}, 'truth': self.truth}], 'lines': ['x']}
        good = (['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'], (24, 15, 24, 16))
        c = R.compare_readers(job(), b, {'r': lambda *a: {'venomoth': good, 'ghost': (['surf'], (24,))}}, lambda k: 0)
        self.assertEqual([r['kind'] for r in c['roster']], ['extra_member'])
        self.assertEqual(c['roster'][0]['member'], 'ghost')

    def test_malformed_pp_vector_lengths_and_types_are_reader_errors(self):
        for bad_pps in ((24, 15, 24), (24, 15, 24, 16, 1), (24, 15, True, 16), 'not-a-vector'):
            c = self.compare(['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'], bad_pps)
            self.assertEqual(c['errors'][0]['type'], 'MalformedPP')

    def test_wrong_hidden_power_type_is_a_roster_failure(self):
        c = self.compare(['hiddenpowerice', 'psychic', 'signalbeam', 'sludgebomb'], (24, 15, 24, 16))
        self.assertEqual(c['roster'][0]['kind'], 'wrong')

    def test_right_count_duplicated_label_is_a_roster_failure(self):
        c = self.compare(['psychic', 'psychic', 'signalbeam', 'sludgebomb'], (15, 15, 24, 16))
        self.assertEqual(c['roster'][0]['kind'], 'duplicate')

    def test_unknown_pp_is_an_invalid_mismatch(self):
        c = self.compare(['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'], None)
        self.assertEqual({m['kind'] for m in c['mismatches']}, {'invalid'})

    def test_a_raising_reader_is_a_reader_error(self):
        b = {'boundaries': [{'line': 0, 'request': {}, 'truth': self.truth}], 'lines': ['x']}
        c = R.compare_readers(job(), b, {'r': lambda *a: 1 / 0}, lambda k: 0)
        self.assertEqual(c['errors'][0]['type'], 'ZeroDivisionError')


class EffectiveRequestTests(unittest.TestCase):
    def test_request_disagreeing_with_effective_truth_is_reported(self):
        req = {'active': [{'moves': [{'id': 'transform', 'pp': 15}]}],
               'side': {'pokemon': [{'ident': 'p1: Ditto', 'active': True}]}}
        truth = {'p1': {'Ditto': {'current': [['transform', 5, 5, False]]}}}
        problems = R.effective_request_problems({'boundaries': [{'request': req, 'truth': truth}]})
        self.assertEqual(problems[0]['request'], [('transform', 15)])

    def test_missing_active_member_truth_pp_or_wrong_slot_count_refuses(self):
        truth4 = {'p1': {'Venomoth': {'current': [
            ['hiddenpowerfire', 24, 24, False], ['psychic', 16, 16, False],
            ['signalbeam', 24, 24, False], ['sludgebomb', 16, 16, False],
        ]}}}
        full_moves = [
            {'id': 'hiddenpower', 'pp': 24}, {'id': 'psychic', 'pp': 16},
            {'id': 'signalbeam', 'pp': 24}, {'id': 'sludgebomb', 'pp': 16},
        ]
        # Valid normal 4-slot request passes.
        ok_req = {'active': [{'moves': full_moves}], 'side': {'pokemon': [{'ident': 'p1: Venomoth', 'active': True}]}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': ok_req, 'truth': truth4}]}), [])

        # Missing active member refuses.
        no_active = {'active': [{'moves': full_moves}], 'side': {'pokemon': [{'ident': 'p1: Venomoth', 'active': False}]}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': no_active, 'truth': truth4}]})[0]['reason'],
                         'missing_active_member')

        # Missing effective truth refuses.
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': ok_req, 'truth': {'p1': {}}}]})[0]['reason'],
                         'missing_effective_truth')

        # Wrong slot count (3 moves for a 4-move mon) refuses.
        short_req = {'active': [{'moves': full_moves[:3]}], 'side': {'pokemon': [{'ident': 'p1: Venomoth', 'active': True}]}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': short_req, 'truth': truth4}]})[0]['reason'],
                         'slot_count_mismatch')

        # One omitted PP field on a normal request refuses.
        missing_pp = {'active': [{'moves': [dict(full_moves[0]), {'id': 'psychic'}, dict(full_moves[2]), dict(full_moves[3])]}],
                      'side': {'pokemon': [{'ident': 'p1: Venomoth', 'active': True}]}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': missing_pp, 'truth': truth4}]})[0]['reason'],
                         'missing_or_ineligible_pp')

    def test_ppless_requests_require_positive_eligibility(self):
        side = {'pokemon': [{'ident': 'p1: Ours', 'active': True}]}
        # Struggle is eligible only when every effective slot has 0 PP or is disabled.
        struggle_req = {'active': [{'moves': [{'id': 'struggle'}]}], 'side': side}
        all_empty = {'p1': {'Ours': {'current': [['surf', 0, 24, True], ['icebeam', 0, 16, True]]}}}
        still_usable = {'p1': {'Ours': {'current': [['surf', 10, 24, False], ['icebeam', 0, 16, True]]}}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': struggle_req, 'truth': all_empty}]}), [])
        self.assertTrue(R.effective_request_problems({'boundaries': [{'request': struggle_req, 'truth': still_usable}]}))

        # Recharge requires a recharge move in effective slots.
        recharge_req = {'active': [{'moves': [{'id': 'recharge'}]}], 'side': side}
        has_hb = {'p1': {'Ours': {'current': [['hyperbeam', 7, 8, False]]}}}
        no_hb = {'p1': {'Ours': {'current': [['surf', 24, 24, False]]}}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': recharge_req, 'truth': has_hb}]}), [])
        self.assertTrue(R.effective_request_problems({'boundaries': [{'request': recharge_req, 'truth': no_hb}]}))

        # Solar Beam continuation requires solarbeam in effective slots; arbitrary PP-less move refuses.
        solar_req = {'active': [{'moves': [{'id': 'solarbeam'}]}], 'side': side}
        has_solar = {'p1': {'Ours': {'current': [['solarbeam', 15, 16, False]]}}}
        self.assertEqual(R.effective_request_problems({'boundaries': [{'request': solar_req, 'truth': has_solar}]}), [])
        self.assertTrue(R.effective_request_problems({'boundaries': [{'request': solar_req, 'truth': no_hb}]}))
        bogus_req = {'active': [{'moves': [{'id': 'surf'}]}], 'side': side}
        self.assertTrue(R.effective_request_problems({'boundaries': [{'request': bogus_req, 'truth': no_hb}]}))


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.scripts = {'T': S.Script('T', 'T', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic', lambda r: [],
                                      SCRIPT.reach, ctx='pressure')}
        self.unit = R.UnitIdentity(R.ROLE_POPULATION, 'T', '-', ())

    def run_execute(self, simulate, on_reached=None):
        if on_reached is None:
            def on_reached(items):
                out = []
                for u, j, r in items:
                    obs = tuple(
                        ((0, reader, m['species'].casefold(), mv), R.SlotValue(move=mv, pp=99, valid=True))
                        for reader in R.READERS for m in j['p1'] for mv in m['moves']
                    )
                    out.append(R.ComparisonReceipt(
                        unit=u, job_sha256=R.job_digest(j), recording_sha256=SIM.result_digest(r),
                        attempts=j['attempt'] + 1, seed=tuple(r['seed']), observed=obs,
                        observed_sha256=R.canonical_values_digest(obs),
                    ))
                return out
        old = (S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT)
        rows = dict(ROWS)
        for i in range(10):
            rows[f'b{i}'] = dict(ROW_OURS, variant_id=f'b{i}', display=f'Bench{i}', species=f'bench{i}')
        S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT = tuple(f'b{i}' for i in range(5)), tuple(f'b{i}' for i in range(5, 10)), 'b9'
        try:
            return R.execute([self.unit], rows, {}, simulate, on_reached, scripts=self.scripts)
        finally:
            S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT = old

    def fake(self, reached):
        def simulate(jobs):
            out = []
            for j in jobs:
                self.calls.append(j['attempt'])
                truth_p1 = {
                    m['species']: {'base': [[mv, 16, 16] for mv in m['moves']],
                                   'current': [[mv, 16, 16, False] for mv in m['moves']]}
                    for m in j['p1']
                }
                b = battle(paid_against(1) if reached else [], ['|turn|1', '|x', FAINT],
                           [{'at': 3, 'line': 0, 'request': {}, 'truth': {'p1': truth_p1}}])
                b['sets'] = {side: [{'name': m['species'], 'species': m['species'], 'level': m['level'], 'ability': m['ability'],
                                     'item': m['item'], 'gender': 'N', 'moves': list(m['moves'])} for m in j[side]]
                             for side in ('p1', 'p2')}
                b['id'] = j['id']
                b['seed'] = list(j['seed'])
                out.append(b)
            return out
        return simulate

    def test_a_reader_mismatch_never_retries_or_reclassifies(self):
        outcomes = self.run_execute(self.fake(True))
        self.assertEqual(outcomes[self.unit]['outcome'], 'REACHED')
        self.assertEqual(self.calls, [0])
        self.assertGreater(outcomes[self.unit]['compare']['counts']['mismatches'], 0)

    def test_unreached_after_every_attempt_is_not_reached_and_never_excluded(self):
        outcomes = self.run_execute(self.fake(False))
        self.assertEqual(outcomes[self.unit]['outcome'], 'NOT_REACHED')
        self.assertEqual(len(self.calls), S.SETUPS * SIM.SEED_BUDGET)


class AccountingTests(unittest.TestCase):
    def test_population_missing_extra_duplicate(self):
        a, b = ('OURS', 'x', 'm'), ('OURS', 'y', 'm')
        out = R.population({'T': [(a,), (b,)]}, {'T': [(a,), (a,)]})
        self.assertEqual(set(out['refusals']), {'REFUSE_KEYSET_MISSING', 'REFUSE_KEYSET_DUPLICATE'})
        out = R.population({'T': [(a,)]}, {'T': [(a,), (b,)]})
        self.assertEqual(out['refusals'], ['REFUSE_KEYSET_EXTRA'])

    def test_witness_drift_and_unregistered(self):
        from gpu_engine import a2_source_census as C
        from gpu_engine import a2_source_guard as G
        outcomes = {0: {'outcome': 'REACHED', 'setup': 0, 'seed': [1], 'recording_sha256': 'a'}}
        self.assertEqual(R.witness_check(outcomes, [('T', ())], None)[0], ['REFUSE_WITNESS_UNREGISTERED'])
        registered = {
            'schema': R.WITNESS_SCHEMA,
            'mechanics_revision': G.MECHANICS_REVISION,
            'driver_sha256': SIM.DRIVER_SHA256,
            'node': {'version': C.NODE_VERSION, 'sha256': C.NODE_SHA256},
            'witnesses': {'T': {'setup': 0, 'seed': [1], 'recording_sha256': 'b'}},
        }
        self.assertEqual(R.witness_check(outcomes, [('T', ())], registered)[0], ['REFUSE_WITNESS_DRIFT'])
        registered['witnesses']['T']['recording_sha256'] = 'a'
        self.assertEqual(R.witness_check(outcomes, [('T', ())], registered)[0], [])

    def test_seeds_differ_in_every_word(self):
        a, b = SIM.seed(0), SIM.seed(1)
        self.assertEqual(len(a), 4)
        self.assertTrue(all(x != y for x, y in zip(a, b)))

    def test_canonical_labels(self):
        self.assertEqual(R.canonical_label('Return 102'), 'return')
        self.assertEqual(R.canonical_label('Hidden Power Fire'), 'hiddenpowerfire')


if __name__ == '__main__':
    unittest.main()


class GrudgeSourceTests(unittest.TestCase):
    """A Grudge source is registered absent: any row carrying Grudge (whatever its weight), or a random caller, reopens
    it by name (REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE)."""

    def census(self, **moves):
        return {'rows': [], 'tokens': {'moves': {m: {'rows': n} for m, n in moves.items()}, 'abilities': {}, 'items': {}}}

    def test_closed_without_a_carrier(self):
        from gpu_engine import a2_source_guard_branches as B
        self.assertEqual(B.ABSENT_EFFECTS['GRUDGE_SOURCE'](self.census(surf=10)), [])

    def test_a_grudge_row_or_a_random_caller_reopens_it_by_name(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from gpu_engine import a2_source_guard_branches as B
        from gpu_engine import a2_source_guard_diagnostic as D
        from gpu_engine import a2_source_guard_expected as E
        spec = E.load_branch_spec()
        empty_branches = SimpleNamespace(
            BRANCHES=(),
            BY_NAME={},
            required=lambda branch, c: False,
            fillers=lambda branch, c: [],
            template_name=B.template_name,
            row_id=B.row_id,
            absence_findings=B.absence_findings,
            absent_inventory=B.absent_inventory,
        )
        empty_expected = {'assignments': [], 'impossible': [], 'absent': [], 'absence_reopened': {}, 'refusals': []}
        for census in (self.census(grudge=1), self.census(metronome=1)):
            self.assertIn('GRUDGE_SOURCE', B.absence_findings(census))
            # Independent production obligation checker produces the refusal.
            ob = E.expected_obligations(census, None, spec)
            self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE', ob['refusals'])
            # Production v3 evaluator (a2_source_guard_run._evaluate) also produces the refusal from B.absence_findings.
            from tests import test_gpu_engine_a2_source_guard_mutations as M
            try:
                mech_root = M._mechanics_root()
            except M.Missing:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                code, doc = D.run_v3(
                    'sets-24c80eef', str(mech_root), Path(tmp),
                    census=census,
                    registration={'census_identity_sha256': None, 'absent': B.absent_inventory(census)},
                    branches=empty_branches, expected=empty_expected, scripts={},
                    witnesses={'witnesses': {}}, readers={}, maximum_pp=lambda k: 0,
                    simulate=lambda jobs: [],
                    adapter=lambda u, r, rd, mp, act: R.check_adapter_observations(set(), [], [], units_count=0, rows=[]),
                    prerequisites={'status': 'passed'}, workers=1,
                )
            self.assertEqual(code, 2)
            self.assertIn('REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE', doc['refusals'])

    def test_registered_absent_in_the_registration_and_the_declarative_spec(self):
        import json
        from pathlib import Path
        here = Path(__file__).resolve().parents[1] / 'gpu_engine'
        self.assertEqual(json.loads((here / 'a2_source_guard_registration.json').read_text())['absent']['GRUDGE_SOURCE'],
                         {'move_rows': 0})
        self.assertEqual(json.loads((here / 'a2_source_guard_branch_spec.json').read_text())['absent_effects']['GRUDGE_SOURCE'],
                         {'kind': 'direct_move', 'move': 'grudge'})


class AdapterLegTests(unittest.TestCase):
    """F9 and F10: adapter obligations, WAIT handling, trailing raw request refusal, and production checker paths."""

    @staticmethod
    def _req(wait=False):
        req = {'side': {'id': 'p1', 'pokemon': [{'ident': 'p1: Venomoth', 'active': True}]}}
        if wait:
            req['wait'] = True
        else:
            req['active'] = [{'moves': [{'id': 'psychic', 'pp': 16, 'maxpp': 16}]}]
        return req

    def _battle(self, requests, *, trailing_raw=False):
        import json
        raw_lines = ['|request|' + json.dumps(r) for r in requests]
        if trailing_raw:
            raw_lines.append('|request|' + json.dumps(self._req()))
        return {
            'sets': {'p1': [identity(ROW_OURS)], 'p2': [identity(ROW_FOE)]},
            'raw_lines': raw_lines,
            'lines': ['|turn|1'] * len(requests),
            'boundaries': [{'request': r, 'raw_line': i, 'line': i} for i, r in enumerate(requests)],
        }

    def test_trailing_raw_request_and_zero_decisions_refuse(self):
        act = lambda r: not r.get('wait')
        # Trailing raw |request| after final boundary refuses.
        _, errs, _ = R.adapter_obligations([('T', ())], {'T|-': self._battle([self._req()], trailing_raw=True)}, act)
        self.assertTrue(any('raw request indices' in e.get('adapter_error', '') for e in errs))

        # Representative with only WAIT (zero decisions) refuses.
        _, errs, _ = R.adapter_obligations([('T', ())], {'T|-': self._battle([self._req(wait=True)])}, act)
        self.assertTrue(any('zero actionable decision' in e.get('adapter_error', '') for e in errs))

        # Mixed decision + explicit WAIT boundary succeeds and counts WAIT explicitly.
        expected, errs, meta = R.adapter_obligations(
            [('T', ())], {'T|-': self._battle([self._req(), self._req(wait=True), self._req()])}, act,
        )
        self.assertEqual(errs, [])
        self.assertEqual(meta['wait_boundaries'], 1)
        self.assertEqual(meta['decisions']['T|-'], [0, 2])
        self.assertEqual(len(expected), 4)

        # Non-WAIT boundary skipped as non-decision refuses.
        _, errs, _ = R.adapter_obligations([('T', ())], {'T|-': self._battle([self._req()])}, lambda r: False)
        self.assertTrue(any('non-WAIT boundary' in e.get('adapter_error', '') for e in errs))

    def test_production_adapter_checker_catches_missing_extra_and_duplicate_keys(self):
        act = lambda r: not r.get('wait')
        expected, errs, meta = R.adapter_obligations(
            [('T', ())], {'T|-': self._battle([self._req(), self._req()])}, act,
        )
        self.assertEqual(errs, [])
        ordered = sorted(expected)

        # Clean pass.
        clean = R.check_adapter_observations(expected, ordered, [], units_count=1, rows=[])
        self.assertEqual(clean['refusals'], [])

        # Missing one boundary's observations -> REFUSE_ADAPTER_KEYSET_MISSING.
        omitted = [k for k in ordered if k[1] != 1]
        miss = R.check_adapter_observations(expected, omitted, [], units_count=1, rows=[])
        self.assertEqual(miss['refusals'], ['REFUSE_ADAPTER_KEYSET_MISSING'])
        self.assertTrue(all(k[1] == 1 for k in miss['missing']))

        # Extra key -> REFUSE_ADAPTER_KEYSET_EXTRA.
        extra = R.check_adapter_observations(expected, ordered + [('T|-', 9, 'wire', 'venomoth')], [], units_count=1, rows=[])
        self.assertEqual(extra['refusals'], ['REFUSE_ADAPTER_KEYSET_EXTRA'])

        # Duplicate key -> REFUSE_ADAPTER_KEYSET_DUPLICATE.
        dup = R.check_adapter_observations(expected, ordered + [ordered[0]], [], units_count=1, rows=[])
        self.assertEqual(dup['refusals'], ['REFUSE_ADAPTER_KEYSET_DUPLICATE'])

        # Same path through R.adapter_leg(..., observe_hook=...) with a fake adapter for missing/extra/duplicate.
        from types import SimpleNamespace
        from unittest import mock
        from tests.test_gpu_engine_a2_source_guard_refusals import _FakeAdapter
        catalog = SimpleNamespace(self_moves=SimpleNamespace(
            moves=SimpleNamespace(move_id=lambda name: 0),
            device=SimpleNamespace(max_pp=[56], category=[3]),
        ))
        results = {'T|-': self._battle([self._req(), self._req()])}
        readers = {'own_moves': lambda *a: {}, 'wire': lambda *a: {}}
        with mock.patch('pokezero.recorded_encoder_runner.JaxRecordedAdapter', _FakeAdapter):
            leg_miss = R.adapter_leg(
                [('T', ())], results, catalog, readers, lambda k: 0, act,
                observe_hook=lambda obs, rows: obs.__setitem__(slice(None), [k for k in obs if k[1] != 1]),
            )
            leg_extra = R.adapter_leg(
                [('T', ())], results, catalog, readers, lambda k: 0, act,
                observe_hook=lambda obs, rows: obs.append(('T|-', 9, 'wire', 'venomoth')),
            )
            leg_dup = R.adapter_leg(
                [('T', ())], results, catalog, readers, lambda k: 0, act,
                observe_hook=lambda obs, rows: obs.append(obs[0]),
            )
        self.assertEqual(leg_miss['refusals'], ['REFUSE_ADAPTER_KEYSET_MISSING'])
        self.assertEqual(leg_extra['refusals'], ['REFUSE_ADAPTER_KEYSET_EXTRA'])
        self.assertEqual(leg_dup['refusals'], ['REFUSE_ADAPTER_KEYSET_DUPLICATE'])

    def test_actionable_import_failure_refuses_without_fallback(self):
        import builtins
        import tempfile
        from pathlib import Path
        from unittest import mock
        from gpu_engine import a2_source_guard_diagnostic as D
        from tests import test_gpu_engine_a2_source_guard_mutations as M

        try:
            root = M._mechanics_root()
        except M.Missing as error:
            self.skipTest(f'no mechanics checkout: {error}')
        inputs = M.Inputs()
        names = M.BASELINE_BRANCHES
        reg = M._subset_registration(inputs.census, inputs.B)
        scripts = inputs.scripts_for(*names)
        sim = M._SimCache(root, workers=2)
        real_import = builtins.__import__

        def fail_actionable(name, *args, **kwargs):
            if name == 'pokezero.live_protocol_actor':
                raise ImportError('injected missing live_protocol_actor')
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, mock.patch('builtins.__import__', side_effect=fail_actionable):
            code, doc = D.run_v3(
                M.SET_SOURCE, str(root), Path(tmp),
                census=inputs.census, registration=reg,
                branches=M._subset_branches(inputs.B, names),
                expected=M._subset_expected(inputs, inputs.census, reg, names),
                scripts=scripts, witnesses=inputs.witnesses_for(*sorted(scripts)),
                readers=M.fixture_readers().head_readers(inputs.census, None),
                maximum_pp=inputs.maximum_pp, simulate=sim.simulate,
                prerequisites={'status': 'passed'}, workers=1,
            )
        self.assertEqual(code, 2)
        self.assertIn('REFUSE_ADAPTER_ERROR', doc['refusals'])
        self.assertIn('injected missing live_protocol_actor', str((doc.get('adapter_leg') or {}).get('error') or ''))
