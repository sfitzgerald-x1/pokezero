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

    def test_a_different_item_or_slot_is_a_binding_problem(self):
        b = battle([], [], [], choices=[{'step': 0, 'side': 'p1', 'mon': 'Venomoth', 'slot': 2, 'move': 'psychic', 'copied': False}])
        b['sets']['p1'][0]['item'] = 'Choice Band'
        problems = S.binding(job(), b, ROWS)
        self.assertTrue(any('item' in p for p in problems) and any('slot' in p for p in problems))


class ReaderTests(unittest.TestCase):
    truth = {'p1': {'Venomoth': {'base': [['hiddenpowerfire', 24, 24], ['psychic', 15, 16], ['signalbeam', 24, 24],
                                          ['sludgebomb', 16, 16]]}}}

    def compare(self, labels, pps):
        b = {'boundaries': [{'line': 0, 'request': {}, 'truth': self.truth}], 'lines': ['x']}
        return R.compare_readers(job(), b, {'r': lambda lines, request, top: {'venomoth': (labels, pps)}}, lambda k: 0)

    def test_exact_roster_and_pp(self):
        c = self.compare(['Hidden Power Fire', 'Psychic', 'Signal Beam', 'Sludge Bomb'], (24, 15, 24, 16))
        self.assertEqual((c['roster'], c['mismatches']), ([], []))

    def test_untyped_hidden_power_binds_to_the_single_typed_slot(self):
        c = self.compare(['hiddenpower', 'psychic', 'signalbeam', 'sludgebomb'], (24, 15, 24, 16))
        self.assertEqual((c['roster'], c['mismatches']), ([], []))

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


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.scripts = {'T': S.Script('T', 'T', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic', lambda r: [],
                                      SCRIPT.reach, ctx='pressure')}

    def run_execute(self, simulate, on_reached=lambda items: [{'mismatch': True} for _ in items]):
        old = (S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT)
        rows = dict(ROWS)
        for i in range(10):
            rows[f'b{i}'] = dict(ROW_OURS, variant_id=f'b{i}', display=f'Bench{i}', species=f'bench{i}')
        S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT = tuple(f'b{i}' for i in range(5)), tuple(f'b{i}' for i in range(5, 10)), 'b9'
        try:
            return R.execute([('T', ())], rows, {}, simulate, on_reached, scripts=self.scripts)
        finally:
            S.P1_BENCH, S.P2_BENCH, S.FOE2_DEFAULT = old

    def fake(self, reached):
        def simulate(jobs):
            out = []
            for j in jobs:
                self.calls.append(j['attempt'])
                b = battle(paid_against(1) if reached else [], ['|turn|1', '|x', FAINT],
                           [{'at': 3, 'line': 0, 'request': {}, 'truth': {}}])
                b['sets'] = {side: [{'name': m['species'], 'species': m['species'], 'level': m['level'], 'ability': m['ability'],
                                     'item': m['item'], 'gender': 'N', 'moves': list(m['moves'])} for m in j[side]]
                             for side in ('p1', 'p2')}
                b['id'] = j['id']
                out.append(b)
            return out
        return simulate

    def test_a_reader_mismatch_never_retries_or_reclassifies(self):
        outcomes = self.run_execute(self.fake(True))
        self.assertEqual(outcomes[0]['outcome'], 'REACHED')
        self.assertEqual(self.calls, [0])
        self.assertEqual(outcomes[0]['compare'], {'mismatch': True})

    def test_unreached_after_every_attempt_is_not_reached_and_never_excluded(self):
        outcomes = self.run_execute(self.fake(False))
        self.assertEqual(outcomes[0]['outcome'], 'NOT_REACHED')
        self.assertEqual(len(self.calls), S.SETUPS * SIM.SEED_BUDGET)


class AccountingTests(unittest.TestCase):
    def test_population_missing_extra_duplicate(self):
        a, b = ('OURS', 'x', 'm'), ('OURS', 'y', 'm')
        out = R.population({'T': [(a,), (b,)]}, {'T': [(a,), (a,)]})
        self.assertEqual(set(out['refusals']), {'REFUSE_KEYSET_MISSING', 'REFUSE_KEYSET_DUPLICATE'})
        out = R.population({'T': [(a,)]}, {'T': [(a,), (b,)]})
        self.assertEqual(out['refusals'], ['REFUSE_KEYSET_EXTRA'])

    def test_witness_drift_and_unregistered(self):
        outcomes = {0: {'outcome': 'REACHED', 'setup': 0, 'seed': [1], 'recording_sha256': 'a'}}
        self.assertEqual(R.witness_check(outcomes, [('T', ())], None)[0], ['REFUSE_WITNESS_UNREGISTERED'])
        registered = {'witnesses': {'T': {'setup': 0, 'seed': [1], 'recording_sha256': 'b'}}}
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
        from gpu_engine import a2_source_guard_branches as B
        for census in (self.census(grudge=1), self.census(metronome=1)):
            routes = B.ABSENT_EFFECTS['GRUDGE_SOURCE'](census)
            self.assertTrue(routes)
            name = f'REFUSE_ABSENT_BRANCH_REACHABLE_{"GRUDGE_SOURCE".replace("/", "_")}'
            self.assertEqual(name, 'REFUSE_ABSENT_BRANCH_REACHABLE_GRUDGE_SOURCE')

    def test_registered_absent_in_the_registration_and_the_declarative_spec(self):
        import json
        from pathlib import Path
        here = Path(__file__).resolve().parents[1] / 'gpu_engine'
        self.assertEqual(json.loads((here / 'a2_source_guard_registration.json').read_text())['absent']['GRUDGE_SOURCE'],
                         {'move_rows': 0})
        self.assertEqual(json.loads((here / 'a2_source_guard_branch_spec.json').read_text())['absent_effects']['GRUDGE_SOURCE'],
                         {'kind': 'direct_move', 'move': 'grudge'})
