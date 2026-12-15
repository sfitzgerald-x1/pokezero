"""Nightly: the source guard's positive assignment binding (C1) on synthetic battles: no simulator, no readers.

The assignment -> rebuilt job identity -> the commands the battle executed. Ordinary selections come from the assigned
census slot; copied selections from the latest successful, still-effective copy; literal commands are exactly as
declared and interpreted against the applicable request; forced continuations need the forced request. A missing or
inconsistent selection for an attempted action refuses; a scripted step the driver never ran is "not reached".
"""
import copy
import unittest

from gpu_engine import a2_source_guard_scripts as S
from gpu_engine import a2_source_guard_sim as SIM


def _row(vid, display, moves, ability='pressure', level=80, item='leftovers'):
    return {'variant_id': vid, 'display': display, 'species': display.lower(), 'index': 0, 'level': level,
            'ability': ability, 'item': item, 'moves': list(moves)}


ROWS = {vid: _row(vid, vid.split('-')[0].capitalize(), ['tackle', 'growl', 'rest', 'earthquake'])
        for vid in set(S.P1_BENCH) | set(S.P2_BENCH) | {S.FOE2_DEFAULT}}
ROWS.update({
    'ours-1': _row('ours-1', 'Venomoth', ['hiddenpowerfire', 'psychic', 'signalbeam', 'sludgebomb'], 'shielddust'),
    'ours-2': _row('ours-2', 'Butterfree', ['psychic', 'sleeppowder', 'gigadrain', 'hiddenpowerfire'], 'compoundeyes'),
    'foe-1': _row('foe-1', 'Suicune', ['calmmind', 'icebeam', 'substitute', 'surf']),
    'foe-2': _row('foe-2', 'Raikou', ['thunderbolt', 'crunch', 'calmmind', 'substitute']),
    'ditto-1': _row('ditto-1', 'Ditto', ['transform'], 'limber'),
    'mew-1': _row('mew-1', 'Mew', ['transform', 'calmmind', 'psychic', 'softboiled'], 'synchronize'),
})
FACTS = {}

SCRIPT = S.Script('C1_ORDINARY', 'C1', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic',
                  lambda r: [S.turn(r.use('OURS'), r.use('FOE', 'surf'))], lambda r: [])
TWO_STEPS = S.Script('C1_TWO', 'C1', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic',
                     lambda r: [S.turn(r.use('OURS'), r.use('FOE', 'surf')), S.turn(r.use('OURS'), r.use('FOE', 'surf'))],
                     lambda r: [])
RECHARGE = S.Script('C1_DEFAULT', 'C1', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', 'psychic',
                    lambda r: [S.turn(r.use('OURS'), r.use('FOE', 'surf')), S.turn('default', r.use('FOE', 'surf'))],
                    lambda r: [])
LITERAL = S.Script('C1_LITERAL', 'C1', {'OURS': 'ours-1', 'FOE': 'foe-1'}, 'OURS', None,
                   lambda r: [S.turn('move 2', r.use('FOE', 'surf'))], lambda r: [])
COPY = S.Script('C1_COPY', 'C1', {'OURS': 'ditto-1', 'FOE': 'mew-1', 'FOE2': 'foe-2'}, 'OURS', 'transform',
                lambda r: [S.turn(r.use('OURS'), r.use('FOE', 'calmmind')), S.turn('use psychic', 'switch 2'),
                           S.turn('use transform', r.use('FOE2', 'crunch')), S.turn('use calmmind', r.use('FOE2', 'crunch'))],
                lambda r: [])


class Battle:
    """A synthetic driver result for a job: the trace, log, events, p1 requests and choices, built in order."""

    def __init__(self, job):
        self.job = job
        self.log, self.events, self.boundaries, self.choices, self.trace = [], [], [], [], []
        self.sets = {side: [{'name': m['species'], 'species': m['species'], 'level': m['level'], 'ability': m['ability'],
                             'item': m['item'], 'gender': 'N', 'moves': list(m['moves'])} for m in job[side]]
                     for side in ('p1', 'p2')}
        self.step = None
        self.line(f"|switch|p1a: {self.sets['p1'][0]['name']}|x")
        self.line(f"|switch|p2a: {self.sets['p2'][0]['name']}|x")

    def _mark(self, **entry):
        entry.update(seq=len(self.trace), step=self.step)
        self.trace.append(entry)

    def line(self, text):
        self._mark(kind='line', at=len(self.log))
        self.log.append(text)

    def event(self, **e):
        e.update(seq=len(self.events))
        self._mark(kind='event', event=len(self.events))
        self.events.append(e)

    def request(self, moves=None, wait=False):
        req = {'wait': wait, 'active': [{'moves': [{'id': m} for m in (moves or [])]}]}
        self._mark(kind='request', side='p1', boundary=len(self.boundaries), wait=wait)
        self.boundaries.append({'at': len(self.log), 'line': len(self.log), 'request': req, 'truth': {}})

    def choose(self, side, mon, move, slot, copied=False, step=None):
        self._mark(kind='choice', side=side, choice=f'move {slot + 1}', choice_index=len(self.choices))
        self.choices.append({'step': self.step if step is None else step, 'side': side, 'mon': mon, 'token': f'use {move}',
                             'slot': slot, 'move': move, 'copied': copied})

    def literal(self, side, text):
        self._mark(kind='choice', side=side, choice=text, choice_index=None)

    def result(self):
        return {'sets': self.sets, 'log': self.log, 'events': self.events, 'boundaries': self.boundaries,
                'choices': self.choices, 'trace': self.trace, 'errors': [], 'lines': [], 'raw_lines': [],
                'seed': list(self.job['seed']), 'tweaks': []}


def job_for(script, assignment=(), attempt=0):
    return S.instantiate(script, list(assignment), ROWS, FACTS, attempt=attempt)


def bind(script, job, result, assignment=(), attempt=0):
    return S.assignment_binding(script, list(assignment), job, result, ROWS, FACTS, attempt)


def ordinary_battle(job, slot=1, move='psychic', step0=True):
    b = Battle(job)
    b.step = 0
    b.request(ROWS['ours-1']['moves'])
    b.choose('p1', 'Venomoth', move, slot)
    b.choose('p2', 'Suicune', 'surf', 3)
    b.line('|move|p1a: Venomoth|Psychic|p2a: Suicune')
    return b


def kinds(found):
    return sorted({p['kind'] for p in found['problems']})


class OrdinarySelection(unittest.TestCase):
    def test_the_assigned_census_slot_selected_binds(self):
        job = job_for(SCRIPT)
        found = bind(SCRIPT, job, ordinary_battle(job).result())
        self.assertEqual((found['problems'], found['truncated']), ([], False))

    def test_stripped_choices_refuse(self):
        job = job_for(SCRIPT)
        result = ordinary_battle(job).result()
        result['choices'] = []
        self.assertIn('trace_integrity', kinds(bind(SCRIPT, job, result)))

    def test_a_dropped_trace_command_refuses(self):
        job = job_for(SCRIPT)
        result = ordinary_battle(job).result()
        result['trace'] = [e for e in result['trace'] if not (e['kind'] == 'choice' and e['side'] == 'p1')]
        found = bind(SCRIPT, job, result)
        self.assertTrue(found['problems'])
        self.assertFalse(found['truncated'])

    def test_the_wrong_slot_refuses(self):
        job = job_for(SCRIPT)
        found = bind(SCRIPT, job, ordinary_battle(job, slot=2).result())
        self.assertIn('command_mismatch', kinds(found))

    def test_the_wrong_side_refuses(self):
        job = job_for(SCRIPT)
        b = Battle(job)
        b.step = 0
        b.request(ROWS['ours-1']['moves'])
        b.choose('p2', 'Venomoth', 'psychic', 1)          # our command recorded for the other side
        self.assertTrue(bind(SCRIPT, job, b.result())['problems'])

    def test_the_wrong_step_refuses(self):
        job = job_for(TWO_STEPS)
        b = ordinary_battle(job)
        b.step = 1
        b.request(ROWS['ours-1']['moves'])
        b.choose('p1', 'Venomoth', 'psychic', 1, step=0)  # the choice claims the earlier step
        b.choose('p2', 'Suicune', 'surf', 3)
        self.assertIn('trace_integrity', kinds(bind(TWO_STEPS, job, b.result())))

    def test_a_scripted_step_that_never_ran_is_not_reached_not_corrupt(self):
        job = job_for(TWO_STEPS)
        found = bind(TWO_STEPS, job, ordinary_battle(job).result())
        self.assertEqual((found['problems'], found['truncated']), ([], True))


class AssignmentToJob(unittest.TestCase):
    ASSIGNED = [('OURS', 'ours-2', 'gigadrain')]

    def battle(self, job, move, slot):
        b = Battle(job)
        b.step = 0
        b.request(ROWS['ours-2']['moves'])
        b.choose('p1', 'Butterfree', move, slot)
        b.choose('p2', 'Suicune', 'surf', 3)
        return b.result()

    def test_the_assigned_row_and_move_bind(self):
        job = job_for(SCRIPT, self.ASSIGNED)
        self.assertEqual(bind(SCRIPT, job, self.battle(job, 'gigadrain', 2), self.ASSIGNED)['problems'], [])

    def test_a_job_whose_roles_differ_from_the_assignment_refuses(self):
        job = job_for(SCRIPT, self.ASSIGNED)
        job['roles']['OURS']['variant_id'] = 'ours-1'
        self.assertIn('assignment_mismatch', kinds(bind(SCRIPT, job, self.battle(job, 'gigadrain', 2), self.ASSIGNED)))

    def test_a_job_whose_move_differs_from_the_assignment_refuses(self):
        job = job_for(SCRIPT, self.ASSIGNED)
        job['move'] = 'psychic'
        self.assertIn('assignment_mismatch', kinds(bind(SCRIPT, job, self.battle(job, 'gigadrain', 2), self.ASSIGNED)))

    def test_a_different_commanded_move_with_unchanged_metadata_and_a_consistent_trace_refuses(self):
        # The job keeps the assignment's roles and move (gigadrain), but its step commands psychic; the simulator's
        # choice and trace are internally consistent with that command. The rebuilt steps expose it.
        job = job_for(SCRIPT, self.ASSIGNED)
        job['steps'][0]['p1'] = 'use psychic'
        found = bind(SCRIPT, job, self.battle(job, 'psychic', 0), self.ASSIGNED)
        self.assertEqual(job['move'], 'gigadrain')
        self.assertIn('assignment_mismatch', kinds(found))

    def test_a_different_executed_move_with_a_faithful_job_refuses(self):
        job = job_for(SCRIPT, self.ASSIGNED)
        self.assertIn('command_mismatch', kinds(bind(SCRIPT, job, self.battle(job, 'psychic', 0), self.ASSIGNED)))

    def test_a_different_attempt_or_seed_refuses(self):
        job = job_for(SCRIPT, self.ASSIGNED)
        self.assertTrue(bind(SCRIPT, job, self.battle(job, 'gigadrain', 2), self.ASSIGNED, attempt=1)['problems'])
        job2 = copy.deepcopy(job)
        job2['seed'] = list(SIM.seed(5))
        self.assertIn('assignment_mismatch', kinds(bind(SCRIPT, job2, self.battle(job2, 'gigadrain', 2), self.ASSIGNED)))


class LiteralAndForced(unittest.TestCase):
    def test_a_literal_move_k_must_name_the_available_slot_of_the_active_roster(self):
        job = job_for(LITERAL)
        b = Battle(job)
        b.step = 0
        b.request(ROWS['ours-1']['moves'])
        b.literal('p1', 'move 2')
        b.choose('p2', 'Suicune', 'surf', 3)
        self.assertEqual(bind(LITERAL, job, b.result())['problems'], [])
        b2 = Battle(job)
        b2.step = 0
        b2.request(['psychic', 'hiddenpowerfire', 'signalbeam', 'sludgebomb'])   # the request's slot 2 is not the roster's
        b2.literal('p1', 'move 2')
        b2.choose('p2', 'Suicune', 'surf', 3)
        self.assertIn('command_mismatch', kinds(bind(LITERAL, job, b2.result())))

    def test_a_literal_other_than_declared_refuses(self):
        job = job_for(LITERAL)
        b = Battle(job)
        b.step = 0
        b.request(ROWS['ours-1']['moves'])
        b.literal('p1', 'move 3')
        b.choose('p2', 'Suicune', 'surf', 3)
        self.assertIn('command_mismatch', kinds(bind(LITERAL, job, b.result())))

    def test_default_needs_a_forced_request(self):
        job = job_for(RECHARGE)
        for moves, ok in ((['recharge'], True), (ROWS['ours-1']['moves'], False)):
            b = ordinary_battle(job)
            b.step = 1
            b.request(moves)
            b.literal('p1', 'default')
            b.choose('p2', 'Suicune', 'surf', 3)
            self.assertEqual(not bind(RECHARGE, job, b.result())['problems'], ok, moves)


class CopiedSelection(unittest.TestCase):
    """Ditto copies Mew, uses copied Psychic, re-copies Raikou with copied Transform, then uses Calm Mind: slot 2 of the
    latest roster (Raikou), slot 1 of the superseded one (Mew), so the competing slot identities really differ."""

    def battle(self, job, *, psychic_copied=True, psychic_slot=2, calm_slot=2, second_copy_ok=True, leave=False):
        b = Battle(job)
        b.step = 0
        b.request(['transform'])
        b.choose('p1', 'Ditto', 'transform', 0)
        b.choose('p2', 'Mew', 'calmmind', 1)
        b.event(k='transform', ok=True, mon={'side': 'p1', 'member': 0, 'name': 'Ditto'},
                donor={'side': 'p2', 'member': 0, 'name': 'Mew'}, moves=[[m, 5, 5] for m in ROWS['mew-1']['moves']])
        b.step = 1
        b.request(ROWS['mew-1']['moves'])
        b.choose('p1', 'Ditto', 'psychic', psychic_slot, copied=psychic_copied)
        b.literal('p2', 'switch 2')
        b.line('|switch|p2a: Raikou|x')
        b.step = 2
        b.request(ROWS['mew-1']['moves'])
        b.choose('p1', 'Ditto', 'transform', 0, copied=True)
        b.choose('p2', 'Raikou', 'crunch', 1)
        b.event(k='transform', ok=second_copy_ok, mon={'side': 'p1', 'member': 0, 'name': 'Ditto'},
                donor={'side': 'p2', 'member': 1, 'name': 'Raikou'}, moves=[[m, 5, 5] for m in ROWS['foe-2']['moves']])
        if leave:
            b.line('|switch|p1a: Sandslash|x')
            b.line('|switch|p1a: Ditto|x')
        b.step = 3
        b.request(ROWS['foe-2']['moves'])
        b.choose('p1', 'Ditto', 'calmmind', calm_slot, copied=True)
        b.choose('p2', 'Raikou', 'crunch', 1)
        return b.result()

    def steps_with_problems(self, result):
        job = job_for(COPY)
        return sorted({p.get('step') for p in bind(COPY, job, result)['problems']})

    def test_selections_from_the_latest_effective_copy_bind(self):
        self.assertEqual(self.steps_with_problems(self.battle(job_for(COPY))), [])

    def test_a_copied_selection_marked_real_refuses(self):
        self.assertEqual(self.steps_with_problems(self.battle(job_for(COPY), psychic_copied=False)), [1])

    def test_a_copied_selection_from_the_census_slot_refuses(self):
        self.assertEqual(self.steps_with_problems(self.battle(job_for(COPY), psychic_slot=0)), [1])

    def test_a_stale_superseded_copied_roster_refuses(self):
        stale = self.battle(job_for(COPY), calm_slot=1)                      # Mew's numbering after the Raikou copy
        self.assertEqual(self.steps_with_problems(stale), [3])

    def test_a_failed_copy_supersedes_nothing(self):
        kept = self.battle(job_for(COPY), calm_slot=1, second_copy_ok=False)   # Mew's roster is still the effective one
        self.assertEqual(self.steps_with_problems(kept), [])

    def test_a_departure_ends_the_copy(self):
        gone = self.battle(job_for(COPY), leave=True)                           # left and returned: no copy in effect
        self.assertEqual(self.steps_with_problems(gone), [3])


class TraceIntegrity(unittest.TestCase):
    def test_a_duplicated_choice_index_refuses(self):
        job = job_for(SCRIPT)
        result = ordinary_battle(job).result()
        result['trace'].append(dict(next(e for e in result['trace'] if e['kind'] == 'choice'), seq=99))
        self.assertIn('trace_integrity', kinds(bind(SCRIPT, job, result)))

    def test_the_simulator_stream_refuses_a_choice_without_a_trace_command(self):
        job = job_for(SCRIPT)
        result = ordinary_battle(job).result()
        result['choices'].append(dict(result['choices'][0], step=5))
        with self.assertRaises(SIM.TraceError):
            SIM.stream(result)


if __name__ == '__main__':
    unittest.main()
