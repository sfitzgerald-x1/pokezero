"""Our own Ditto Transforms twice, on protocol the December simulator recorded (24c80eef; fixtures/part1_retransform).

p1 Ditto Transforms into p2's untransformed Ditto (Splash, Transform), then uses the copied Transform on it again, then a
copied Splash. Gen 3 lets a transformed Pokemon Transform, and the first Transform's base move slots are the ones it
keeps (sim/pokemon.ts transformInto). Then it either switches out and back in (retransform_switch), or faints to an
Explosion (retransform_faint). Each fixture was recorded by tests/replay_rule_part1_battles.cjs on the verified
December checkout. Every expected value is the simulator's own: a later request, or its own state of the member (the
fixture's `internal`). The checks are
- the re-Transform: our real Transform PP while transformed again;
- the copied slots' PP after the re-Transform;
- the restore at switch-out;
- the restore at a faint.
A mutant of own_moves that lets the second -transform overwrite the saved base must fail them.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from test_own_moves import APRIL_PRESSURE_SPECIES

FIXTURES = Path(__file__).parent / 'fixtures' / 'part1_retransform'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
MAX_PP = {'transform': 16, 'splash': 64}
COPY_PP = 5


def battles(name):
    data = json.loads((FIXTURES / f'{name}_24c80eef.json').read_text())
    assert data['scenario'] == name and data['root_head'] == DECEMBER
    return data['battles']


def channel(log, side):
    out, i = [], 0
    while i < len(log):
        if log[i].startswith('|split|'):
            out.append(log[i + 1] if log[i][7:] == side else log[i + 2])
            i += 3
        else:
            out.append(log[i])
            i += 1
    return out


def history(battle, upto):
    """p1's channel with its |request| lines in place, through its request number `upto`, and that request."""
    out, start = [], 0
    for item in battle['requests']['p1'][:upto + 1]:
        out += channel(battle['log'][start:item['at']], 'p1')
        out.append('|request|' + json.dumps(item['request']))
        start = item['at']
    return tuple(out), battle['requests']['p1'][upto]['request']


def ditto_pp(module, lines, current):
    rows = {s.ident: s for s in module.own_move_states(lines, current, maximum_pp=MAX_PP.get,
                                                       pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=DECEMBER)}
    state = rows['ditto']
    return dict(zip(state.moves, state.pp)) if state.pp is not None else state.reason


def simulator_ditto(item):
    """The simulator's own real move slots of p1's Ditto at a recorded request."""
    ditto = next(m for m in item['internal'] if m['species'] == 'Ditto')
    slots = ditto['baseMoveSlots'] if ditto['transformed'] else ditto['moveSlots']
    return {m['id']: m['pp'] for m in slots}


def retransformed(battle):
    lines = channel(battle['log'], 'p1')
    return sum(1 for l in lines if l.startswith('|-transform|p1a: Ditto|')) == 2


class RecordedRetransformTests(unittest.TestCase):
    module = None

    def own_moves(self):
        if self.module is not None:
            return self.module
        from pokezero import own_moves
        return own_moves

    def cases(self, name):
        found = [b for b in battles(name) if retransformed(b)]
        self.assertTrue(found, f'no recorded {name} battle reached the re-Transform')
        return found

    def test_the_real_transform_pp_while_transformed_again_and_after_the_switch(self):
        for battle in self.cases('retransform_switch'):
            requests = battle['requests']['p1']
            back = {m['id']: m['pp'] for m in requests[5]['request']['active'][0]['moves']}   # Ditto back in: its real PP
            self.assertEqual(back, simulator_ditto(requests[4]))
            # Transformed again, its copied Splash used (request 3); then benched (request 4).
            for upto in (3, 4):
                with self.subTest(request=upto):
                    self.assertEqual(ditto_pp(self.own_moves(), *history(battle, upto)), back)

    def test_the_copied_slots_pp_after_the_retransform(self):
        from gpu_engine.constructor_worlds import line_facts
        for battle in self.cases('retransform_switch'):
            lines, current = history(battle, 3)
            shown = {m['id']: m['pp'] for m in current['active'][0]['moves']}   # the copied slots
            uses = dict(line_facts(lines, 0).transform[0].copied_uses)
            self.assertEqual({move: COPY_PP - uses.get(move, 0) for move in shown}, shown)

    def test_the_real_transform_pp_restored_at_the_faint(self):
        for battle in self.cases('retransform_faint'):
            requests = battle['requests']['p1']
            last = len(requests) - 1
            self.assertTrue(any(r['condition'].endswith('fnt')
                                for r in requests[last]['request']['side']['pokemon'] if r['ident'].endswith('Ditto')))
            self.assertEqual(ditto_pp(self.own_moves(), *history(battle, last)), simulator_ditto(requests[last]))

    def test_the_constructor_carry_keeps_the_first_base(self):
        from gpu_engine.phase_d_constructor_rules import own_pp_carry
        for battle in self.cases('retransform_switch'):
            lines, current = history(battle, 4)
            rows = own_pp_carry(lines, current, MAX_PP, pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=DECEMBER)
            party = [r['ident'].split(': ')[1] for r in current['side']['pokemon']]
            self.assertEqual(rows[party.index('Ditto')][0], simulator_ditto(battle['requests']['p1'][4])['transform'])


class UnprotectedOverwriteMutant(unittest.TestCase):
    def test_a_reader_whose_second_transform_overwrites_the_base_fails(self):
        import importlib.util
        import inspect
        from pokezero import own_moves
        source = inspect.getsource(own_moves)
        guard = ('                if identity not in base:\n'
                 '                    base[identity] = dict(value) if isinstance(value, dict) else value\n')
        self.assertEqual(source.count(guard), 1)
        text = source.replace(guard, '                base[identity] = dict(value) if isinstance(value, dict) else value\n')
        spec = importlib.util.spec_from_loader('pokezero._own_moves_overwrite', loader=None)
        mutant = importlib.util.module_from_spec(spec)
        mutant.__package__ = 'pokezero'
        exec(compile(text, '<own_moves mutant: unprotected overwrite>', 'exec'), mutant.__dict__)
        suite = unittest.TestSuite()
        for name in ('test_the_real_transform_pp_while_transformed_again_and_after_the_switch',
                     'test_the_real_transform_pp_restored_at_the_faint'):
            case = RecordedRetransformTests(name)
            case.module = mutant
            suite.addTest(case)
        result = unittest.TestResult()
        suite.run(result)
        failed = {getattr(test, 'test_case', test)._testMethodName for test, _ in result.failures + result.errors}
        self.assertEqual(failed, {'test_the_real_transform_pp_while_transformed_again_and_after_the_switch',
                                  'test_the_real_transform_pp_restored_at_the_faint'}, 'the mutant passed a recorded check')


if __name__ == '__main__':
    unittest.main()
