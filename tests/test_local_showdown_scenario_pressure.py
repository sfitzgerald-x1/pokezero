"""Scenario materialization's synthetic reveal must reproduce the state's PP whatever the world's Pressure rule.

scenario_public_protocol_lines reveals each move with plain charged |move| lines, then a Sleep-Talk-called reveal
that charges the callee nothing. Under a revision where Pressure's extra PP falls on the PP-bearing caller
(pressure_extra_pp charged_to_pp_bearing_caller), that reveal into a foe whose Pressure is already public would
charge Sleep Talk a phantom use. The belief ledger that folds the lines must report exactly the state's PP at both
revisions. The expected values are the state's own PP.
"""
from __future__ import annotations

import unittest

from pokezero.belief import PublicBattleBeliefEngine
from pokezero.local_showdown import scenario_public_protocol_lines
from pokezero.showdown import _public_event_from_line

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


def row(species, ability, moves):
    return {'species': species, 'details': f'{species}, L80', 'hp': 200, 'maxHp': 200, 'fainted': False,
            'status': {'id': ''}, 'ability': ability, 'item': '',
            'moves': [{'id': m, 'pp': pp, 'maxPp': maximum} for m, pp, maximum in moves]}


STATE = {
    'turn': 3,
    'field': {'weather': ''},
    'sides': {
        # p1's Absol has Pressure, so its ability line makes the foe's Pressure public.
        'p1': {'activeSlot': 0, 'sideConditions': {}, 'activeVolatiles': [], 'pokemon': [row('Absol', 'Pressure', [('shadowball', 24, 24), ('protect', 15, 16)])]},
        # p2's Snorlax: a foe-targeted move at full PP and one already used, and Sleep Talk itself.
        'p2': {'activeSlot': 0, 'sideConditions': {}, 'activeVolatiles': [], 'pokemon': [row('Snorlax', 'Immunity', [('bodyslam', 24, 24), ('earthquake', 14, 16),
                                                                         ('sleeptalk', 16, 16)])]},
    },
}


class ScenarioRevealPressureTests(unittest.TestCase):
    def lines(self):
        requests = {player: {'side': {'id': player}, 'wait': True} for player in ('p1', 'p2')}
        return scenario_public_protocol_lines(STATE, requests)

    def test_the_folded_pp_is_the_states_at_both_revisions(self):
        lines = [line for line in self.lines() if not line.startswith('|request|')]
        expected = {'bodyslam': 0, 'earthquake': 2, 'sleeptalk': 0}
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision[:8]):
                engine = PublicBattleBeliefEngine.from_events([_public_event_from_line(l) for l in lines],
                                                              simulator_revision=revision)
                snorlax = next(b for b in engine.snapshot().sides['p2'] if b.species == 'Snorlax')
                uses = dict(snorlax.move_uses)
                self.assertEqual({move: uses.get(move, 0) for move in expected}, expected)

    def test_no_ability_line_precedes_a_reveal(self):
        lines = self.lines()
        reveals = [i for i, line in enumerate(lines) if '[from] move: Sleep Talk' in line]
        abilities = [i for i, line in enumerate(lines) if line.startswith('|-ability|')]
        self.assertTrue(reveals and abilities)
        self.assertLess(max(reveals), min(abilities))

def row_s(species, ability, moves, status=''):
    out = row(species, ability, moves)
    out['status'] = {'id': status}
    if status:
        out['details'] = f'{species}, L80'
    return out


# A second scenario with no Pressure anywhere, statuses and several members, for the April identity check.
STATE_PLAIN = {
    'turn': 5,
    'field': {'weather': ''},
    'sides': {
        'p1': {'activeSlot': 1, 'sideConditions': {}, 'activeVolatiles': [], 'pokemon': [
            row_s('Starmie', 'Natural Cure', [('surf', 20, 24), ('recover', 16, 16)], status='par'),
            row_s('Snorlax', 'Immunity', [('bodyslam', 23, 24), ('sleeptalk', 16, 16), ('rest', 15, 16)], status='slp')]},
        'p2': {'activeSlot': 0, 'sideConditions': {}, 'activeVolatiles': [], 'pokemon': [
            row_s('Gengar', 'Levitate', [('thunderbolt', 24, 24), ('icepunch', 22, 24)]),
            row_s('Blissey', 'Natural Cure', [('softboiled', 16, 16), ('seismictoss', 30, 32)], status='tox')]},
    },
}


def previous_order(lines):
    """The lines as the builder emitted them before the reorder: each member's -ability line straight after its first
    switch-in, and no trailing (switch, -ability) block."""
    lines = list(lines)
    first = next(i for i, line in enumerate(lines) if line.startswith('|-ability|'))
    block, rest = lines[first - 1:], lines[:first - 1]
    pairs, tail = [], []
    i = 0
    while i < len(block) and block[i].startswith('|switch|') and i + 1 < len(block) and block[i + 1].startswith('|-ability|'):
        pairs.append(block[i + 1]);i += 2
    tail = block[i:]
    out, seen = [], set()
    for line in rest:
        out.append(line)
        if line.startswith('|switch|'):
            ident = line.split('|')[2]
            if ident not in seen:
                seen.add(ident)
                out += [p for p in pairs if p.split('|')[2] == ident]
    return tuple(out + tail)


class AprilIdentityTests(unittest.TestCase):
    """Under the April rule, and with no revision given, the folded belief of a scenario with no Pressure is
    byte-identical before and after the reorder. Only the order of the fabricated lines differs, and callers clear
    those before encoding history. With a Pressure holder public on the other side, the old order also charged the
    plain reveal lines Pressure's extra, at April too. That over-charge is gone (see the PP test above)."""

    def fold(self, lines, revision):
        lines = [line for line in lines if not line.startswith('|request|')]
        engine = PublicBattleBeliefEngine.from_events([_public_event_from_line(l) for l in lines],
                                                      simulator_revision=revision)
        return engine

    def dump(self, engine):
        return repr(dict(engine.snapshot().sides)).encode()

    def uses(self, engine, species):
        return dict(next(b for b in engine.snapshot().sides['p2'] if b.species == species).move_uses)

    def test_the_april_belief_without_pressure_is_unchanged_by_the_reorder(self):
        requests = {player: {'side': {'id': player}, 'wait': True} for player in ('p1', 'p2')}
        new = scenario_public_protocol_lines(STATE_PLAIN, requests)
        old = previous_order(new)
        self.assertNotEqual(old, new)
        self.assertEqual(sorted(set(old)), sorted(set(new)))
        for revision in (APRIL, None):
            with self.subTest(revision=revision and revision[:8]):
                self.assertEqual(self.dump(self.fold(old, revision)), self.dump(self.fold(new, revision)))

    def test_with_public_pressure_the_old_order_over_charged_at_april(self):
        requests = {player: {'side': {'id': player}, 'wait': True} for player in ('p1', 'p2')}
        new = scenario_public_protocol_lines(STATE, requests)
        old, new_uses = self.uses(self.fold(previous_order(new), APRIL), 'Snorlax'), self.uses(self.fold(new, APRIL), 'Snorlax')
        self.assertEqual(new_uses.get('earthquake', 0), 2)          # the state's 16 - 14
        self.assertEqual(old.get('earthquake', 0), 4)               # each plain reveal line paid Pressure's extra

    def test_without_a_revision_the_old_order_refused_a_pressure_reveal(self):
        """With no revision, a reveal into public Pressure needs one (the rule differs by revision), so the old order
        refused the whole fold; the new order needs none."""
        from pokezero.belief import SimulatorRevisionError
        requests = {player: {'side': {'id': player}, 'wait': True} for player in ('p1', 'p2')}
        new = scenario_public_protocol_lines(STATE, requests)
        with self.assertRaises(SimulatorRevisionError):
            self.fold(previous_order(new), None)
        self.fold(new, None)


if __name__ == '__main__':
    unittest.main()
