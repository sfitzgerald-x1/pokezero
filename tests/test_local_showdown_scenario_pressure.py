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


if __name__ == '__main__':
    unittest.main()
