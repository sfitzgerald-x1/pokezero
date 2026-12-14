"""Scenario materialization's reveal order follows the world's Pressure rule (pokezero.replay_rules).

scenario_public_protocol_lines reveals each move with plain charged |move| lines, then a Sleep-Talk-called reveal
that charges the callee nothing. Under charged_to_pp_bearing_caller (December), that reveal into a foe whose
Pressure is already public would charge Sleep Talk a phantom use. Under that rule every ability line therefore
follows every reveal, and the folded PP is the state's own. Under charged_to_called_move (April), and with no
revision, the lines and the folded belief are exactly what they were before the change. That includes April's
pre-existing over-charge of plain reveal lines into a public Pressure, and the no-revision refusal, both kept as they
were and pinned here.
"""
from __future__ import annotations

import unittest

from pokezero.belief import PublicBattleBeliefEngine
from pokezero.local_showdown import scenario_public_protocol_lines
from pokezero.replay_rules import described_rules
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



REQUESTS = {player: {'side': {'id': player}, 'wait': True} for player in ('p1', 'p2')}


def lines_for(state, revision):
    return scenario_public_protocol_lines(state, REQUESTS, rules=None if revision is None else described_rules(revision))


def fold(lines, revision):
    lines = [line for line in lines if not line.startswith('|request|')]
    return PublicBattleBeliefEngine.from_events([_public_event_from_line(l) for l in lines], simulator_revision=revision)


def uses(engine, species):
    return dict(next(b for b in engine.snapshot().sides['p2'] if b.species == species).move_uses)


def dump(engine):
    return repr(dict(engine.snapshot().sides)).encode()


class DecemberRevealOrderTests(unittest.TestCase):
    def test_the_folded_pp_is_the_states_under_the_caller_rule(self):
        engine = fold(lines_for(STATE, DECEMBER), DECEMBER)
        expected = {'bodyslam': 0, 'earthquake': 2, 'sleeptalk': 0}
        self.assertEqual({m: uses(engine, 'Snorlax').get(m, 0) for m in expected}, expected)

    def test_no_ability_line_precedes_a_reveal_under_the_caller_rule(self):
        lines = lines_for(STATE, DECEMBER)
        reveals = [i for i, line in enumerate(lines) if '[from] move: Sleep Talk' in line]
        abilities = [i for i, line in enumerate(lines) if line.startswith('|-ability|')]
        self.assertTrue(reveals and abilities)
        self.assertLess(max(reveals), min(abilities))

    def test_the_old_order_would_charge_sleep_talk_a_phantom_use_at_december(self):
        engine = fold(previous_order(lines_for(STATE, DECEMBER)), DECEMBER)
        self.assertGreater(uses(engine, 'Snorlax').get('sleeptalk', 0), 0)


class UnchangedOrderTests(unittest.TestCase):
    """Under the April rule and with no revision, the order is today's and so is everything folded from it."""

    def test_the_lines_are_todays_order(self):
        for name, state in (('pressure', STATE), ('plain', STATE_PLAIN)):
            december = lines_for(state, DECEMBER)
            for revision in (APRIL, None):
                with self.subTest(state=name, revision=revision and revision[:8]):
                    self.assertEqual(lines_for(state, revision), previous_order(december))

    def test_the_folded_belief_is_byte_identical_to_todays(self):
        for name, state in (('pressure', STATE), ('plain', STATE_PLAIN)):
            today = previous_order(lines_for(state, DECEMBER))
            for rules_revision, fold_revision in ((APRIL, APRIL), (None, None), (None, APRIL), (APRIL, None)):
                if name == 'pressure' and fold_revision is None:
                    continue   # refused today and still refused: test_no_revision_still_refuses_a_pressure_reveal
                with self.subTest(state=name, rules=rules_revision and rules_revision[:8], fold=fold_revision and fold_revision[:8]):
                    self.assertEqual(dump(fold(lines_for(state, rules_revision), fold_revision)), dump(fold(today, fold_revision)))

    def test_no_revision_still_refuses_a_pressure_reveal(self):
        from pokezero.belief import SimulatorRevisionError
        with self.assertRaises(SimulatorRevisionError):
            fold(lines_for(STATE, None), None)

    def test_aprils_pre_existing_over_charge_is_unchanged(self):
        """Known and out of this change: at April, with a Pressure holder's ability line emitted before the other side's
        reveals, each plain reveal line pays Pressure's extra (Earthquake 4 uses where the state says 2)."""
        self.assertEqual(uses(fold(lines_for(STATE, APRIL), APRIL), 'Snorlax').get('earthquake', 0), 4)


if __name__ == '__main__':
    unittest.main()
