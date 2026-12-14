"""Observation parity: the simulator-side channel rule and Stage 1 request facts (stdlib only)."""
import unittest

from gpu_engine import a2_records as R
from gpu_engine import a2_wire as W


def request(*, wait=False, force=None, moves=(), trapped=False, party=()):
    out = {'side': {'pokemon': [dict(details=d, condition=c, active=a) for d, c, a in party]}}
    if wait:
        out['wait'] = True
        return out
    if force is not None:
        out['forceSwitch'] = force
        return out
    out['active'] = [dict(moves=[dict(id=m, disabled=dis) for m, dis in moves], **({'trapped': True} if trapped else {}))]
    return out


PARTY = (('Electrode, L85', '100/100', True), ('Shedinja, L85', '0 fnt', False), ('Starmie, L80', '250/250', False),
         ('Blissey', '600/600', False))


class ChannelRuleTests(unittest.TestCase):
    def test_split_secret_to_owner_shared_to_the_other(self):
        log = ['|move|p1a: A|Tackle|p2a: B', '|split|p2', '|-damage|p2a: B|150/300', '|-damage|p2a: B|50/100',
               '|turn|2']
        p1, p2 = W.owner_channels(log)
        self.assertEqual(p1, ['|move|p1a: A|Tackle|p2a: B', '|-damage|p2a: B|50/100', '|turn|2'])
        self.assertEqual(p2, ['|move|p1a: A|Tackle|p2a: B', '|-damage|p2a: B|150/300', '|turn|2'])

    def test_empty_chosen_line_and_empty_lines_are_dropped(self):
        p1, p2 = W.owner_channels(['', '|split|p1', '|-secret|x', '', '|t|'])
        self.assertEqual(p1, ['|-secret|x', '|t|'])
        self.assertEqual(p2, ['|t|'])

    def test_trailing_marker_without_two_lines_is_an_ordinary_line(self):
        self.assertEqual(W.owner_channels(['|split|p1', '|x|']), (['|split|p1', '|x|'], ['|split|p1', '|x|']))

    def test_refuses_non_literal_input(self):
        for bad in (None, ['a\nb'], [1]):
            with self.assertRaises(ValueError):
                W.owner_channels(bad)


class DisplayPolicyTests(unittest.TestCase):
    def test_opponent_hp_must_be_a_percentage(self):
        lines = ['|switch|p1a: Snorlax|Snorlax, L80|400/400', '|-damage|p2a: Starmie|62/100',
                 '|-damage|p2a: Starmie|30/48', '|-heal|p2a: Starmie|187/301', '|faint|p2a: Starmie',
                 '|-damage|p2a: Starmie|0 fnt']
        self.assertEqual(W.hp_display_violations(lines, 0), ['|-damage|p2a: Starmie|30/48',
                                                             '|-heal|p2a: Starmie|187/301'])
        self.assertEqual(W.hp_display_violations(lines, 1), ['|switch|p1a: Snorlax|Snorlax, L80|400/400'])


class SimSeatTests(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(R.sim_seat(None), (False, False, False, 'none'))
        self.assertEqual(R.sim_seat({'wait': True}), (False, True, False, 'wait'))
        self.assertEqual(R.sim_seat({'forceSwitch': [False]}), (True, False, False, 'active'))
        self.assertEqual(R.sim_seat({'forceSwitch': [True]}), (True, False, True, 'force_switch'))

    def test_legal_identities(self):
        ordinary = request(moves=(('thunderbolt', False), ('explosion', True), ('HiddenPowerGrass70', False)), party=PARTY)
        self.assertEqual(W.sim_legal(ordinary), ['move:hiddenpower', 'move:thunderbolt', 'switch:blissey', 'switch:starmie'])
        trapped = request(moves=(('thunderbolt', False),), trapped=True, party=PARTY)
        self.assertEqual(W.sim_legal(trapped), ['move:thunderbolt'])
        forced = request(force=[True], party=PARTY)
        self.assertEqual(W.sim_legal(forced), ['switch:blissey', 'switch:starmie'])
        self.assertEqual(W.sim_legal(request(wait=True, party=PARTY)), [])
        self.assertEqual(W.sim_legal(None), [])

    def test_seat_facts(self):
        facts = W.sim_seat_facts(request(wait=True, party=PARTY))
        self.assertEqual(facts, dict(requested=False, wait=True, force_switch=False, kind='wait', legal=[]))

    def test_classes(self):
        self.assertIn('TERMINAL_BOUNDARY', R.CLASSES)
        with self.assertRaises(ValueError):
            R.check_class('OK')


if __name__ == '__main__':
    unittest.main()
