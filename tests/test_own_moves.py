"""pokezero.own_moves: our own real movesets and exact PP from the owner's protocol history (V2 self_moves).

Pure Python. Owner p1 with an authored team; each case is an owning-wire history ending at the current request. Where
gpu_engine.phase_d_constructor_rules.own_pp_carry (the constructor's world PP) succeeds, own_move_states' PP must equal
it for every non-transformed member (the per-mon port's contract).

The foe Absol's every Gen 3 Random Battle set has Pressure (APRIL_PRESSURE_SPECIES, the April source's), so its unannounced Pressure is
public through the species from its switch-in: a foe-targeted move costs 2 there."""
import json
import os
import unittest

from pokezero.own_moves import OwnMoveHistory, move_key, move_label, own_move_states, pressure_species

# The always-Pressure species of the April Gen 3 Random Battle source (f5a5265143d423af), the source these authored
# histories are bound to; PressureSpeciesSourceTests derives it from that source.
APRIL_PRESSURE_SPECIES = frozenset(("absol", "articuno", "deoxys", "deoxysattack", "deoxysdefense", "deoxysspeed",
                                    "dusclops", "entei", "hooh", "lugia", "mewtwo", "moltres", "raikou", "suicune", "zapdos"))

MAX = {'bodyslam': 24, 'rest': 16, 'sleeptalk': 16, 'curse': 16, 'thunderbolt': 24, 'hiddenpower': 24, 'explosion': 8,
       'hypnosis': 32, 'return': 32, 'toxic': 16, 'transform': 16, 'surf': 24, 'icebeam': 16, 'protect': 16,
       'spikes': 32, 'earthquake': 16, 'swordsdance': 48, 'shadowball': 24}
TEAM = (('Snorlax', ('bodyslam', 'rest', 'sleeptalk', 'curse')),
        ('Gengar', ('thunderbolt', 'hiddenpowerfire', 'explosion', 'hypnosis')),
        ('Zapdos', ('thunderbolt', 'hiddenpowerice', 'return102', 'toxic')),
        ('Ditto', ('transform',)),
        ('Starmie', ('surf', 'icebeam', 'protect', 'thunderbolt')),
        ('Skarmory', ('spikes', 'protect', 'toxic', 'rest')))
START = ('|player|p1|Us||', '|player|p2|Them||', '|gen|3', '|tier|[Gen 3] Random Battle', '|start',
         '|switch|p1a: Snorlax|Snorlax, L80|400/400', '|switch|p2a: Absol|Absol, L80|100/100', '|turn|1')


def maximum(key):
    return MAX[key]


def request(active, pp=None, *, rqid=1, force=False, wait=False, fainted=(), active_moves=None):
    """The owner's request: `active` the active species (None: no active row), `pp` the active's {move id: pp}."""
    rows = []
    for name, moves in TEAM:
        rows.append({'ident': f'p1: {name}', 'details': f'{name}, L80',
                     'condition': '0 fnt' if name in fainted else '300/300', 'active': name == active,
                     'moves': list(active_moves if (name == active and active_moves is not None) else moves),
                     'baseAbility': 'none', 'item': 'leftovers', 'stats': {'atk': 1, 'def': 1, 'spa': 1, 'spd': 1, 'spe': 1}})
    out = {'rqid': rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': rows}}
    if force:out['forceSwitch'] = [True]
    elif wait:out['wait'] = True
    elif active is not None:
        ids = active_moves if active_moves is not None else dict(TEAM)[active]
        out['active'] = [{'moves': [{'move': m, 'id': ('hiddenpower' if m.startswith('hiddenpower') else
                                                        'return' if m.startswith('return') else m),
                                     'pp': (pp or {}).get(m, MAX[move_key(m)]), 'maxpp': MAX[move_key(m)]} for m in ids]}]
    return out


def line(packet):
    return '|request|' + json.dumps(packet)


APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


def states(lines, current, simulator_revision=None):
    return {s.ident: s for s in own_move_states(tuple(lines) + (line(current),), current, maximum_pp=maximum,
                                                pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=simulator_revision)}


def carry(lines, current, simulator_revision=None):
    from gpu_engine.phase_d_constructor_rules import own_pp_carry
    return own_pp_carry(tuple(lines) + (line(current),), current, MAX, simulator_revision=simulator_revision,
                        pressure_species=APRIL_PRESSURE_SPECIES)


class MoveIdTests(unittest.TestCase):
    def test_labels_and_keys(self):
        self.assertEqual([move_label(x) for x in ('return102', 'frustration1', 'hiddenpowerfire60', 'hiddenpowerfire',
                                                  'conversion2', 'Body Slam')],
                         ['return', 'frustration', 'hiddenpowerfire', 'hiddenpowerfire', 'conversion2', 'bodyslam'])
        self.assertEqual([move_key(x) for x in ('hiddenpowerfire', 'Hidden Power', 'return102')], ['hiddenpower', 'hiddenpower', 'return'])


class OwnMoveStateTests(unittest.TestCase):
    def assert_matches_carry(self, lines, current, *, skip=(), simulator_revision=None):
        got = states(lines, current, simulator_revision)
        want = carry(lines, current, simulator_revision)
        for (name, _), row, pp in zip(TEAM, current['side']['pokemon'], want):
            if name.casefold() in skip:continue
            s = got[name.casefold()]
            by_key = dict(zip([move_key(m) for m in s.moves], s.pp))
            self.assertEqual([by_key[move_key(m)] for m in row['moves']] + [0] * (4 - len(row['moves'])), pp, name)

    def test_incremental_prefixes_rewinds_and_invalid_suffix(self):
        history = OwnMoveHistory(pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=None)
        opening = request('Snorlax')
        switch = request('Gengar', rqid=2)
        prefix = START + (line(opening),)
        charges = ('|-ability|p2a: Absol|Pressure', '|move|p1a: Snorlax|Body Slam|p2a: Absol',
                   '|switch|p1a: Gengar|Gengar, L80|300/300')
        branch = prefix + charges + (line(switch),)
        no_charge = prefix + charges[-1:] + (line(switch),)
        for lines, pkt in ((prefix, opening), (branch, switch), (branch, switch), (no_charge, switch), (prefix, opening)):
            self.assertEqual(history.states(lines, pkt, maximum_pp=MAX.get),
                             own_move_states(lines, pkt, maximum_pp=MAX.get, pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=None))
        with self.assertRaises(ValueError):
            history.states(prefix + charges + ('|request|{',), switch, maximum_pp=MAX.get)
        self.assertEqual(history.states(branch, switch, maximum_pp=MAX.get),
                         own_move_states(branch, switch, maximum_pp=MAX.get, pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=None))
        known = {row.ident: row for row in history.states(branch, switch, maximum_pp=MAX.get)}
        self.assertEqual(known['snorlax'].pp[0], 22)

    def test_never_sent_out_is_full_and_labels_canonical(self):
        r1 = request('Snorlax', rqid=1)
        got = states(START, r1)
        self.assertEqual(got['zapdos'].moves, ('thunderbolt', 'hiddenpowerice', 'return', 'toxic'))
        self.assertEqual(got['zapdos'].pp, (24, 24, 32, 16))
        self.assertEqual(got['gengar'].moves[1], 'hiddenpowerfire')
        self.assertEqual(got['snorlax'].pp, (24, 16, 16, 16))
        self.assert_matches_carry(START, r1)

    def test_snapshot_then_public_charges_pressure_sleep_talk_struggle(self):
        r1 = request('Snorlax', rqid=1)
        lines = START + (line(r1), '|move|p1a: Snorlax|Body Slam|p2a: Absol', '|turn|2')
        r2 = request('Snorlax', {'bodyslam': 23}, rqid=2)
        lines += (line(r2), '|-ability|p2a: Absol|Pressure',
                  # Pressure public: a foe-targeted move costs 2 even with a blank wire target; Curse/Rest never pressured.
                  '|move|p1a: Snorlax|Body Slam||[still]', '|move|p1a: Snorlax|Curse|p1a: Snorlax', '|turn|3',
                  '|move|p1a: Snorlax|Rest|p1a: Snorlax', '|-status|p1a: Snorlax|slp|[from] move: Rest', '|turn|4',
                  '|cant|p1a: Snorlax|slp', '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax',
                  '|move|p1a: Snorlax|Body Slam|p2a: Absol|[from]Sleep Talk', '|turn|5',
                  '|move|p1a: Snorlax|Struggle|p2a: Absol', '|turn|6',
                  '|drag|p1a: Gengar|Gengar, L80|300/300', '|turn|7')
        r3 = request('Gengar', rqid=3)
        # Snorlax (benched by Whirlwind, no later request): 23 - 2 (Body Slam vs public Pressure) = 21; Curse 15; Rest 15;
        # the called Body Slam and Struggle uncharged. Sleep Talk 15 at f76228a1; 14 at 24c80eef, where Sleep Talk also
        # pays Pressure's extra PP for the called foe-targeted Body Slam.
        for revision, sleep_talk in ((APRIL, 15), (DECEMBER, 14)):
            with self.subTest(revision=revision):
                got = states(lines, r3, revision)
                self.assertEqual(got['snorlax'].reason, '')
                self.assertIsNotNone(got['snorlax'].pp)
                self.assertEqual(dict(zip(got['snorlax'].moves, got['snorlax'].pp)),
                                 {'bodyslam': 21, 'rest': 15, 'sleeptalk': sleep_talk, 'curse': 15})
                self.assert_matches_carry(lines, r3, simulator_revision=revision)

    def test_typed_hidden_power_charges_the_generic_key(self):
        r1 = request('Snorlax', rqid=1)
        lines = START + (line(r1), '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|2')
        r2 = request('Gengar', rqid=2)
        lines += (line(r2), '|move|p1a: Gengar|Hidden Power|p2a: Absol', '|turn|3', '|drag|p1a: Starmie|Starmie, L80|300/300')
        r3 = request('Starmie', rqid=3)
        got = states(lines, r3)
        # Hidden Power at Absol (Pressure through the species) costs 2 on the generic key.
        self.assertEqual(dict(zip(got['gengar'].moves, got['gengar'].pp))['hiddenpowerfire'], 22)
        self.assert_matches_carry(lines, r3)

    def test_spite_and_leppa_make_that_mons_pp_unknown_only(self):
        r1 = request('Snorlax', rqid=1)
        for event in ('|-activate|p1a: Snorlax|move: Spite|Body Slam|4', '|-enditem|p1a: Snorlax|Leppa Berry|[eat]'):
            lines = START + (line(r1), event, '|turn|2')
            r2 = request('Snorlax', {'bodyslam': 20}, rqid=2)
            got = states(lines + (line(r2), '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|3'), request('Gengar', rqid=3))
            # A later exact request snapshot restates it; benched right after it, the snapshot holds.
            self.assertEqual(got['snorlax'].pp[0], 20)
            got = states(lines + ('|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|3'), request('Gengar', rqid=3))
            self.assertIsNone(got['snorlax'].pp)
            self.assertEqual(got['snorlax'].reason, 'OWN_PP_NONMOVE_CHANGE_UNAVAILABLE')
            self.assertEqual(got['snorlax'].moves, ('bodyslam', 'rest', 'sleeptalk', 'curse'))
            self.assertIsNotNone(got['gengar'].pp)

    def test_transformed_active_reads_the_real_set_and_its_base_pp(self):
        r1 = request('Snorlax', rqid=1)
        lines = START + (line(r1), '|switch|p1a: Ditto|Ditto, L80|300/300', '|turn|2')
        r2 = request('Ditto', rqid=2)
        lines += (line(r2), '|move|p1a: Ditto|Transform|p2a: Absol', '|-transform|p1a: Ditto|p2a: Absol', '|turn|3')
        copied = ('swordsdance', 'shadowball', 'bodyslam', 'protect')
        r3 = request('Ditto', {m: 5 for m in copied}, rqid=3, active_moves=copied)
        got = states(lines, r3)
        self.assertEqual(got['ditto'].moves, ('transform',))
        self.assertEqual(got['ditto'].pp, (14,))   # Transform at Absol: Pressure through the species, cost 2
        # After switch-out the base ledger is restored (own_pp_carry agrees for every member then).
        lines += (line(r3), '|switch|p1a: Snorlax|Snorlax, L80|400/400', '|turn|4')
        r4 = request('Snorlax', rqid=4)
        got = states(lines, r4)
        self.assertEqual((got['ditto'].moves, got['ditto'].pp), (('transform',), (14,)))
        self.assert_matches_carry(lines, r4)

    def test_transformed_without_history_is_unknown(self):
        copied = ('swordsdance', 'shadowball', 'bodyslam', 'protect')
        r = request('Ditto', {m: 5 for m in copied}, rqid=9, active_moves=copied)
        lines = ('|start', '|switch|p1a: Ditto|Ditto, L80|300/300', '|-transform|p1a: Ditto|p2a: Absol', line(r))
        got = {s.ident: s for s in own_move_states(lines, r, maximum_pp=maximum, pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=None)}
        # The only request postdates Ditto's -transform, so it lists the copies: the real set is unknown (never the
        # copies), and the PP with it; the other members' sets are read from that request.
        self.assertEqual((got['ditto'].moves, got['ditto'].pp, got['ditto'].reason), ((), None, 'OWN_REAL_MOVESET_UNAVAILABLE'))
        self.assertEqual(got['snorlax'].moves, ('bodyslam', 'rest', 'sleeptalk', 'curse'))

    def test_fainted_member_and_forced_switch_request(self):
        r1 = request('Snorlax', rqid=1)
        lines = START + (line(r1), '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|2')
        r2 = request('Gengar', rqid=2)
        lines += (line(r2), '|move|p1a: Gengar|Thunderbolt|p2a: Absol', '|move|p2a: Absol|Shadow Ball|p1a: Gengar',
                  '|-damage|p1a: Gengar|0 fnt', '|faint|p1a: Gengar')
        forced = request(None, rqid=3, force=True, fainted=('Gengar',))
        lines += (line(forced), '|switch|p1a: Starmie|Starmie, L80|300/300', '|turn|3')
        r4 = request('Starmie', rqid=4, fainted=('Gengar',))
        got = states(lines, r4)
        self.assertEqual(dict(zip(got['gengar'].moves, got['gengar'].pp))['thunderbolt'], 22)   # at Absol: cost 2
        self.assert_matches_carry(lines, r4)

    def test_unannounced_pressure_through_the_species(self):
        # The live-law gate's case (2026-12-06, coupled game 900006): our Explosion into a foe whose every set has
        # Pressure, which Gen 3 never announces, then the user faints; Showdown charged 2 (8 -> 6) and no later request
        # shows that mon active. A foe that may lack Pressure (Aerodactyl: Pressure or Rock Head) costs 1 until announced.
        for foe, expected in (('Mewtwo', 6), ('Deoxys-Attack', 6), ('Aerodactyl', 7), ('Snorlax', 7)):
            with self.subTest(foe=foe):
                r1 = request('Snorlax', rqid=1)
                lines = START + (line(r1), '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|2')
                r2 = request('Gengar', rqid=2)
                lines += (line(r2), f'|switch|p2a: {foe}|{foe}, L70|100/100', '|move|p1a: Gengar|Explosion|p2a: ' + foe,
                          '|-damage|p2a: ' + foe + '|0 fnt', '|faint|p1a: Gengar', '|faint|p2a: ' + foe)
                forced = request(None, rqid=3, force=True, fainted=('Gengar',))
                lines += (line(forced), '|switch|p1a: Starmie|Starmie, L80|300/300', '|turn|3')
                r4 = request('Starmie', rqid=4, fainted=('Gengar',))
                got = states(lines, r4)
                self.assertEqual(dict(zip(got['gengar'].moves, got['gengar'].pp))['explosion'], expected)
                self.assert_matches_carry(lines, r4)
        # An announced Pressure (Aerodactyl's) costs 2 from the announcement.
        r1 = request('Snorlax', rqid=1)
        lines = START + (line(r1), '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|2')
        r2 = request('Gengar', rqid=2)
        lines += (line(r2), '|switch|p2a: Aerodactyl|Aerodactyl, L70|100/100', '|-ability|p2a: Aerodactyl|Pressure',
                  '|move|p1a: Gengar|Explosion|p2a: Aerodactyl', '|faint|p1a: Gengar')
        forced = request(None, rqid=3, force=True, fainted=('Gengar',))
        lines += (line(forced), '|switch|p1a: Starmie|Starmie, L80|300/300', '|turn|3')
        got = states(lines, request('Starmie', rqid=4, fainted=('Gengar',)))
        self.assertEqual(dict(zip(got['gengar'].moves, got['gengar'].pp))['explosion'], 6)

    def test_incomplete_history_refuses_every_member(self):
        r = request('Snorlax', rqid=1)
        got = own_move_states((line(r),), r, maximum_pp=maximum, pressure_species=APRIL_PRESSURE_SPECIES, simulator_revision=None)
        self.assertTrue(all(s.pp is None and s.reason == 'OWN_PP_COMPLETE_UNIQUE_START_HISTORY_REQUIRED' for s in got))
        self.assertEqual(got[0].moves, ('bodyslam', 'rest', 'sleeptalk', 'curse'))


def _sleep_talk_then(*leave):
    """Snorlax Rests, then Sleep Talk calls a move into the Pressure foe Absol; `leave` ends that turn."""
    r1 = request('Snorlax', rqid=1)
    lines = START + (line(r1), '|move|p1a: Snorlax|Rest|p1a: Snorlax', '|-status|p1a: Snorlax|slp|[from] move: Rest',
                     '|turn|2')
    r2 = request('Snorlax', {'rest': 15}, rqid=2)
    return lines + (line(r2), '|cant|p1a: Snorlax|slp', '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax') + leave


class SleepTalkPressureRevisionTests(unittest.TestCase):
    """Rule: at 24c80eef a foe-targeted move CALLED by Sleep Talk into Pressure charges Sleep Talk one extra PP; at
    f76228a1 it charges nothing. The own ledger shows it only for a member that leaves before its next request."""

    def _check(self, lines, current, expected_sleep_talk):
        for revision, sleep_talk in expected_sleep_talk:
            with self.subTest(revision=revision):
                got = states(lines, current, revision)
                self.assertEqual(got['snorlax'].reason, '')
                self.assertIsNotNone(got['snorlax'].pp)
                self.assertEqual(dict(zip(got['snorlax'].moves, got['snorlax'].pp))['sleeptalk'], sleep_talk)
                OwnMoveStateTests.assert_matches_carry(self, lines, current, simulator_revision=revision)

    def test_dragged_out_by_roar_after_a_called_foe_move(self):
        lines = _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from]Sleep Talk',
                                 '|move|p2a: Absol|Roar|p1a: Snorlax', '|drag|p1a: Gengar|Gengar, L80|300/300', '|turn|3')
        self._check(lines, request('Gengar', rqid=3), ((APRIL, 15), (DECEMBER, 14)))

    def test_dragged_out_by_whirlwind_with_the_new_called_move_spelling(self):
        lines = _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from] move: Sleep Talk',
                                 '|move|p2a: Absol|Whirlwind|p1a: Snorlax', '|drag|p1a: Starmie|Starmie, L80|300/300',
                                 '|turn|3')
        self._check(lines, request('Starmie', rqid=3), ((APRIL, 15), (DECEMBER, 14)))

    def test_called_baton_pass_is_never_charged_extra(self):
        # The one Baton Pass path that leaves before the next request: Sleep Talk calls it. It targets the user, so
        # neither revision charges Pressure's extra PP.
        lines = _sleep_talk_then('|move|p1a: Snorlax|Baton Pass|p1a: Snorlax|[from]Sleep Talk',
                                 '|switch|p1a: Gengar|Gengar, L80|300/300', '|turn|3')
        self._check(lines, request('Gengar', rqid=3), ((APRIL, 15), (DECEMBER, 15)))

    def test_active_member_is_overwritten_by_its_next_request(self):
        lines = _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from]Sleep Talk', '|turn|3')
        self._check(lines, request('Snorlax', {'rest': 15, 'sleeptalk': 13}, rqid=3), ((APRIL, 13), (DECEMBER, 13)))

    def test_missing_revision_refuses_at_the_dependent_charge_only(self):
        from pokezero.belief import SimulatorRevisionError

        lines = _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from]Sleep Talk',
                                 '|move|p2a: Absol|Roar|p1a: Snorlax', '|drag|p1a: Gengar|Gengar, L80|300/300', '|turn|3')
        r3 = request('Gengar', rqid=3)
        got = states(lines, r3)
        self.assertEqual({row.reason for row in got.values()}, {'OWN_PP_SIMULATOR_REVISION_REQUIRED'})
        self.assertEqual({row.pp for row in got.values()}, {None})
        with self.assertRaisesRegex(SimulatorRevisionError, 'OWN_PP_SIMULATOR_REVISION_REQUIRED'):
            carry(lines, r3)
        # A called move that targets the user depends on no revision, so nothing refuses.
        self_targeted = _sleep_talk_then('|move|p1a: Snorlax|Curse|p1a: Snorlax|[from]Sleep Talk',
                                         '|move|p2a: Absol|Roar|p1a: Snorlax', '|drag|p1a: Gengar|Gengar, L80|300/300',
                                         '|turn|3')
        got = states(self_targeted, r3)
        self.assertEqual(got['snorlax'].reason, '')
        self.assertEqual(dict(zip(got['snorlax'].moves, got['snorlax'].pp))['sleeptalk'], 15)
        carry(self_targeted, r3)

    def test_unregistered_revision_refuses_at_construction(self):
        from pokezero.belief import SimulatorRevisionError

        for revision in ('0' * 40, DECEMBER[:8], DECEMBER.encode()):
            with self.subTest(revision=revision):
                with self.assertRaises(SimulatorRevisionError):
                    OwnMoveHistory(simulator_revision=revision, pressure_species=APRIL_PRESSURE_SPECIES)
                with self.assertRaises(SimulatorRevisionError):
                    carry(START, request('Snorlax', rqid=1), revision)


class SleepTalkCallerValueTests(unittest.TestCase):
    """December's Sleep Talk caller extra on the December line form (`[from] move: Sleep Talk`), checked against the
    registry's own value names. A reader that compares the rule with a value the registry no longer has (a stale name
    from before a rename) silently never charges the extra. Mutants of own_moves and own_pp_carry that compare with the
    stale name must fail the December check."""

    STALE = 'pp_bearing_caller'

    def lines(self):
        return _sleep_talk_then('|move|p1a: Snorlax|Body Slam|p2a: Absol|[from] move: Sleep Talk',
                                '|move|p2a: Absol|Whirlwind|p1a: Snorlax', '|drag|p1a: Starmie|Starmie, L80|300/300',
                                '|turn|3'), request('Starmie', rqid=3)

    def own_moves_sleep_talk(self, module, revision):
        lines, current = self.lines()
        rows = {r.ident: r for r in module.own_move_states(tuple(lines) + (line(current),), current, maximum_pp=maximum,
                                                            pressure_species=APRIL_PRESSURE_SPECIES,
                                                            simulator_revision=revision)}
        return dict(zip(rows['snorlax'].moves, rows['snorlax'].pp))['sleeptalk']

    def carry_sleep_talk(self, function, revision):
        lines, current = self.lines()
        rows = function(tuple(lines) + (line(current),), current, MAX, simulator_revision=revision,
                        pressure_species=APRIL_PRESSURE_SPECIES)
        return rows[0][dict(TEAM)['Snorlax'].index('sleeptalk')]

    def test_the_readers_compare_with_a_value_the_registry_has(self):
        from pokezero import replay_rules
        self.assertIn('charged_to_pp_bearing_caller', replay_rules.SPECS['pressure_extra_pp'].choices)
        self.assertNotIn(self.STALE, replay_rules.SPECS['pressure_extra_pp'].choices)
        from pokezero import own_moves
        from gpu_engine.phase_d_constructor_rules import own_pp_carry
        for revision, expected in ((APRIL, 15), (DECEMBER, 14)):
            with self.subTest(revision=revision[:8]):
                self.assertEqual(self.own_moves_sleep_talk(own_moves, revision), expected)
                self.assertEqual(self.carry_sleep_talk(own_pp_carry, revision), expected)

    def test_a_reader_comparing_with_a_stale_value_name_fails(self):
        import importlib.util
        import inspect
        from pokezero import own_moves
        from gpu_engine import phase_d_constructor_rules
        for module, quote in ((own_moves, '"'), (phase_d_constructor_rules, "'")):
            source = inspect.getsource(module)
            current = f'{quote}charged_to_pp_bearing_caller{quote}'
            self.assertEqual(source.count(current), 1, module.__name__)
            spec = importlib.util.spec_from_loader(f'{module.__name__}_stale', loader=None)
            mutant = importlib.util.module_from_spec(spec)
            mutant.__package__ = module.__package__
            exec(compile(source.replace(current, f'{quote}{self.STALE}{quote}'), f'<{module.__name__} stale>', 'exec'),
                 mutant.__dict__)
            got = (self.own_moves_sleep_talk(mutant, DECEMBER) if module is own_moves
                   else self.carry_sleep_talk(mutant.own_pp_carry, DECEMBER))
            with self.subTest(mutant=module.__name__):
                self.assertNotEqual(got, 14)


class PursuitInterceptTests(unittest.TestCase):
    """Our Pursuit hitting a switching foe. December prints the intercept as `|move|..|Pursuit|..|[from] Pursuit` and
    charges the user's own Pursuit 1 PP plus Pressure's extra. The user is dragged out before any request can show that
    PP, so its PP comes from the history alone."""

    LINES = {
        'spaced': '|move|p1a: Tyranitar|Pursuit|p2a: {foe}|[from] Pursuit',
        'unspaced': '|move|p1a: Tyranitar|Pursuit|p2a: {foe}|[from]Pursuit',
    }
    TEAM = (('Tyranitar', ('pursuit', 'rockslide', 'earthquake', 'dragondance')),) + TEAM[1:]
    MAX = dict(MAX, pursuit=32, rockslide=16, earthquake=16, dragondance=32)

    def request(self, active, pp=None, rqid=1):
        rows = []
        for name, moves in self.TEAM:
            rows.append({'ident': f'p1: {name}', 'details': f'{name}, L80', 'condition': '300/300', 'active': name == active,
                         'moves': list(moves), 'baseAbility': 'none', 'item': 'leftovers'})
        moves = dict(self.TEAM)[active]
        return {'rqid': rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': rows},
                'active': [{'moves': [{'move': m, 'id': move_key(m), 'pp': (pp or {}).get(m, self.MAX[move_key(m)]),
                                       'maxpp': self.MAX[move_key(m)]} for m in moves]}]}

    def history(self, foe, form):
        """Tyranitar intercepts the switching foe; the next foe Roars it out before any request shows Tyranitar active."""
        start = ('|player|p1|Us||', '|player|p2|Them||', '|gen|3', '|tier|[Gen 3] Random Battle', '|start',
                 '|switch|p1a: Tyranitar|Tyranitar, L80|300/300', f'|switch|p2a: {foe}|{foe}, L80|100/100', '|turn|1')
        lines = start + (line(self.request('Tyranitar')),
                         self.LINES[form].format(foe=foe), f'|-damage|p2a: {foe}|60/100',
                         '|switch|p2a: Skarmory|Skarmory, L80|100/100',
                         '|move|p2a: Skarmory|Roar|p1a: Tyranitar', '|drag|p1a: Gengar|Gengar, L80|300/300', '|turn|2')
        return lines, self.request('Gengar', rqid=2)

    def pursuit_pp(self, module, foe, form):
        lines, current = self.history(foe, form)
        rows = {s.ident: s for s in module.own_move_states(lines + (line(current),), current, maximum_pp=self.MAX.get,
                                                           pressure_species=APRIL_PRESSURE_SPECIES,
                                                           simulator_revision=DECEMBER)}
        state = rows['tyranitar']
        return state.reason, (dict(zip(map(move_key, state.moves), state.pp))['pursuit'] if state.pp is not None else None)

    CASES = (('Absol', 30), ('Alakazam', 31))   # Absol: always Pressure in the bound source; Alakazam: no Pressure

    def test_the_intercept_is_the_users_own_paid_pursuit(self):
        from pokezero import own_moves
        from gpu_engine.phase_d_constructor_rules import own_pp_carry
        for foe, expected in self.CASES:
            for form in self.LINES:
                with self.subTest(foe=foe, form=form):
                    self.assertEqual(self.pursuit_pp(own_moves, foe, form), ('', expected))
                    lines, current = self.history(foe, form)
                    carried = own_pp_carry(lines + (line(current),), current, self.MAX, simulator_revision=DECEMBER,
                                           pressure_species=APRIL_PRESSURE_SPECIES)
                    self.assertEqual(carried[0][0], expected)

    def test_the_check_catches_a_reader_that_charges_nothing_or_ignores_pressure(self):
        """Mutants of own_moves, each built from its source: the intercept charged nothing, or charged 1 ignoring
        Pressure. The test above must tell each from the reader."""
        import importlib.util
        import inspect
        from pokezero import own_moves
        source = inspect.getsource(own_moves)
        exemption = 'if caller is not None and not (caller == "pursuit" and move == "pursuit"):'
        cost = 'cost = 1 + int(abilities.foe_has_pressure() and move not in _NEVER_PRESSURED_POOL_MOVES)'
        self.assertEqual((source.count(exemption), source.count(cost)), (1, 1))
        mutants = {
            'charge 0': source.replace(exemption, 'if caller == "pursuit":\n                    continue\n                ' + exemption),
            'pressure ignored': source.replace(cost, 'cost = 1 + int(caller is None and abilities.foe_has_pressure() and '
                                                     'move not in _NEVER_PRESSURED_POOL_MOVES)'),
        }
        for name, text in mutants.items():
            spec = importlib.util.spec_from_loader(f'pokezero._own_moves_{name.replace(" ", "_")}', loader=None)
            module = importlib.util.module_from_spec(spec)
            module.__package__ = 'pokezero'
            exec(compile(text, f'<own_moves mutant: {name}>', 'exec'), module.__dict__)
            got = {foe: self.pursuit_pp(module, foe, 'spaced') for foe, _ in self.CASES}
            with self.subTest(mutant=name):
                self.assertNotEqual(got, {foe: ('', expected) for foe, expected in self.CASES})


class PressureSpeciesSourceTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SHOWDOWN_ROOT'), 'needs the April source')
    def test_the_april_sources_always_pressure_species(self):
        from pokezero.randbat import load_gen3_randbat_source_cached
        source = load_gen3_randbat_source_cached(os.environ.get('SHOWDOWN_ROOT') or os.environ['POKEZERO_SHOWDOWN_ROOT'])
        self.assertEqual(source.metadata.source_hash, 'f5a5265143d423af')
        self.assertEqual(pressure_species(source), APRIL_PRESSURE_SPECIES)
        self.assertIs(pressure_species(source), pressure_species(source))   # cached per source

    def test_the_set_follows_the_source_it_is_given(self):
        from types import SimpleNamespace as NS
        pressure, rock_head = NS(ability='Pressure'), NS(ability='Rock Head')
        source = NS(universes={'absol': NS(variants=(pressure, pressure)), 'aerodactyl': NS(variants=(pressure, rock_head)),
                               'snorlax': NS(variants=())})
        self.assertEqual(pressure_species(source), frozenset({'absol'}))
        tables = NS(species_names=('', 'Deoxys-Attack', 'Aerodactyl'), variants=((), (pressure,), (pressure, rock_head)))
        self.assertEqual(pressure_species(tables), frozenset({'deoxysattack'}))
        with self.assertRaises(TypeError):
            pressure_species(object())

    def test_no_reader_has_a_default_species_list(self):
        import inspect
        from gpu_engine.phase_d_constructor_rules import own_pp_carry
        from pokezero.own_moves import switch_in_ability
        for function, name in ((own_move_states, 'pressure_species'), (own_pp_carry, 'pressure_species'),
                               (switch_in_ability, 'pressure_species'), (OwnMoveHistory.__init__, 'pressure_species')):
            parameter = inspect.signature(function).parameters[name]
            self.assertIs(parameter.default, inspect.Parameter.empty, function.__qualname__)
            self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY, function.__qualname__)
        with self.assertRaises(TypeError):
            OwnMoveHistory(pressure_species={'absol'}, simulator_revision=None)   # a mutable set is not a bound source's frozenset
        from pokezero import own_moves
        self.assertFalse(hasattr(own_moves, 'PRESSURE_SPECIES'))   # no module-level list to fall back to


if __name__ == '__main__':
    unittest.main()
