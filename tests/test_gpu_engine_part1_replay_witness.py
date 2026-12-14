"""Behavioural witness for the part-1 replayed rules, on battles the simulator itself plays at both revisions.

Each case plays fresh Gen 3 battles (tests/replay_rule_part1_battles.cjs) on the April checkout
(POKEZERO_SHOWDOWN_ROOT, f76228a1) and on the December checkout (POKEZERO_ENGINE_SHOWDOWN_ROOT, 24c80eef). Each reader
then folds that checkout's own protocol, bound to the revision production derives from the checkout
(public_moves.checkout_simulator_revision). It is compared with what the simulator itself reports afterwards: the PP in
the owner's later request, or the turn the Encore ends. Nothing is fed to a reader that already carries the answer.
In the PP case, Snorlax is dragged out before any request can show its charged PP. Encore prefixes stop before its end.

pressure_extra_pp: the public belief ledger (pokezero.belief), our own PP history (pokezero.own_moves), the
constructor's own PP carry (phase_d_constructor_rules.own_pp_carry), the device public PP ledger
(public_moves.record_move) and the device move hook (engine_device_public_hooks.move).
encore_without_queued_move: the protocol world's Encore support (phase_d_protocol_world._encore_facts, encore_support).

It runs only where both checkouts and Node are present (the held runner): POKEZERO_PART1_WITNESS=1.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / 'replay_rule_part1_battles.cjs'
APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
ROOTS = {APRIL: os.environ.get('POKEZERO_SHOWDOWN_ROOT'), DECEMBER: os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')}
ENABLED = os.environ.get('POKEZERO_PART1_WITNESS') == '1'
NODE = os.environ.get('A_NODE') or shutil.which('node')
PP_BATTLES = int(os.environ.get('POKEZERO_PART1_PP_BATTLES', '60'))
ENCORE_BATTLES = int(os.environ.get('POKEZERO_PART1_ENCORE_BATTLES', '120'))
MAX_PP = {'sleeptalk': 16, 'bodyslam': 24, 'rest': 16, 'splash': 64}
_PLAYED = {}


def channel(log, side):
    """One side's view of the full log: a |split|<side> block's owner line for that side, its public line otherwise."""
    out, i = [], 0
    while i < len(log):
        line = log[i]
        if line.startswith('|split|'):
            out.append(log[i + 1] if line[7:] == side else log[i + 2])
            i += 3
        else:
            out.append(line)
            i += 1
    return out


def history(battle, side, upto):
    """The side's channel with its |request| lines in place, through its request number `upto` (0-based)."""
    log, requests = battle['log'], battle['requests'][side][:upto + 1]
    out, start = [], 0
    for item in requests:
        out += channel(log[start:item['at']], side)
        out.append('|request|' + json.dumps(item['request']))
        start = item['at']
    return out


def play(revision, scenario, count):
    key = (revision, scenario)
    if key not in _PLAYED:
        root = ROOTS[revision]
        from gpu_engine.public_moves import checkout_simulator_revision
        if checkout_simulator_revision(root) != revision:
            raise AssertionError(f'{root} is not the {revision[:8]} checkout')
        done = subprocess.run([NODE, str(DRIVER), root, scenario, str(count)], check=True, capture_output=True,
                              text=True, timeout=900)
        _PLAYED[key] = json.loads(done.stdout)['battles']
    return _PLAYED[key]


_SOURCES = {}


def bound_source(revision):
    """The set source bound to this checkout: the April source (f5a5265143d423af) and the December search table pin."""
    if revision not in _SOURCES:
        from pokezero.search_tables import load_source
        _SOURCES[revision] = load_source('pinned' if revision == APRIL else 'sets-24c80eef', ROOTS[revision])
    return _SOURCES[revision]


def world_revision(revision):
    """The revision production binds a reader to for this checkout's protocol."""
    from gpu_engine.public_moves import checkout_simulator_revision
    return checkout_simulator_revision(ROOTS[revision])


def sleep_talk_battles(revision):
    """(battle, called move, Showdown's Sleep Talk PP after the call) for each battle that reached the case."""
    out = []
    for battle in play(revision, 'sleep_talk_pressure', PP_BATTLES):
        lines = channel(battle['log'], 'p1')
        called = [l for l in lines if l.startswith('|move|p1a: Snorlax|') and 'Sleep Talk' in l.split('|', 5)[-1]
                  and '[from]' in l]
        dragged = any(l.startswith('|drag|p1a: ') for l in lines)
        requests = battle['requests']['p1']
        if len(called) != 1 or not dragged or len(requests) < 4:
            continue
        final = requests[3]['request']
        if not final.get('active') or not final['side']['pokemon'][0]['ident'].endswith('Snorlax'):
            continue
        pp = {m['id']: m['pp'] for m in final['active'][0]['moves']}
        out.append((battle, called[0].split('|')[3], pp['sleeptalk']))
    return out


@unittest.skipUnless(ENABLED and NODE and all(ROOTS.values()), 'needs both simulator checkouts and Node (held runner)')
class SleepTalkPressureWitness(unittest.TestCase):
    """pressure_extra_pp on the simulator's own Sleep Talk into a silent Pressure, at both revisions."""

    def cases(self, revision):
        cases = sleep_talk_battles(revision)
        self.assertGreaterEqual(len(cases), 10, f'too few battles reached the case at {revision[:8]}')
        called = {move for _, move, _ in cases}
        self.assertTrue({'Body Slam', 'Rest'} <= called, called)
        return cases

    def test_the_simulators_own_charge_differs_between_the_revisions(self):
        """The witness separates the revisions: a called Body Slam costs Sleep Talk 2 at December, 1 at April."""
        for revision, body_slam in ((APRIL, 15), (DECEMBER, 14)):
            for _, move, pp in self.cases(revision):
                self.assertEqual(pp, body_slam if move == 'Body Slam' else 15, (revision[:8], move))

    def test_own_pp_history_and_carry_match_the_later_request(self):
        from pokezero.own_moves import move_key, own_move_states, pressure_species
        from gpu_engine.phase_d_constructor_rules import own_pp_carry
        for revision in (APRIL, DECEMBER):
            bound = world_revision(revision)
            for battle, move, truth in self.cases(revision):
                with self.subTest(revision=revision[:8], move=move):
                    lines = history(battle, 'p1', 2)        # through the request after the drag (the dragged-in member active)
                    current = json.loads(lines[-1][len('|request|'):])
                    species = pressure_species(bound_source(revision))
                    rows = {s.ident: s for s in own_move_states(lines, current, maximum_pp=MAX_PP.get,
                                                                 pressure_species=species, simulator_revision=bound)}
                    snorlax = rows['snorlax']
                    self.assertEqual(snorlax.reason, '')
                    self.assertEqual(dict(zip(map(move_key, snorlax.moves), snorlax.pp))['sleeptalk'], truth)
                    carried = own_pp_carry(lines, current, MAX_PP, simulator_revision=bound, pressure_species=species)
                    party = [r['ident'].split(': ')[1] for r in current['side']['pokemon']]
                    self.assertEqual(carried[party.index('Snorlax')][0], truth)

    def test_the_public_belief_ledger_matches_the_later_request(self):
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import _public_event_from_line
        for revision in (APRIL, DECEMBER):
            bound = world_revision(revision)
            for battle, move, truth in self.cases(revision):
                with self.subTest(revision=revision[:8], move=move):
                    # The Pressure holder's own channel: it knows its own Pressure (Gen 3 announces it to the owner only).
                    lines = channel(battle['log'][:battle['requests']['p2'][2]['at']], 'p2')
                    engine = PublicBattleBeliefEngine.from_events([_public_event_from_line(l) for l in lines],
                                                                  simulator_revision=bound)
                    snorlax = next(b for b in engine.snapshot().sides['p1'] if b.species == 'Snorlax')
                    self.assertEqual(MAX_PP['sleeptalk'] - dict(snorlax.move_uses).get('sleeptalk', 0), truth)


def encore_battles(revision, scenario):
    """(prefix lines, Showdown's remaining count) for every prefix of an Encore that is still active: after k residuals
    since the start, the remaining count is the residuals until its end minus k."""
    out = []
    for battle in play(revision, scenario, ENCORE_BATTLES):
        lines = channel(battle['log'], 'p1')
        start = next((i for i, l in enumerate(lines) if l.startswith('|-start|p2a: ') and l.endswith('|Encore')), None)
        end = next((i for i, l in enumerate(lines) if l.startswith('|-end|p2a: ') and l.split('|')[3] == 'Encore'), None)
        if start is None or end is None:
            continue
        upkeeps = [i for i, l in enumerate(lines) if l == '|upkeep' and i > start]
        total = sum(1 for i in upkeeps if i > end) and sum(1 for i in upkeeps if i < end) + 1
        if not total:
            continue
        for k in range(total):
            cut = start + 1 if k == 0 else upkeeps[k - 1] + 1
            out.append((lines[:cut], total - k, k))
    return out


@unittest.skipUnless(ENABLED and NODE and all(ROOTS.values()), 'needs both simulator checkouts and Node (held runner)')
class EncoreWitness(unittest.TestCase):
    """encore_without_queued_move on the simulator's own Encore, target acted first or still queued, at both revisions."""

    def test_the_protocol_worlds_support_holds_every_remaining_count_and_no_other(self):
        from gpu_engine import phase_d_protocol_world as protocol
        seen = {}
        for revision in (APRIL, DECEMBER):
            bound = world_revision(revision)
            for scenario, acted in (('encore_target_acted', 1), ('encore_target_queued', 0)):
                cases = encore_battles(revision, scenario)
                self.assertGreaterEqual(len(cases), 40, (revision[:8], scenario))
                observed, supports = {}, {}
                for lines, remaining, k in cases:
                    facts = protocol._encore_facts(lines)[1]
                    self.assertEqual(facts, (k, acted), (revision[:8], scenario))
                    support = protocol.encore_support(*facts, simulator_revision=bound)
                    with self.subTest(revision=revision[:8], scenario=scenario, k=k, remaining=remaining):
                        self.assertIn(remaining, support)
                    observed.setdefault(k, set()).add(remaining)
                    supports[k] = set(support)
                # Tight at the start: every count the support admits occurs.
                self.assertEqual(observed[0], supports[0], (revision[:8], scenario))
                seen[revision, scenario] = sorted(observed[0])
        # The witness separates the revisions: only April adds the turn when the target had already acted.
        self.assertEqual(seen[APRIL, 'encore_target_acted'], [4, 5, 6, 7])
        self.assertEqual(seen[DECEMBER, 'encore_target_acted'], [3, 4, 5, 6])
        self.assertEqual(seen[APRIL, 'encore_target_queued'], [3, 4, 5, 6])
        self.assertEqual(seen[DECEMBER, 'encore_target_queued'], [3, 4, 5, 6])


def _snorlax_moves(battle):
    """Snorlax's move lines on the Pressure holder's channel up to its drag: (move key, caller key or None, foe-targeted
    wire target), and whether that channel shows the holder's Pressure."""
    from gpu_engine.public_moves import lexical_move_tags
    from pokezero.belief import _called_move_source
    from pokezero.dex import normalize_id
    lines = channel(battle['log'][:battle['requests']['p2'][2]['at']], 'p2')
    pressure = any(l.startswith('|-ability|p2a: Dusclops|Pressure') for l in lines)
    out = []
    for l in lines:
        if l.startswith('|move|p1a: Snorlax|'):
            parts = l.split('|')
            out.append((normalize_id(parts[3]), _called_move_source(l), l, lexical_move_tags(l),
                        1 if parts[4].startswith('p2a') else 0 if parts[4].startswith('p1a') else -1))
    return out, pressure


@unittest.skipUnless(ENABLED and NODE and all(ROOTS.values()), 'needs both simulator checkouts and Node (held runner)')
class DevicePressureWitness(unittest.TestCase):
    """The device public PP ledger and the device move hook on the same battles."""

    def test_the_device_public_pp_ledger_matches_the_later_request(self):
        import test_gpu_engine_public_pp_simulator_revision as base
        base.PublicPpSimulatorRevisionTests.setUpClass()
        fixture = base.PublicPpSimulatorRevisionTests('test_rule_is_bound_static_and_outside_the_leaves_and_binding')
        p = fixture.p
        for revision in (APRIL, DECEMBER):
            catalog = p.compile_moves(fixture.host, fixture.dex, fixture.vocab, simulator_revision=world_revision(revision))
            tables = catalog.device
            for battle, move, truth in sleep_talk_battles(revision):
                with self.subTest(revision=revision[:8], move=move):
                    moves, pressure = _snorlax_moves(battle)
                    self.assertTrue(pressure)
                    state, beliefs, mons = fixture.initial(tables)
                    for key, _, line, (caller, has_from), wire in moves:
                        result = p.record_move(state, beliefs, mons, tables, fixture.host.device, side=0, slot=0,
                            encounter=1, move_id=catalog.move_id(key), caller=caller, has_from=has_from,
                            opposing_pressure=pressure, wire_target_side=wire)
                        self.assertTrue(bool(result.admitted[0]), line)
                        state, beliefs = result.state, result.beliefs
                    ids = state.move_ids[0, 0, 0].tolist();uses = state.uses[0, 0, 0].tolist()
                    self.assertEqual(MAX_PP['sleeptalk'] - uses[ids.index(catalog.move_id('sleeptalk'))], truth)

    def test_the_device_move_hook_matches_the_later_request(self):
        """The hook mirrors the engine's own battle, whose rules are December's (replay_rules.engine_rules). Its April
        lane binds the hook to the April record in place of the engine binding; the expected values stay the April
        simulator's own."""
        from copy import deepcopy
        from unittest.mock import patch
        import jax
        import jax.numpy as j
        from pokezero import replay_rules
        from gpu_engine import engine_device_observation as obs, engine_device_public_hooks as h, engine_device_trackers as tr
        from gpu_engine.state import empty_state
        import test_gpu_engine_device_observation as fixtures
        fixtures.DeviceObservationTests.setUpClass()
        fixture = fixtures.DeviceObservationTests()
        meta = deepcopy(fixture.metadata)
        names = ['_none', 'sleeptalk', 'bodyslam', 'rest', 'struggle']
        meta['vocabulary']['moves'] = names
        tables = obs.compile_tables(meta, catalog=fixture.catalog)
        self.assertEqual(replay_rules.engine_rules().revision, DECEMBER)
        for revision in (APRIL, DECEMBER):
            cases = sleep_talk_battles(revision)
            b = len(cases)
            sequences = [_snorlax_moves(battle)[0] for battle, _, _ in cases]
            self.assertEqual({len(s) for s in sequences}, {3})
            steps = [[names.index(seq[i][0]) for seq in sequences] for i in range(3)]
            state = empty_state(b)._replace(done=j.zeros(b, bool), species=j.full((b, 2, 6), 2, j.int32),
                hp=j.full((b, 2, 6), 100, j.int32), max_hp=j.full((b, 2, 6), 100, j.int32),
                level=j.full((b, 2, 6), 80, j.int32), ability=j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(2))

            def write(state):
                c = h.initialize(state, tables.belief)
                first, caller, called = (j.asarray(x, j.int32) for x in steps)
                c = h.move(c, state, 1, first, j.ones(b, bool), pp_use=True)
                c = h.move(c, state, 1, caller, j.ones(b, bool), pp_use=True)
                c = h.move(c, state, 1, called, j.ones(b, bool), pp_use=False, count_turn=False, caller_move=caller)
                return tr.readout(c.trackers, j.zeros(b, j.int32))
            binding = replay_rules.described_rules(revision)
            with patch.object(h, 'engine_rules', lambda: binding):
                observer = jax.jit(write)(state)
            got = [MAX_PP['sleeptalk'] - int(n) for n in observer.move_pp_used[:, 0, 1].tolist()]
            self.assertEqual(got, [truth for _, _, truth in cases], revision[:8])



@unittest.skipUnless(ENABLED and all(ROOTS.values()), 'needs both simulator checkouts (held runner)')
class PressureSpeciesWitness(unittest.TestCase):
    """own_moves.pressure_species follows the bound set source; reports whether April's and December's sets differ."""

    def test_each_checkouts_always_pressure_species(self):
        from pokezero.own_moves import pressure_species
        from test_own_moves import APRIL_PRESSURE_SPECIES
        april, december = (pressure_species(bound_source(r)) for r in (APRIL, DECEMBER))
        self.assertEqual(april, APRIL_PRESSURE_SPECIES)
        report = dict(april=sorted(april), december=sorted(december), only_april=sorted(april - december),
                      only_december=sorted(december - april))
        out = os.environ.get('HELD_OUT')
        if out:
            Path(out, 'pressure_species.json').write_text(json.dumps(report, indent=1))
        print('PRESSURE_SPECIES', json.dumps(report))
        self.assertIn('dusclops', december)

    def test_aerodactyl_follows_each_pins_own_sets(self):
        """Possible Pressure (some set has it) differs between the pins: Aerodactyl has a Pressure set at April and none at
        December. pressure_species is the always-Pressure set, so Aerodactyl is in it at neither pin. Each pin's own
        sets decide that, read from its bound source."""
        from pokezero.dex import normalize_id
        from pokezero.own_moves import pressure_species

        def possible(source):
            return {key for key, universe in source.universes.items()
                    if any(normalize_id(v.ability or '') == 'pressure' for v in universe.variants)}
        april, december = bound_source(APRIL), bound_source(DECEMBER)
        self.assertIn('aerodactyl', possible(april))
        self.assertNotIn('aerodactyl', possible(december))
        self.assertEqual(len(possible(april)), 16)
        self.assertEqual(len(possible(december)), 15)
        for source in (april, december):
            self.assertNotIn('aerodactyl', pressure_species(source))
            self.assertLessEqual(pressure_species(source), possible(source))
        self.assertEqual(possible(december), set(pressure_species(december)))   # at December, possible == always


if __name__ == '__main__':
    unittest.main()
