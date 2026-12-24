"""Readers of Truant's state and of an infatuation's source, witnessed against both simulator revisions.

Each reader reads the world's rule from the replay-rule registry (``truant_state``) or holds no rule of its own
(``hazard_ko_source_cleanup``). The witness, tests/truant_two_state_witness.cjs, runs authored Gen 3 Custom Game
battles (tests/fixtures/truant_two_state/scenarios.json) at the April checkout (POKEZERO_SHOWDOWN_ROOT, f76228a1) and
the December checkout (POKEZERO_ENGINE_SHOWDOWN_ROOT, 24c80eef). It records the spectator protocol and the
simulator's own state after every choice. Every expected value below is the simulator's: the protocol line that
shows whether a Truant holder's next move attempt loafed, or the state it held. Nothing here derives a phase.

A reader BINDS where its value equals the simulator's, and REFUSES by name where it cannot know it. At December a
Trace copy taken after the residual holds Truant's clock and no volatile: it acts whatever its clock says, and the
public lines cannot show the clock its next residual flips (truant_repeat_residual_faint).
"""
from __future__ import annotations

import ast
from dataclasses import replace
import functools
import importlib
import json
import os
from pathlib import Path
import subprocess
import unittest

from pokezero import replay_rules as rr
from tests import part3_kernel_engine as K
from tests import replay_rule_witness as W

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCENARIOS = HERE / 'fixtures' / 'truant_two_state' / 'scenarios.json'
WITNESS = HERE / 'truant_two_state_witness.cjs'
APRIL, DECEMBER = rr.CHAMPION_REVISION, rr.SUCCESSOR_REVISION
REVISIONS = (APRIL, DECEMBER)
SLOTS = ('p1', 'p2')


def _root(revision):
    raw = os.environ.get('POKEZERO_SHOWDOWN_ROOT' if revision == APRIL else 'POKEZERO_ENGINE_SHOWDOWN_ROOT', '').strip()
    return Path(raw) if raw else None


def _have(revision):
    root = _root(revision)
    return root is not None and (root / 'dist' / 'sim' / 'battle.js').is_file()


@functools.lru_cache(maxsize=None)
def witness(revision):
    """{scenario name: run} at that checkout; the checkout must be exactly that revision."""
    from pokezero.local_showdown import checkout_simulator_revision
    root = _root(revision)
    if checkout_simulator_revision(root) != revision:
        raise AssertionError(f'the checkout at {root} is not {revision[:8]}')
    out = subprocess.run(['node', str(WITNESS), str(root), str(SCENARIOS)], capture_output=True, text=True,
                         check=True, timeout=600)
    runs = {run['name']: run for run in json.loads(out.stdout)['scenarios']}
    for run in runs.values():
        errors = [b['error'] for b in run['boundaries'] if b['error']]
        if errors:
            raise AssertionError(f"{run['name']} at {revision[:8]}: {errors}")
    return runs


def family(revision, name):
    kinds = {row['name']: row['family'] for row in json.loads(SCENARIOS.read_text())}
    return [run for key, run in witness(revision).items() if kinds[key] == name]


def active(boundary, side):
    index = boundary['sides'][side]['active']
    return boundary['sides'][side]['mons'][index] if index >= 0 else None


def next_truant_check(run, i, side):
    """True: the holder's next move attempt after boundary i loafed (Truant's cant); False: it moved; None: no attempt
    by this active before the next boundary, or one stopped earlier (sleep, flinch...)."""
    boundary = run['boundaries'][i]
    request = boundary['sides'][side]['request']
    if i + 1 >= len(run['boundaries']) or request is None or request['wait'] or request['force_switch']:
        return None
    mon = active(boundary, side)
    if mon is None or mon['ability'] != 'truant':
        return None
    tag = f'p{side + 1}a: '
    for line in run['spectator'][boundary['lines']:run['boundaries'][i + 1]['lines']]:
        parts = line.split('|')
        if len(parts) < 3 or not parts[2].startswith(tag):
            continue
        if parts[1] in ('switch', 'drag', 'faint'):
            return None
        if parts[1] == 'cant':
            return True if 'ability: Truant' in line else None
        if parts[1] == 'move' and not any(p.startswith('[from]') for p in parts[4:]):
            return False
    return None


def _revision_keyword(world):
    return {} if world is None else {'simulator_revision': world}


def parser_phases(run, simulator_revision):
    """The production parser fed the spectator stream, snapshotted at every boundary."""
    from pokezero.showdown import _ReplayParser
    # Without a revision the parser is built exactly as a caller that names none builds it.
    parser = _ReplayParser('witness', complete_prefix=True, **_revision_keyword(simulator_revision))
    out, fed = [], 0
    for boundary in run['boundaries']:
        parser.feed(run['spectator'][fed:boundary['lines']])
        fed = boundary['lines']
        out.append(parser.snapshot())
    return out


def truant_rows(revision):
    """(run, boundary index, side, observed next check, native clock, native volatile) for every holder check."""
    rows = []
    for run in family(revision, 'truant'):
        for i, boundary in enumerate(run['boundaries']):
            for side in (0, 1):
                observed = next_truant_check(run, i, side)
                if observed is not None:
                    mon = active(boundary, side)
                    rows.append((run, i, side, observed, bool(mon['truant_turn']), mon['truant_volatile']))
    return rows


def _skip_without_checkouts():
    return unittest.skipUnless(all(_have(r) for r in REVISIONS), 'needs the April and December simulator checkouts')


@_skip_without_checkouts()
class WitnessTests(unittest.TestCase):
    def test_the_witness_reaches_both_outcomes_and_the_december_split(self):
        for revision in REVISIONS:
            rows = truant_rows(revision)
            self.assertEqual({row[3] for row in rows}, {True, False}, revision)
        april = truant_rows(APRIL)
        self.assertFalse(any(volatile for *_, volatile in april), 'April keeps no Truant volatile')
        self.assertTrue(all(observed == clock for _, _, _, observed, clock, _ in april), 'April checks the clock')
        december = truant_rows(DECEMBER)
        self.assertTrue(all(observed == volatile for _, _, _, observed, _, volatile in december), 'December checks the volatile')
        split = [(run['name'], i) for run, i, _, _, clock, volatile in december if clock != volatile]
        self.assertIn(('truant_repeat_residual_faint', 3), split)


@_skip_without_checkouts()
class ChampionParserTests(unittest.TestCase):
    """showdown._ReplayParser: the champion route's observation and every route's public Truant phase."""

    def check(self, revision, parser_revision):
        wrong, known = [], 0
        for run in family(revision, 'truant'):
            snapshots = parser_phases(run, parser_revision)
            for i in range(len(run['boundaries'])):
                for side in (0, 1):
                    observed = next_truant_check(run, i, side)
                    if observed is None:
                        continue
                    phase = snapshots[i].truant_phase.get(SLOTS[side])
                    if phase is not None:
                        known += 1
                        if phase != observed:
                            wrong.append((run['name'], i, SLOTS[side], phase, observed))
        return wrong, known

    def test_the_parser_is_the_simulators_next_check_or_unknown_at_each_revision(self):
        for revision in REVISIONS:
            wrong, known = self.check(revision, revision)
            self.assertEqual(wrong, [], revision)
            self.assertGreater(known, 10, revision)

    def test_april_and_no_revision_read_every_stream_as_the_parser_did_before(self):
        # Nothing the April champion is shown changes: the April rule and no revision both take the parser's earlier
        # reading, at every boundary of every stream from either simulator.
        for revision in REVISIONS:
            for run in family(revision, 'truant'):
                legacy = [s.truant_phase for s in parser_phases(run, None)]
                self.assertEqual([s.truant_phase for s in parser_phases(run, APRIL)], legacy, (revision[:8], run['name']))
        # Without the December revision the December stream is read as April's, and that reading is wrong there.
        self.assertIn(('truant_repeat_residual_faint', 4, 'p1', True, False), self.check(DECEMBER, None)[0])

    def test_the_december_stream_read_with_the_april_rule_is_wrong(self):
        # The reader as it stood: a move anchor on a Trace copy taken after the residual was read as the clock.
        wrong, _ = self.check(DECEMBER, APRIL)
        self.assertIn(('truant_repeat_residual_faint', 4, 'p1', True, False), wrong)

    def test_the_parser_reads_the_rule_once_from_the_registry_and_keeps_no_copy(self):
        source = (ROOT / 'src/pokezero/showdown.py').read_text()
        self.assertEqual(source.count('return described_rules(simulator_revision)'), 1)
        self.assertEqual(source.count('self._replay_rules = _world_replay_rules(simulator_revision)'), 1)
        self.assertEqual(source.count('self._replay_rules.truant_state'), 1)


@_skip_without_checkouts()
class EngineWorldTests(unittest.TestCase):
    """engine_world: the poke-engine world of the local and search routes holds one Truant volatile."""

    def decide(self, phase, revision, *, proxy=False):
        from pokezero import engine_world
        return engine_world._truant_volatile_decision({'truantPhase': phase}, proxy, holder=True,
            replay_rules=engine_world._world_replay_rules(revision), slot='p1')

    def test_binds_the_simulators_check_or_refuses_by_name(self):
        from pokezero.engine_world import EngineWorldUnsupported
        for revision in REVISIONS:
            refused = bound = 0
            for run in family(revision, 'truant'):
                snapshots = parser_phases(run, revision)
                for i, boundary in enumerate(run['boundaries']):
                    for side in (0, 1):
                        observed = next_truant_check(run, i, side)
                        if observed is None:
                            continue
                        mon = active(boundary, side)
                        # local_showdown's payload copies the parser's phase (truantPhase); engine_search's proxy is
                        # empty unless the world's rule is clock_only.
                        phase = snapshots[i].truant_phase.get(SLOTS[side])
                        split = revision == DECEMBER and bool(mon['truant_turn']) != mon['truant_volatile']
                        if phase is None and revision == DECEMBER:
                            with self.assertRaises(EngineWorldUnsupported) as caught:
                                self.decide(phase, revision)
                            self.assertEqual(caught.exception.reason, 'truant_phase_unknown')
                            refused += 1
                            continue
                        self.assertFalse(split, (run['name'], i, side))
                        if phase is not None:
                            self.assertEqual(self.decide(phase, revision), observed, (run['name'], i, side))
                            bound += 1
            self.assertGreater(bound, 10, revision)
            if revision == DECEMBER:
                self.assertGreater(refused, 0)

    def test_every_december_split_is_refused(self):
        from pokezero.engine_world import EngineWorldUnsupported
        splits = 0
        for run in family(DECEMBER, 'truant'):
            snapshots = parser_phases(run, DECEMBER)
            for i, boundary in enumerate(run['boundaries']):
                for side in (0, 1):
                    mon = active(boundary, side)
                    if mon is None or mon['ability'] != 'truant' or bool(mon['truant_turn']) == mon['truant_volatile']:
                        continue
                    if boundary['sides'][side]['request'] is None or mon['hp'] <= 0:
                        continue
                    splits += 1
                    with self.assertRaises(EngineWorldUnsupported):
                        self.decide(snapshots[i].truant_phase.get(SLOTS[side]), DECEMBER)
        self.assertGreater(splits, 0)

    def test_april_keeps_the_legacy_proxy_for_an_unknown_phase(self):
        self.assertIs(self.decide(None, APRIL, proxy=True), True)
        self.assertIs(self.decide(None, APRIL, proxy=False), False)

    def test_no_revision_keeps_the_legacy_proxy(self):
        self.assertIs(self.decide(None, None, proxy=True), True)


class BattleSpecCanonicalRecordTests(unittest.TestCase):
    """battle_spec_from_payload resolves one canonical replay-rule record from replay_rules and simulator_revision."""

    def _fixture(self, p1_species, p1_ability, *, weather=None, truant_phase=None):
        from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo
        from pokezero.env import BattleStartOverride
        from pokezero.gen3_damage import gen3_hp_stat
        from pokezero.showdown_fixture import FixturePokemon, pack_team

        move = MoveInfo(
            id='bodyslam', name='Body Slam', type='normal', category='physical',
            gen3_category='physical', base_power=85, accuracy=100.0, priority=0,
            recoil=False, drain=False, heal=False, status=None, boosts={},
            target='normal', selfdestruct=False, pp=15,
        )
        species = {
            'castform': SpeciesInfo(
                id='castform', name='Castform', types=('normal',),
                base_stats={'hp': 70, 'atk': 70, 'def': 70, 'spa': 70, 'spd': 70, 'spe': 70}, weight_kg=0.8,
            ),
            'slaking': SpeciesInfo(
                id='slaking', name='Slaking', types=('normal',),
                base_stats={'hp': 150, 'atk': 160, 'def': 100, 'spa': 95, 'spd': 65, 'spe': 100}, weight_kg=130.5,
            ),
            'snorlax': SpeciesInfo(
                id='snorlax', name='Snorlax', types=('normal',),
                base_stats={'hp': 160, 'atk': 110, 'def': 65, 'spa': 65, 'spd': 110, 'spe': 30}, weight_kg=460.0,
            ),
        }
        dex = ShowdownDex(moves={'bodyslam': move}, species=species, type_chart={})
        evs = {stat: 85 for stat in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}
        p1_mon = FixturePokemon(species=p1_species, moves=('bodyslam',), ability=p1_ability, item='', level=80, evs=evs)
        p2_mon = FixturePokemon(species='Snorlax', moves=('bodyslam',), ability='Immunity', item='', level=80, evs=evs)
        p1_hp = gen3_hp_stat(int(species[p1_species.lower()].base_stats['hp']), 31, 85, 80)
        p2_hp = gen3_hp_stat(int(species['snorlax'].base_stats['hp']), 31, 85, 80)
        payload = {
            'turn': 4,
            'weather': weather,
            'weatherSetTurn': 1 if weather else None,
            'weatherFromAbility': bool(weather),
            'futureSight': {'p1': 0, 'p2': 0},
            'wishSetTurns': {},
            'leechSeedSourceSides': {},
            'pendingBatonPassSides': [],
            'deferredOpponentActions': {},
            'deferredOpponentActionPriors': {},
            'selfPlayer': 'p1',
            'selfRequestKind': 'move',
            'selfTeamOrder': [p1_species],
            'selfActiveRequestState': {'trapped': False, 'maybeTrapped': False, 'maybeDisabled': False, 'maybeLocked': False},
            'selfBenchedMoveHistory': False,
            'sides': {
                'p1': {
                    'pokemon': [{
                        'species': p1_species,
                        'condition': f'{p1_hp}/{p1_hp}',
                        'active': True,
                        'moves': [{'id': 'bodyslam', 'pp': 15, 'maxpp': 24, 'disabled': False}],
                    }],
                    'boosts': {},
                    'volatiles': [],
                    'materializationBlockers': [],
                    'toxicStage': 0,
                    'truantPhase': truant_phase,
                    'liveTypeOverride': '',
                    'sideConditions': {},
                    'sideConditionSetTurns': {},
                },
                'p2': {
                    'pokemon': [{
                        'species': 'Snorlax',
                        'condition': f'{p2_hp}/{p2_hp}',
                        'active': True,
                    }],
                    'boosts': {},
                    'volatiles': [],
                    'materializationBlockers': [],
                    'toxicStage': 0,
                    'truantPhase': None,
                    'liveTypeOverride': '',
                    'sideConditions': {},
                    'sideConditionSetTurns': {},
                },
            },
        }
        override = BattleStartOverride(
            format_id='gen3customgame',
            player_teams={'p1': pack_team((p1_mon,)), 'p2': pack_team((p2_mon,))},
        )
        return dex, payload, override

    def test_consistent_revision_and_record_bind_castform_by_revision(self):
        from pokezero.engine_world import battle_spec_from_payload
        dex, payload, override = self._fixture('Castform', 'Forecast', weather='rain')
        dec_rules = rr.described_rules(DECEMBER)
        apr_rules = rr.described_rules(APRIL)

        world_dec = battle_spec_from_payload(
            payload, override, dex=dex, simulator_revision=DECEMBER, replay_rules=dec_rules
        )
        self.assertEqual(world_dec.spec.side_one.pokemon[0].types, ('Normal',))

        world_apr = battle_spec_from_payload(
            payload, override, dex=dex, simulator_revision=APRIL, replay_rules=apr_rules
        )
        self.assertEqual(world_apr.spec.side_one.pokemon[0].types, ('Water',))

    def test_consistent_revision_and_record_bind_or_refuse_unknown_truant_holder(self):
        from pokezero.engine_world import EngineWorldUnsupported, battle_spec_from_payload
        dex, payload, override = self._fixture('Slaking', 'Truant', truant_phase=None)
        dec_rules = rr.described_rules(DECEMBER)
        apr_rules = rr.described_rules(APRIL)

        with self.assertRaises(EngineWorldUnsupported) as caught:
            battle_spec_from_payload(
                payload, override, dex=dex, truant_slots=('p1',),
                simulator_revision=DECEMBER, replay_rules=dec_rules,
            )
        self.assertEqual(caught.exception.reason, 'truant_phase_unknown')

        world_apr = battle_spec_from_payload(
            payload, override, dex=dex, truant_slots=('p1',),
            simulator_revision=APRIL, replay_rules=apr_rules,
        )
        self.assertIn('truant', world_apr.spec.side_one.volatile_statuses)

    def test_missing_or_none_revision_or_rules_refuses_by_name(self):
        from pokezero.engine_world import battle_spec_from_payload
        dex, payload, override = self._fixture('Castform', 'Forecast', weather='rain')
        dec_rules = rr.described_rules(DECEMBER)
        missing = None
        for kwargs in ({}, {'simulator_revision': DECEMBER}, {'replay_rules': dec_rules}):
            with self.subTest(omitted=sorted(kwargs)):
                with self.assertRaises(TypeError):
                    battle_spec_from_payload(payload, override, dex=dex, **kwargs)
        for rev, rules in ((missing, dec_rules), (DECEMBER, missing), (missing, missing)):
            with self.subTest(rev=rev, rules=rules):
                with self.assertRaisesRegex(rr.ReplayRuleError, 'REPLAY_RULES_REQUIRED'):
                    battle_spec_from_payload(
                        payload, override, dex=dex, simulator_revision=rev, replay_rules=rules
                    )

    def test_contradictory_aliases_refuse_by_name(self):
        from pokezero.engine_world import battle_spec_from_payload
        dex, payload, override = self._fixture('Castform', 'Forecast', weather='rain')
        for rev, record in (
            (APRIL, rr.described_rules(DECEMBER)),
            (DECEMBER, rr.described_rules(APRIL)),
        ):
            with self.subTest(rev=rev[:8], record=record.revision[:8]):
                with self.assertRaisesRegex(rr.ReplayRuleError, 'REPLAY_RULES_CONFLICT'):
                    battle_spec_from_payload(payload, override, dex=dex, simulator_revision=rev, replay_rules=record)

    def test_forged_replay_rules_refuses_by_name(self):
        from types import SimpleNamespace
        from pokezero.engine_world import (
            _apply_forecast_types,
            _truant_volatile_decision,
            battle_spec_from_payload,
        )
        dex, payload, override = self._fixture('Castform', 'Forecast', weather='rain')
        apr = rr.described_rules(APRIL)
        forged = SimpleNamespace(
            revision=DECEMBER,
            truant_state=apr.truant_state,
            forecast_with_suppressor=apr.forecast_with_suppressor,
        )
        with self.assertRaises(rr.ReplayRuleError):
            battle_spec_from_payload(
                payload, override, dex=dex, simulator_revision=DECEMBER, replay_rules=forged
            )
        with self.assertRaises(rr.ReplayRuleError):
            _truant_volatile_decision({'truantPhase': None}, True, holder=True, replay_rules=forged, slot='p1')
        world = battle_spec_from_payload(
            payload, override, dex=dex, simulator_revision=APRIL, replay_rules=apr
        )
        sides = {'p1': world.spec.side_one, 'p2': world.spec.side_two}
        with self.assertRaises(rr.ReplayRuleError):
            _apply_forecast_types(sides, weather='rain', payload=payload, rules=forged)

    def test_world_battle_spec_refuses_mismatched_state_revisions(self):
        from types import SimpleNamespace
        from pokezero.engine_world import world_battle_spec
        dex, _, override = self._fixture('Castform', 'Forecast', weather='rain')
        for replay_rev, belief_rev in ((APRIL, DECEMBER), (DECEMBER, APRIL)):
            state = SimpleNamespace(
                replay=SimpleNamespace(simulator_revision=replay_rev),
                belief_engine=SimpleNamespace(simulator_revision=belief_rev),
            )
            with self.subTest(replay_rev=replay_rev[:8], belief_rev=belief_rev[:8]):
                with self.assertRaisesRegex(rr.ReplayRuleError, 'STATE_SIMULATOR_REVISION_MISMATCH'):
                    world_battle_spec(state, override, dex=dex)


class RouteBindingTests(unittest.TestCase):
    """Each route hands the world's revision to the reader that reads the rule."""

    def calls(self, path, name):
        tree = ast.parse((ROOT / path).read_text())
        return [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and getattr(node.func, 'id', getattr(node.func, 'attr', None)) == name]

    def keywords(self, call):
        return {k.arg: ast.unparse(k.value) for k in call.keywords}

    def test_local_route_parsers_take_the_env_revision(self):
        calls = self.calls('src/pokezero/local_showdown.py', '_ReplayParser')
        self.assertEqual(len(calls), 3)
        for call in calls:
            self.assertEqual(self.keywords(call).get('simulator_revision'), 'self._simulator_revision')
        source = (ROOT / 'src/pokezero/local_showdown.py').read_text()
        self.assertEqual(source.count('"truantPhase": replay.truant_phase.get(player),'), 1)

    def test_champion_route_parser_takes_the_contracts_world(self):
        calls = self.calls('src/pokezero/live_protocol_actor.py', '_ReplayParser')
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.keywords(calls[0]).get('simulator_revision'), 'world_rules(contract).revision')

    def test_search_routes_build_worlds_with_the_belief_engines_revision(self):
        source = (ROOT / 'src/pokezero/engine_world.py').read_text()
        # world_battle_spec reads the belief engine's revision once, checks the replay's against it, and passes that one
        # revision with its record: no second read, no permissive default.
        self.assertEqual(source.count('belief_rev = getattr(getattr(state, "belief_engine", None), "simulator_revision", None)'), 1)
        self.assertEqual(source.count('simulator_revision=belief_rev,'), 1)
        self.assertEqual(source.count('replay_rules=_world_replay_rules(belief_rev),'), 1)
        self.assertIn('STATE_SIMULATOR_REVISION_MISMATCH', source)
        self.assertEqual(source.count('return described_rules(simulator_revision)'), 1)
        # informed_policy takes the adapter's proxy and world_battle_spec; it has no Truant decision of its own.
        policy = (ROOT / 'src/pokezero/informed_policy.py').read_text()
        self.assertIn('adapter._truant_loaf_slots(context)', policy)
        self.assertNotIn('truantPhase', policy)
        self.assertNotIn('truant_state', policy)

    def test_protocol_world_spec_takes_the_belief_engines_revision(self):
        calls = self.calls('gpu_engine/phase_d_protocol_world.py', 'battle_spec_from_payload')
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.keywords(calls[0]).get('simulator_revision'), 'state.belief_engine.simulator_revision')


@_skip_without_checkouts()
class LocalReplayTruantBindingTests(unittest.TestCase):
    """Behavioural checks of LocalShowdownEnv on truant_repeat_residual_faint across reset, incremental replay,
    snapshot restoration and synthetic scenario materialization at both simulator revisions."""

    @staticmethod
    def _scenario():
        rows = json.loads(SCENARIOS.read_text())
        return next(row for row in rows if row['name'] == 'truant_repeat_residual_faint')

    @classmethod
    def _override(cls):
        from pokezero.env import BattleStartOverride
        from pokezero.showdown_fixture import FixturePokemon, pack_team

        row = cls._scenario()
        teams = {}
        authored = {}
        for slot, team in zip(('p1', 'p2'), row['teams']):
            authored[slot] = tuple(m['species'] for m in team)
            mons = tuple(
                FixturePokemon(
                    species=m['species'],
                    moves=tuple(m['moves']),
                    ability=m['ability'],
                    item=m['item'],
                    level=int(m['level']),
                )
                for m in team
            )
            teams[slot] = pack_team(mons)
        return BattleStartOverride(format_id='gen3customgame', player_teams=teams), row['script'], authored

    @staticmethod
    def _action_for_choice(env, player, choice, authored):
        from pokezero.showdown import showdown_choice_for_action

        state = env._state_for_player(player)
        live_choice = choice
        if choice.startswith('switch '):
            # Scenarios name party members by original authored 1-based position (see truant_two_state_witness.cjs).
            target_species = authored[player][int(choice.split()[1]) - 1]
            live_slot = next(
                i + 1 for i, mon in enumerate(state.self_team) if mon.species == target_species
            )
            live_choice = f'switch {live_slot}'
        for idx, legal in enumerate(state.legal_action_mask):
            if legal and showdown_choice_for_action(state, idx) == live_choice:
                return idx
        raise AssertionError(f'choice {live_choice!r} (authored {choice!r}) not legal for {player}')

    @classmethod
    def _step_pair(cls, env, pair, authored):
        actions = {}
        requested = env.requested_players()
        for slot, choice in zip(('p1', 'p2'), pair):
            if choice:
                assert slot in requested, f'{slot} expected to be requested before {choice!r} (got {requested})'
                actions[slot] = cls._action_for_choice(env, slot, choice, authored)
        return env.step(actions)

    def _assert_turn4_boundary(self, env, revision, override, dex):
        from pokezero.engine_world import EngineWorldUnsupported, world_battle_spec
        from pokezero.local_showdown import _public_materialization_payload

        env._sync_incremental_state()
        snap = env._parser.snapshot()
        self.assertEqual(env._parser.simulator_revision, revision)
        self.assertEqual(snap.simulator_revision, revision)
        self.assertEqual(snap.traced_ability.get('p1'), 'truant')

        mat = env.public_materialization_state('p1')
        payload = _public_materialization_payload(mat)
        phase = payload['sides']['p1']['truantPhase']
        self.assertEqual(phase, snap.truant_phase.get('p1'))

        if revision == DECEMBER:
            # Post-upkeep Trace act on turn 3 must not anchor the clock: no false loaf assertion at turn 4.
            self.assertIsNone(phase)
            with self.assertRaises(EngineWorldUnsupported) as caught:
                world_battle_spec(mat, override, dex=dex)
            self.assertEqual(caught.exception.reason, 'truant_phase_unknown')
        else:
            # Under April the parser's clock is the champion's: Gardevoir re-entered as a post-residual faint
            # replacement, so the turn-4 flip is skipped and the phase stays False (acts). The April simulator agrees:
            # its own turn-4 line is Gardevoir's move, with no Truant loaf (recorded at f76228a1 on this scenario,
            # seed 17).
            self.assertIs(phase, False)
            world = world_battle_spec(mat, override, dex=dex)
            self.assertNotIn('truant', world.spec.side_one.volatile_statuses)

    def test_reset_and_incremental_replay_bind_truant_phase_by_revision(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv

        override, script, authored = self._override()
        for revision in REVISIONS:
            root = _root(revision)
            dex = load_showdown_dex_cached(root)
            config = LocalShowdownConfig(showdown_root=root, set_belief_source=False)
            with self.subTest(revision=revision[:8]), LocalShowdownEnv(config) as env:
                self.assertEqual(env._parser.simulator_revision, revision)
                # Run twice on the same env to exercise both initial and warm-reset _ReplayParser constructions.
                for run_index in range(2):
                    env.reset_with_start_override(seed=17 + run_index, start_override=override)
                    self.assertEqual(env._parser.simulator_revision, revision)
                    for step_idx in range(4):
                        self._step_pair(env, script[step_idx], authored)
                    self._assert_turn4_boundary(env, revision, override, dex)
                    before = len(env.protocol_lines)
                    self._step_pair(env, script[4], authored)
                    turn4_lines = env.protocol_lines[before:]
                    loafed = any(
                        line.startswith('|cant|p1a: Gardevoir|') and 'ability: Truant' in line
                        for line in turn4_lines
                    )
                    moved = any(
                        line.startswith('|move|p1a: Gardevoir|Psychic|')
                        for line in turn4_lines
                    )
                    # Both simulators move Gardevoir on turn 4 (no Truant loaf): the revisions differ in what the
                    # parser may assert at the boundary, not in this battle's outcome.
                    self.assertFalse(loafed)
                    self.assertTrue(moved)

    def test_snapshot_restoration_preserves_truant_unsynced_across_turn_3(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv

        override, script, authored = self._override()
        for revision in REVISIONS:
            root = _root(revision)
            dex = load_showdown_dex_cached(root)
            config = LocalShowdownConfig(showdown_root=root, set_belief_source=False)
            with (
                self.subTest(revision=revision[:8]),
                LocalShowdownEnv(config) as source,
                LocalShowdownEnv(config) as restored,
            ):
                source.reset_with_start_override(seed=29, start_override=override)
                for step_idx in range(3):
                    self._step_pair(source, script[step_idx], authored)
                # Snapshot right at turn 3, after Gardevoir's post-upkeep Trace copy.
                turn3_snapshot = source.snapshot()
                self.assertEqual(turn3_snapshot.replay.simulator_revision, revision)
                if revision == DECEMBER:
                    self.assertIn('p1', turn3_snapshot.replay.truant_unsynced)
                else:
                    self.assertNotIn('p1', turn3_snapshot.replay.truant_unsynced)

                restored.reset_with_start_override(seed=99, start_override=override)
                restored.restore(turn3_snapshot)
                self.assertEqual(restored._parser.simulator_revision, revision)
                self._step_pair(restored, script[3], authored)
                self._assert_turn4_boundary(restored, revision, override, dex)

                # Turn-4 snapshot restoration also preserves the bound revision and phase.
                turn4_snapshot = restored.snapshot()
                with LocalShowdownEnv(config) as restored_turn4:
                    restored_turn4.reset_with_start_override(seed=101, start_override=override)
                    restored_turn4.restore(turn4_snapshot)
                    self._assert_turn4_boundary(restored_turn4, revision, override, dex)

    def test_synthetic_scenario_parser_binds_env_revision(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv

        override, script, authored = self._override()
        for revision in REVISIONS:
            root = _root(revision)
            dex = load_showdown_dex_cached(root)
            config = LocalShowdownConfig(showdown_root=root, set_belief_source=False)
            with self.subTest(revision=revision[:8]), LocalShowdownEnv(config) as env:
                env.reset_with_start_override(seed=41, start_override=override)
                initial = env.snapshot().bridge_snapshot['battle']
                scenario_state = {
                    'turn': 1,
                    'field': {'weather': 'sandstorm', 'turnsRemaining': 5, 'permanent': False},
                    'sides': {
                        side_id: {
                            'activeSlot': 0,
                            'pokemon': [
                                {
                                    'slot': slot,
                                    'hp': mon['maxhp'],
                                    'moves': [{'id': m['id'], 'pp': m['pp']} for m in mon['moveSlots']],
                                }
                                for slot, mon in enumerate(initial['sides'][side_index]['pokemon'])
                            ],
                        }
                        for side_index, side_id in enumerate(('p1', 'p2'))
                    },
                }
                env.materialize_scenario_state(scenario_state=scenario_state)
                self.assertEqual(env._parser.simulator_revision, revision)
                # Step the repeat-Trace sequence live through the scenario-materialized parser.
                for step_idx in range(4):
                    self._step_pair(env, script[step_idx], authored)
                self._assert_turn4_boundary(env, revision, override, dex)


class EngineSearchProxyTests(unittest.TestCase):
    """engine_search._truant_loaf_slots: the acted-last-round proxy is the world's Truant only under clock_only."""

    def context(self, revision):
        from types import SimpleNamespace
        materialization = SimpleNamespace(belief_engine=SimpleNamespace(simulator_revision=revision))
        metadata = {'self_team': [{'active': True, 'ability': 'Truant'}]}
        return SimpleNamespace(public_materialization_state=materialization, trajectory=object(), decision_round_index=2,
                               player_id='p1', observation=SimpleNamespace(metadata=metadata))

    def slots(self, revision):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pokezero import engine_search
        rounds = {1: SimpleNamespace(actions={'p1': SimpleNamespace(kind='move')})}
        policy = engine_search.EngineMctsPolicy.__new__(engine_search.EngineMctsPolicy)
        with patch.object(engine_search, 'public_action_rounds_from_trajectory_metadata', return_value=rounds):
            return engine_search.EngineMctsPolicy._truant_loaf_slots(policy, self.context(revision))

    def test_proxy_only_where_the_rule_is_clock_only(self):
        self.assertEqual(self.slots(APRIL), ('p1',))
        self.assertEqual(self.slots(DECEMBER), ())
        self.assertEqual(self.slots(None), ('p1',))   # no revision: as before


def _future_fixture(ability_holder=True, clock=False, held=False, side=0):
    from test_gpu_engine_future_state import fixture
    data, metadata = fixture()
    if ability_holder:
        data['ability'][side][0] = 1
        data['base_ability'][side][0] = 1
    data['truant_loaf'][side][0] = clock
    data['volatile'][side][0] = 256 if held else 0
    return data, metadata


@_skip_without_checkouts()
class FutureStateTests(unittest.TestCase):
    """future_state: the engine's state as one native Truant volatile."""

    def prepare(self, revision, clock, held):
        from gpu_engine import future_state as f
        data, metadata = _future_fixture(clock=clock, held=held)
        expected, gaps, *_ = f._prepare(f._sample(data, None), metadata, truant_rules=rr.described_rules(revision))
        if gaps:
            return tuple(g.code for g in gaps)
        return 'truant' in expected['side_one']['volatile_statuses']

    def test_native_truant_is_the_simulators_check_or_a_named_refusal(self):
        for revision in REVISIONS:
            for run, i, side, observed, clock, volatile in truant_rows(revision):
                # The engine's TRUANT bit is the simulator's volatile; April keeps none.
                got = self.prepare(revision, clock, volatile)
                if revision == DECEMBER and clock != volatile:
                    self.assertEqual(got, ('TRUANT_CLOCK_VOLATILE_SPLIT',), (run['name'], i))
                else:
                    self.assertIs(got, observed, (revision[:8], run['name'], i))

    def test_the_december_split_read_with_the_april_rule_is_wrong(self):
        # The reader as it stood mapped the clock (with the bit) to the native volatile: it loafs where December acts.
        rows = [r for r in truant_rows(DECEMBER) if r[4] != r[5]]
        self.assertTrue(rows)
        for run, i, side, observed, clock, volatile in rows:
            self.assertIsNot(self.prepare(APRIL, clock, volatile), observed)

    def test_the_engine_binding_is_the_default(self):
        from gpu_engine import future_state as f
        data, metadata = _future_fixture(clock=True, held=False)
        data = f._sample(data, None)
        self.assertTrue(f._prepare(data, metadata)[1])
        self.assertEqual(f._prepare(data, metadata)[1], f._prepare(data, metadata, truant_rules=rr.engine_rules())[1])


@_skip_without_checkouts()
class DecemberDefectTests(unittest.TestCase):
    """The readers as they stood at 7b8b6c40 (parts 1 to 3 integrated) on the simulator-witnessed December case, through
    the entry points they had then: each of these fails there."""

    def test_parser_is_not_wrong_on_the_december_repeat_trace(self):
        run = witness(DECEMBER)['truant_repeat_residual_faint']
        snapshot = parser_phases(run, DECEMBER)[4]
        self.assertIs(next_truant_check(run, 4, 0), False)        # the simulator acts on turn 4
        self.assertIsNot(snapshot.truant_phase.get('p1'), True)   # the parser stood at True: a loaf

    def test_future_state_does_not_hand_native_a_loaf_where_december_acts(self):
        from gpu_engine import future_state as f
        from test_gpu_engine_future_state import FAKE
        rows = [r for r in truant_rows(DECEMBER) if r[4] != r[5]]
        self.assertTrue(rows)
        for run, i, side, observed, clock, volatile in rows:
            data, metadata = _future_fixture(clock=clock, held=volatile)
            out = f.native_input_from_jax(data, None, metadata, module=FAKE)   # the engine's own binding
            self.assertIsInstance(out, f.Refused, (run['name'], i))
            self.assertIn('TRUANT_CLOCK_VOLATILE_SPLIT', [gap.code for gap in out.gaps])
        for run, i, side, observed, clock, volatile in truant_rows(DECEMBER):
            if clock == volatile:
                data, metadata = _future_fixture(clock=clock, held=volatile)
                out = f.native_input_from_jax(data, None, metadata, module=FAKE)
                self.assertIsInstance(out, f.NativeInput, (run['name'], i))
                self.assertEqual('truant' in out.state.side_one.volatile_statuses, observed, (run['name'], i))

    def test_protocol_world_keeps_the_volatile_and_writes_it_for_our_holder(self):
        # _transform_history: PhaseDWorldTests.test_transform_history_keeps_the_volatile_restore_truant_writes.
        source = (ROOT / 'gpu_engine/phase_d_live_worlds.py').read_text()
        self.assertIn("own['truant_loaf'][own_slot]=loaf\n        if loaf:own['volatile'][own_slot] |= TRUANT", source)

    def test_fresh200_copies_the_december_truant_volatile(self):
        from gpu_engine import fresh200_native_conditions as conditions
        self.assertTrue(any(volatile for *_, volatile in truant_rows(DECEMBER)))
        self.assertIn('truant', conditions.REPRESENTED)
        self.assertEqual(conditions.BITS.get('truant'), 256)

    def test_engine_world_refuses_an_unknown_december_phase_instead_of_the_proxy(self):
        from pokezero import engine_world
        run = witness(DECEMBER)['truant_repeat_residual_faint']
        phase = parser_phases(run, DECEMBER)[4].truant_phase.get('p1')
        self.assertIsNone(phase)
        # The proxy: Gardevoir moved last round, so it would loaf; the simulator acts.
        with self.assertRaises(engine_world.EngineWorldUnsupported):
            engine_world._truant_volatile_decision({'truantPhase': phase}, True, holder=True,
                replay_rules=engine_world._world_replay_rules(DECEMBER), slot='p1')


@_skip_without_checkouts()
class PhaseDWorldTests(unittest.TestCase):
    """phase_d_live_worlds.own_truant_phase on the public port; the device port's Truant fields are the parser's own
    (test_gpu_engine_public_truant_context compares them), read here without a revision rule of their own."""

    def test_own_phase_binds_the_simulators_check_or_refuses_a_traced_holder(self):
        from gpu_engine.phase_d_live_worlds import Refusal, own_truant_phase
        for revision in REVISIONS:
            bound = refused = 0
            for run in family(revision, 'truant'):
                port = parser_phases(run, APRIL)   # the port has no rule: the anchor chronology as April reads it
                for i, boundary in enumerate(run['boundaries']):
                    for side in (0, 1):
                        observed = next_truant_check(run, i, side)
                        if observed is None:
                            continue
                        snapshot = port[i]
                        phase = snapshot.truant_phase.get(SLOTS[side])
                        traced = snapshot.traced_ability.get(SLOTS[side]) == 'truant'
                        mon = active(boundary, side)
                        try:
                            loaf = own_truant_phase(phase is not None, phase is True, traced, revision)
                        except Refusal as error:
                            self.assertIn(error.kind, ('OWN_TRUANT_PHASE_UNAVAILABLE', 'OWN_TRACED_TRUANT_TWO_STATE_UNAVAILABLE'))
                            refused += 1
                            continue
                        bound += 1
                        # One value is written to the clock and the TRUANT volatile: both must be the simulator's.
                        self.assertEqual(loaf, observed, (revision[:8], run['name'], i))
                        if revision == DECEMBER:
                            self.assertEqual((bool(mon['truant_turn']), mon['truant_volatile']), (loaf, loaf))
                        else:
                            self.assertEqual(bool(mon['truant_turn']), loaf)
            self.assertGreater(bound, 5, revision)
            self.assertGreater(refused, 0, revision)

    def test_the_april_rule_would_bind_a_wrong_december_phase(self):
        from gpu_engine.phase_d_live_worlds import Refusal, own_truant_phase
        run = witness(DECEMBER)['truant_repeat_residual_faint']
        snapshot = parser_phases(run, APRIL)[4]
        self.assertEqual(snapshot.traced_ability.get('p1'), 'truant')
        self.assertIs(own_truant_phase(True, snapshot.truant_phase['p1'], True, APRIL), True)
        self.assertIs(next_truant_check(run, 4, 0), False)   # December acts here
        with self.assertRaises(Refusal):
            own_truant_phase(True, snapshot.truant_phase['p1'], True, DECEMBER)

    def test_transform_history_keeps_the_volatile_restore_truant_writes(self):
        import jax
        import numpy as np
        from types import SimpleNamespace
        from gpu_engine import phase_d_protocol_world as protocol
        from gpu_engine.state import TRUANT, empty_state
        vocabulary = {'abilities': ['_none', 'truant'], 'moves': ['_none']}
        for revision in REVISIONS:
            run = witness(revision)['truant_transform']
            for i, boundary in enumerate(run['boundaries']):
                mon = active(boundary, 0)
                if not mon['transformed'] or mon['ability'] != 'truant':
                    continue
                # The copy at a decision request: the simulator's clock and volatile agree at December, so one public
                # phase writes both exactly.
                if revision == DECEMBER:
                    self.assertEqual(bool(mon['truant_turn']), mon['truant_volatile'])
                loaf = bool(mon['truant_turn'])
                state = jax.tree.map(np.asarray, empty_state(1))
                arrays = {k: np.array(v, copy=True) for k, v in state._asdict().items()}
                arrays['transformed'][0, 0] = True
                arrays['ability'][0, 0, 0] = 1
                arrays['hp'][:] = 100
                physical = type(state)(**arrays)
                port = SimpleNamespace(known=np.array([[True, False]]), loaf=np.array([[loaf, False]]))
                detached = SimpleNamespace(public=SimpleNamespace(public_port=port), address=SimpleNamespace(owner=0))
                out = protocol._transform_history(physical, detached, {'vocabulary': vocabulary})
                self.assertEqual(bool(np.asarray(out.truant_loaf)[0, 0, 0]), loaf)
                self.assertEqual(bool(K.exact_int(np.asarray(out.volatile)[0, 0, 0]) & TRUANT), loaf)


@_skip_without_checkouts()
class HypotheticalSpecTests(unittest.TestCase):
    """v5_hypothetical_state.map_spec: a one-state spec's truant volatile is the clock and the volatile together. The
    spec's producer (engine_world) emits one only where the world's clock and its check agree."""

    def test_mapped_clock_and_volatile_are_the_simulators_where_engine_world_binds(self):
        from dataclasses import replace
        import numpy as np
        from pokezero import engine_world
        from gpu_engine import v5_hypothetical_state as mapping
        from gpu_engine.state import TRUANT
        from test_gpu_engine_v5_public_world import TypedMappingTests
        spec, metadata = TypedMappingTests().fixture()
        args = dict(metadata=metadata, seed=7, turn=2, active_turns=(1, 1), happiness=((255,), (255,)),
                    party_order=(tuple(range(6)),) * 2)
        checked = 0
        for revision in REVISIONS:
            for run, i, side, observed, clock, volatile in truant_rows(revision):
                phase = parser_phases(run, revision)[i].truant_phase.get(SLOTS[side])
                try:
                    loafs = engine_world._truant_volatile_decision({'truantPhase': phase}, False, holder=True,
                        replay_rules=engine_world._world_replay_rules(revision), slot='p1')
                except engine_world.EngineWorldUnsupported:
                    continue
                if phase is None:
                    continue   # April's legacy proxy: not the parser's phase
                held = replace(spec, side_one=replace(spec.side_one, volatile_statuses=('truant',) if loafs else ()))
                state = mapping.map_spec(held, **args).state
                mapped = (K.exact_bool(np.asarray(state.truant_loaf)[0, 0, 0]),
                          bool(K.exact_int(np.asarray(state.volatile)[0, 0, 0]) & TRUANT))
                if revision == DECEMBER:
                    self.assertEqual(mapped, (clock, volatile), (run['name'], i))
                else:
                    self.assertEqual(mapped[0], clock, (run['name'], i))
                checked += 1
        self.assertGreater(checked, 10)


@_skip_without_checkouts()
class InfatuationSourceTests(unittest.TestCase):
    """hazard_ko_source_cleanup. The world builders (device_public_world_state, phase_d_live_worlds,
    v5_hypothetical_state) carry the public Attract bit and bind its source with attract_world_source; fresh200 copies
    the simulator's recorded source. At April the source's departure is cleaned at the update after the switch; at
    December the infatuation survives an entrant's Spikes knock-out until the next update."""

    def bound(self, revision):
        import numpy as np
        from gpu_engine import attract_world_source as attract
        from gpu_engine.state import ATTRACT
        rows = []
        for run in family(revision, 'attract'):
            snapshots = parser_phases(run, revision)
            for i, boundary in enumerate(run['boundaries']):
                volatile = np.zeros((1, 2, 6), np.uint32)
                hp = np.zeros((1, 2, 6), np.int32)
                act = np.array([[boundary['sides'][s]['active'] for s in (0, 1)]], np.int32)
                for s in (0, 1):
                    for slot, mon in enumerate(boundary['sides'][s]['mons']):
                        hp[0, s, slot] = mon['hp']
                    if 'attract' in snapshots[i].volatiles.get(SLOTS[s], ()):
                        volatile[0, s, act[0, s]] = ATTRACT   # the public bag the builders read
                try:
                    got = attract.sources(volatile, act, hp)
                except ValueError as error:
                    got = str(error)
                native = {}
                for s in (0, 1):
                    for slot, mon in enumerate(boundary['sides'][s]['mons']):
                        if mon['attract_source'] is not None:
                            native[(s, slot)] = tuple(mon['attract_source'])
                rows.append((run['name'], i, got, native, boundary))
        return rows

    def test_bound_source_is_the_simulators_or_the_world_refuses(self):
        from gpu_engine import attract_world_source as attract
        for revision in REVISIONS:
            refused = bound = 0
            for name, i, got, native, boundary in self.bound(revision):
                if isinstance(got, str):
                    self.assertEqual(got, attract.AMBIGUOUS, (revision[:8], name, i))
                    # Refused only where the simulator's source is not the opposing active.
                    (holder, _), (source_side, source) = next(iter(native.items()))
                    self.assertNotEqual(source, boundary['sides'][source_side]['active'])
                    refused += 1
                    continue
                for (side, slot), (source_side, source) in native.items():
                    self.assertEqual(int(got[0, side, slot]), source, (revision[:8], name, i))
                held = {(s, k) for s in (0, 1) for k in range(6) if got[0, s, k] >= 0}
                self.assertEqual(held, set(native), (revision[:8], name, i))
                bound += len(native)
            self.assertGreater(bound, 0, revision)
            # December holds the bit across the knock-out; April has cleaned it.
            self.assertEqual(refused > 0, revision == DECEMBER, revision)

    def test_fresh200_copies_the_recorded_source_and_the_truant_volatile(self):
        from gpu_engine import fresh200_native_conditions as conditions
        self.assertEqual(conditions.BITS['truant'], 256)
        self.assertIn('truant', conditions.REPRESENTED)
        tree = ast.parse((ROOT / 'gpu_engine/fresh200_native_conditions.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'project_attract_sources')
        code = '\n'.join(ast.unparse(node) for node in function.body[1:])   # without the docstring
        # The recorded source as the simulator holds it: never compared with, or replaced by, the current active.
        self.assertNotIn('active', code)
        self.assertNotIn('revision', code)
        # The native state copied: December holders carry volatiles['truant'], April never does.
        self.assertTrue(any(volatile for *_, volatile in truant_rows(DECEMBER)))
        self.assertFalse(any(volatile for *_, volatile in truant_rows(APRIL)))

    def test_builders_bind_through_attract_world_source_and_hold_no_rule(self):
        for path in ('gpu_engine/device_public_world_state.py', 'gpu_engine/phase_d_live_worlds.py',
                     'gpu_engine/v5_hypothetical_state.py'):
            source = (ROOT / path).read_text()
            self.assertNotIn('attract_source[', source.replace("'attract_source'", ''), path)
            self.assertNotIn('hazard_ko_source_cleanup', source, path)


# ---- hazard_ko_source_cleanup: the two registered revision-invariant sites (data; tests/replay_rule_witness.py runs them)

INVARIANCE = 'attract_sites.invariance.json'
INVARIANCE_SHA256 = '2938f989cc4cd8771bbe88ef28a08da76686afd70bd61050bb165983eff85b46'
CONTROL_OTHER_ACTIVE = 'attract_sites.control.other_active.json'
CONTROL_OTHER_ACTIVE_SHA256 = '833604afacd1843c75c00a8c5c74a516066cf5fc4e6575ddc7b5f0a5faf36c93'
CONTROL_HOLDER_FAINTED = 'attract_sites.control.holder_fainted.json'
CONTROL_HOLDER_FAINTED_SHA256 = '4c28a0036ab9512fa8b36e93df3d61f6e850ed3a9d1411f7a660025d8405f6e8'


def bag_state(active, hp, holder):
    """The engine state a world builder writes from a recorded boundary's public bag: the actives, hp, and the ATTRACT
    bit on the infatuated holder."""
    import jax.numpy as jnp
    from gpu_engine.state import ATTRACT
    from tests.test_gpu_engine_device_public_hooks import state
    s = state(1)
    hp = jnp.asarray([hp], jnp.int32)
    volatile = jnp.zeros((1, 2, 6), jnp.uint32).at[0, holder[0], holder[1]].set(jnp.uint32(ATTRACT))
    return s._replace(active=jnp.asarray([active], jnp.int32), hp=hp, max_hp=jnp.maximum(hp, 1), volatile=volatile)


def build_protocol_world_binding(inputs):
    """(recorded boundary) -> the arguments of phase_d_protocol_world.bind_attract_sources."""
    return dict(args=[bag_state(inputs['active'], inputs['hp'], inputs['holder'])])


def view_attract_sources(state):
    """The part bind_attract_sources decides: every slot's recorded infatuation source."""
    import numpy as np
    return np.asarray(state.attract_source).tolist()


def build_device_attract_bag(inputs):
    """(recorded boundary) -> the arguments of engine_device_public_hooks.derived_volatiles: a fresh carry, the state,
    every lane in use."""
    import jax.numpy as jnp
    from gpu_engine import engine_device_public_hooks as hooks
    from tests.test_gpu_engine_device_public_hooks import tables
    s = bag_state(inputs['active'], inputs['hp'], inputs['holder'])
    return dict(args=[hooks.initialize(s, tables()), s, jnp.ones(1, bool)])


def view_attract_bag(carry):
    """The part derived_volatiles decides here: the public attract bit of every slot."""
    import numpy as np
    from gpu_engine import engine_device_public_hooks as hooks
    return np.asarray(carry.trackers.public_volatiles)[0, :, :, hooks.VOLATILE_NAMES.index('attract')].tolist()


PROTOCOL_SITE, DEVICE_SITE = 'gpu_engine/phase_d_protocol_world.py', 'gpu_engine/engine_device_public_hooks.py'
W.register_builder(PROTOCOL_SITE, 'part3.attract.protocol_world_binding', build_protocol_world_binding)
W.register_view(PROTOCOL_SITE, 'part3.attract.sources', view_attract_sources)
W.register_builder(DEVICE_SITE, 'part3.attract.device_bag', build_device_attract_bag)
W.register_view(DEVICE_SITE, 'part3.attract.bag', view_attract_bag)

_NONE = [-1] * 6


class RevisionInvarianceTests(unittest.TestCase):
    """On a case where the simulators differ (at April the infatuation ends at the Update after Clefable's switch; at
    December it survives Shedinja's Spikes knock-out), each site reads the same public bag at both revisions and gives
    the same output: Skarmory's source is Clefable (slot 0); the bag shows the bit on Skarmory only. Positive controls:
    another living opposing active binds that slot; a fainted holder shows no bit."""

    @W.revision_invariant_witness(PROTOCOL_SITE, callable='gpu_engine.phase_d_protocol_world.bind_attract_sources',
                                  scenario=INVARIANCE, sha256=INVARIANCE_SHA256,
                                  build='part3.attract.protocol_world_binding', view='part3.attract.sources',
                                  expected=[[_NONE, [0] + [-1] * 5]],
                                  control=CONTROL_OTHER_ACTIVE, control_sha256=CONTROL_OTHER_ACTIVE_SHA256,
                                  control_expected=[[_NONE, [2] + [-1] * 5]])
    def test_protocol_world_binding_is_identical_at_both_revisions(self):
        pass

    @W.revision_invariant_witness(DEVICE_SITE, callable='gpu_engine.engine_device_public_hooks.derived_volatiles',
                                  scenario=INVARIANCE, sha256=INVARIANCE_SHA256,
                                  build='part3.attract.device_bag', view='part3.attract.bag',
                                  expected=[[False] * 6, [True] + [False] * 5],
                                  control=CONTROL_HOLDER_FAINTED, control_sha256=CONTROL_HOLDER_FAINTED_SHA256,
                                  control_expected=[[False] * 6, [False] * 6])
    def test_device_public_attract_bag_is_identical_at_both_revisions(self):
        pass


# ---- truant_state: the registered end-to-end wire fold (data; tests/replay_rule_witness.py runs it) ------------------

TRUANT_WIRE_FOLD = 'truant_protocol_world.wire_fold.json'
TRUANT_WIRE_FOLD_SHA256 = 'e51de12a8f7e2f91d3a5450e5d7ca81187f6a5a845dac09c897278643970eb28'
TRUANT_PHASE_UNKNOWN = (
    "truant_phase_unknown: side 'p1': Truant holder with no public phase; "
    "one volatile cannot carry a clock and a before-move volatile that may differ"
)


@functools.lru_cache(maxsize=None)
def _protocol_world_env(revision, root_str):
    """Production static inputs (source, metadata, contract, config, catalog, bound source) for one checkout."""
    from dataclasses import replace
    import shutil
    import tempfile
    from pokezero import v5_contract
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.observation import ObservationFeatureMasks
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from gpu_engine import device_public_worlds as plans, effect_probe as probe, public_belief, team_pool, v4_encoder

    node = os.environ.get('A_NODE') or shutil.which('node') or 'node'
    if revision == DECEMBER:
        return _declared_december_protocol_world_env(revision, root_str, node)
    raw = load_gen3_randbat_source_cached(root_str)
    dex = load_showdown_dex_cached(root_str)
    vocab = gen3_category_vocabulary(root_str)
    contract = replace(
        ActorContract.champion(),
        belief_set_source_hash=raw.metadata.source_hash,
        showdown_revision=revision,
        category_vocab_sha256=_vocab_sha(vocab),
        categorical_vocab_size=vocab.size,
    )
    masks = contract.encoder_masks()
    masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    config = LocalShowdownConfig(
        showdown_root=root_str,
        node_binary=node,
        set_belief_source=True,
        category_vocab=vocab,
        observation_spec=v5_contract.V4_SPEC,
        feature_masks=ObservationFeatureMasks(**masks),
    )
    with tempfile.TemporaryDirectory() as tmp:
        pool = Path(tmp) / 'pool.npz'
        team_pool.generate(pool, teams=2, seed_start=650000000, node=node,
                           showdown_root=root_str, source_commit_label=revision)
        metadata, _ = probe.load_pool(pool, None)
    catalog = v4_encoder.compile_encoder(
        public_belief.compile_source(raw), dex, vocab,
        checkpoint_sha256=contract.checkpoint_sha256,
        feature_masks=contract.encoder_masks(),
        simulator_revision=revision,
    )
    source = plans.compile_source(
        raw, metadata,
        expected_source_hash=contract.belief_set_source_hash,
        expected_source_rows_sha256=v5_contract.source_variant_census(raw)['source_rows_sha256'],
    )
    return raw, metadata, contract, config, catalog, source



DECLARED_DECEMBER_SET_SOURCE = 'sets-24c80eef'


def _verified_mechanics_checkout(root_str, contract, node):
    """The December checkout verified as the contract's mechanics checkout by the declared-binding verifier (git HEAD
    and status, the compiled tree computed by the declared Node, the dex it loads fresh)."""
    import hashlib
    import json as _json
    from pokezero import set_source
    from pokezero.declared_binding import verify_mechanics_checkout
    node_path = str(Path(node).resolve(strict=True)) if os.path.sep in node else str(
        Path(__import__('shutil').which(node)).resolve(strict=True))
    script = Path(set_source.__file__).resolve().parents[2] / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    tree = _json.loads(subprocess.check_output([node_path, '-e', code, str(script), str(Path(root_str) / 'dist')],
                                               text=True))
    runtime = dict(showdown=dict(root=str(Path(root_str).resolve()), commit=contract.showdown_revision,
                                 compiled_tree_sha256=tree['sha256'],
                                 node=dict(path=node_path, sha256=hashlib.sha256(Path(node_path).read_bytes()).hexdigest())))
    return verify_mechanics_checkout(runtime, contract, context='truant wire fold')


def _declared_december_protocol_world_env(revision, root_str, node):
    """December's production static inputs: a December contract declares its mechanics and the set source that goes with
    them (sets-24c80eef), so the environment is the declared one (DeclaredSourceConfig over set_source.load's tables
    and the verified mechanics checkout) and the catalog is the declared serving catalog. The recorded teams are
    registered variants of that source (checked against every member before this witness was converted)."""
    import tempfile
    from pokezero import set_source, v5_contract
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.local_showdown import DeclaredSourceConfig
    from pokezero.observation import ObservationFeatureMasks
    from gpu_engine import effect_probe as probe, search_world_source, team_pool, v5_live_protocol

    tables = set_source.load(DECLARED_DECEMBER_SET_SOURCE, set_source_root=root_str, mechanics_root=root_str)
    raw, vocab = tables.world.source, tables.category_vocabulary
    contract = ActorContract.for_set_source(DECLARED_DECEMBER_SET_SOURCE, mechanics_revision=revision)
    checkout = _verified_mechanics_checkout(root_str, contract, node)
    masks = contract.encoder_masks()
    masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    config = DeclaredSourceConfig(
        showdown_root=root_str,
        node_binary=node,
        set_belief_source=True,
        category_vocab=vocab,
        observation_spec=v5_contract.V4_SPEC,
        feature_masks=ObservationFeatureMasks(**masks),
        set_source=DECLARED_DECEMBER_SET_SOURCE,
        set_source_tables=tables,
        mechanics_checkout=checkout,
    )
    with tempfile.TemporaryDirectory() as tmp:
        pool = Path(tmp) / 'pool.npz'
        team_pool.generate(pool, teams=2, seed_start=650000000, node=node,
                           showdown_root=root_str, source_commit_label=revision)
        metadata, _ = probe.load_pool(pool, None)
    catalog = v5_live_protocol.compile_declared_catalog(contract, checkout=checkout, source=raw, vocabulary=vocab,
                                                        checkpoint_sha256=contract.checkpoint_sha256)
    # A non-default pin's world source is obtained only by binding it (search_world_source.bind: the verified loader,
    # then a sealed claim), exactly as the protocol constructor binds a declared pin.
    source = search_world_source.bind(set_source.lineage(DECLARED_DECEMBER_SET_SOURCE).pin, root_str, metadata)
    return raw, metadata, contract, config, catalog, source

def build_protocol_world_truant_inputs(inputs):
    """(recorded owning wire) -> the real production arguments of phase_d_protocol_world.map_protocol_world."""
    import random
    from pokezero import determinization as D
    from pokezero.live_protocol_actor import _packet
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    from pokezero.v5_contract import DecisionAddress
    from pokezero.v5_teacher_public_root import capture_root
    from gpu_engine import phase_d_live_worlds as live, phase_d_protocol_world as pw, phase_d_tail as tail

    revision = inputs['revision']
    root = W._checkout(revision)
    raw, metadata, contract, config, catalog, source = _protocol_world_env(revision, str(root))
    lines = tuple(inputs['lines'])
    owner = int(inputs['owner'])
    seed = int(inputs['seed'])
    battle_id = inputs['battle_id']
    address = DecisionAddress(int(inputs['stream_id']), int(inputs['decision_index']), owner)
    public = capture_root(config=config, contract=contract, lines=lines, address=address,
                          battle_id=battle_id, seed=seed)
    adapter = JaxRecordedAdapter(catalog, owner_side=owner)
    adapter.reset(stream_id=address.stream, battle_id=battle_id)
    adapter.feed(tuple(line for line in lines if not line.startswith('|request|')))
    packet = _packet(lines[-1], SLOTS[owner])
    facts = tail.facts(public, packet, lines)
    detached = live.from_b2(adapter, packet, source, metadata, address=address, defer_sleep=True,
                            protocol_facts=facts, lines=lines)
    from pokezero.own_moves import pressure_species
    detached = pw._carried_root(public, detached, lines, metadata, pressure_species=pressure_species(source.original))
    protocol_inputs = pw.ProtocolInputs(detached, lines, catalog, metadata, source)
    posts = pw._set_posteriors(protocol_inputs, public)
    start, reason = D._gen3_randbat_belief_start_override_result(
        context=public.context, set_source=raw, rng=random.Random(seed), team_size=6,
        canonicalize_revealed_variants=True, set_posteriors=posts)
    if start is None:
        raise RuntimeError(f'start sampling failed at {revision[:8]}: {reason}')
    return dict(args=[public, start], kwargs=dict(inputs=protocol_inputs, seed=seed, key=None, diagnostics=[]))


def view_protocol_world_truant_phase(world):
    """The Truant clock and TRUANT volatile bit of each side's active Pokemon in the mapped ProtocolWorld."""
    import numpy as np
    from gpu_engine.state import TRUANT

    state = world.state
    out = {}
    for side, slot in enumerate(SLOTS):
        at = K.exact_int(np.asarray(state.active)[0, side])
        out[slot] = {
            'clock': K.exact_bool(np.asarray(state.truant_loaf)[0, side, at]),
            'volatile': bool(K.exact_int(np.asarray(state.volatile)[0, side, at]) & TRUANT),
        }
    return out


W.register_builder(PROTOCOL_SITE, 'part3.truant.protocol_world_inputs', build_protocol_world_truant_inputs)
W.register_view(PROTOCOL_SITE, 'part3.truant.protocol_world_phase', view_protocol_world_truant_phase)


class TruantWireFoldTests(unittest.TestCase):
    """phase_d_protocol_world.map_protocol_world folds engine_world._truant_volatile_decision end to end at April: the
    opposing repeat-Trace Truant holder's phase is determined and written to both the clock and the TRUANT volatile.
    At December the row is a closed upstream refusal (replay_rule_enrolment.CLOSED_UPSTREAM_REFUSAL_ROWS): the
    declared December world, built on its genuine inputs, is refused at from_b2's encoder-pin admission
    (PUBLIC_SOURCE_BINDING_DIFFERS) before the mapper or the upstream runs. The December fold is NOT EXECUTED; the
    December Truant decision is witnessed by the kernel witness and the canonical-record tests."""

    @W.wire_fold_witness(
        PROTOCOL_SITE,
        callable='gpu_engine.phase_d_protocol_world.map_protocol_world',
        upstream='src/pokezero/engine_world.py',
        upstream_callable='pokezero.engine_world._truant_volatile_decision',
        field='truant_state',
        decision=None,
        rules_kwarg='replay_rules',
        scenario=TRUANT_WIRE_FOLD,
        sha256=TRUANT_WIRE_FOLD_SHA256,
        build='part3.truant.protocol_world_inputs',
        view='part3.truant.protocol_world_phase',
        expected={
            APRIL: {'p1': {'clock': True, 'volatile': True}, 'p2': {'clock': False, 'volatile': False}},
            DECEMBER: {'raises': 'gpu_engine.phase_d_live_worlds.Refusal', 'match': 'PUBLIC_SOURCE_BINDING_DIFFERS'},
        },
    )
    def test_protocol_world_folds_engine_worlds_truant_decision(self):
        pass


class TruantWireFoldClosedRefusalTests(unittest.TestCase):
    """The December leg's closed upstream refusal, beside the witness: the undeclared December contract is its own
    construction refusal, and the row names executed December Truant evidence."""

    def test_an_undeclared_december_contract_is_refused_at_construction(self):
        from pokezero.live_protocol_actor import ActorContract
        with self.assertRaises(ValueError) as caught:
            replace(ActorContract.champion(), showdown_revision=DECEMBER)
        self.assertEqual(str(caught.exception),
                         f'actor contract: Showdown revision {DECEMBER} is a declarable mechanics revision '
                         f'and needs its declaration')

    def test_the_closed_row_names_this_pair_and_its_december_evidence(self):
        from tests import replay_rule_enrolment as table
        row = table.CLOSED_UPSTREAM_REFUSAL_ROWS[('truant_state', PROTOCOL_SITE)]
        self.assertEqual(row['successor_fold'], 'not executed')
        self.assertEqual(row['set_source'], DECLARED_DECEMBER_SET_SOURCE)
        module, cls, method = row['kernel_evidence'].rsplit('.', 2)
        evidence = getattr(getattr(importlib.import_module(module), cls), method)
        self.assertTrue(callable(evidence))
        self.assertIn(('truant_state', PROTOCOL_SITE), table.RAISING_WIRE_ROWS)



class SweepParserRouteBindingTests(unittest.TestCase):
    """Behavioural checks for the parser-calling route families outside local_showdown bound by the sweep."""

    @staticmethod
    def _minimal_request(slot, species='Gardevoir', moves=('psychic',), active_moves=None):
        if active_moves is None:
            active_moves = [{'move': 'Psychic', 'id': 'psychic', 'pp': 15, 'maxpp': 16, 'target': 'normal', 'disabled': False}]
        return {
            'active': [{'moves': active_moves}],
            'side': {
                'name': f'Player {slot}',
                'id': slot,
                'pokemon': [{
                    'ident': f'{slot}: {species}',
                    'details': f'{species}, L75, M',
                    'condition': '200/200',
                    'active': True,
                    'stats': {'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100},
                    'moves': list(moves),
                    'baseAbility': 'trace' if slot == 'p1' else 'truant',
                    'item': '',
                    'pokeball': 'pokeball',
                }],
            },
            'rqid': 5,
        }

    def test_foulplay_bridge_and_continuation_bind_parser_revision(self):
        from pokezero import foulplay_bridge as fp
        from pokezero.live_foulplay_continuation import reconstruct_live_foulplay_boundary

        p1_req = self._minimal_request('p1')
        p2_req = self._minimal_request('p2', species='Slaking', moves=('splash',), active_moves=[
            {'move': 'Splash', 'id': 'splash', 'pp': 40, 'maxpp': 40, 'target': 'self', 'disabled': False}
        ])
        p1_line = '|request|' + json.dumps(p1_req, separators=(',', ':'))
        p2_line = '|request|' + json.dumps(p2_req, separators=(',', ':'))
        dec_run = witness(DECEMBER)['truant_repeat_residual_faint']
        dec_lines = list(dec_run['spectator'][:dec_run['boundaries'][4]['lines']])
        for revision in REVISIONS:
            with self.subTest(revision=revision[:8]):
                state = fp._ControlledBattleState(
                    battle_id='sweep-fp',
                    seed=1,
                    format_id='gen3customgame',
                    simulator_revision=revision,
                    public_lines=list(dec_lines),
                    request_lines={'p1': p1_line, 'p2': p2_line},
                    request_history=[('p1', p1_line), ('p2', p2_line)],
                )
                mat = fp._public_materialization_state(state, 'p1')
                self.assertEqual(mat.replay.simulator_revision, revision)
                player_state = fp._player_state(state, 'p1')
                if revision == DECEMBER:
                    self.assertFalse(player_state.self_truant_loaf)
                else:
                    self.assertTrue(player_state.self_truant_loaf)

                boundary = reconstruct_live_foulplay_boundary(
                    source_battle_id='sweep-cont',
                    format_id='gen3customgame',
                    bridge_snapshot={'boundaryRequests': {'p1': p1_req, 'p2': p2_req}},
                    public_protocol_lines=dec_lines,
                    current_request_lines={'p1': p1_line, 'p2': p2_line},
                    request_history_lines={'p1': [p1_line], 'p2': [p2_line]},
                    belief_set_source=None,
                    simulator_revision=revision,
                )
                self.assertEqual(boundary.snapshot.replay.simulator_revision, revision)
                for replay in (mat.replay, boundary.snapshot.replay):
                    phase = replay.truant_phase.get('p1')
                    if revision == DECEMBER:
                        self.assertIsNone(phase)
                    else:
                        self.assertIs(phase, True)

    def test_policy_opponent_view_binds_parser_revision(self):
        from pokezero.observation import ObservationFeatureMasks
        from pokezero.policy_opponent_view import build_policy_opponent_view
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC

        req = self._minimal_request('p1')
        dec_run = witness(DECEMBER)['truant_repeat_residual_faint']
        dec_lines = list(dec_run['spectator'][:dec_run['boundaries'][4]['lines']])
        for revision in REVISIONS:
            source = load_gen3_randbat_source_cached(_root(revision))
            with self.subTest(revision=revision[:8]):
                view = build_policy_opponent_view(
                    public_lines=dec_lines,
                    hp_visibility={'p1': 'exact', 'p2': 'exact'},
                    sampled_self_request=req,
                    opponent_slot='p1',
                    battle_id='sweep-pov',
                    battle_seed=1,
                    format_id='gen3customgame',
                    set_source=source,
                    spec=V4_REPLAY_OBSERVATION_SPEC,
                    feature_masks=ObservationFeatureMasks(),
                    simulator_revision=revision,
                )
                self.assertEqual(view.materialization.replay.simulator_revision, revision)
                phase = view.materialization.replay.truant_phase.get('p1')
                if revision == DECEMBER:
                    self.assertIsNone(phase)
                else:
                    self.assertIs(phase, True)

    def test_online_client_and_sidecar_bind_parser_revision(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pokezero import online_client, sidecar
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.showdown import V2_1_REPLAY_OBSERVATION_SPEC

        p1_req = self._minimal_request('p1')
        p1_req['side']['name'] = 'p1'
        p1_line = '|request|' + json.dumps(p1_req, separators=(',', ':'))
        dec_run = witness(DECEMBER)['truant_repeat_residual_faint']
        dec_lines = list(dec_run['spectator'][:dec_run['boundaries'][4]['lines']])
        for revision in REVISIONS:
            root = _root(revision)
            source = load_gen3_randbat_source_cached(root)
            dex = load_showdown_dex_cached(root)
            vocab = gen3_category_vocabulary(root)
            with self.subTest(revision=revision[:8]):
                seen_online = []
                real_parse_online = online_client.parse_showdown_replay

                def spy_online(*args, **kwargs):
                    res = real_parse_online(*args, **kwargs)
                    seen_online.append(res)
                    return res

                policy = SimpleNamespace(select_action=lambda obs, rng=None: SimpleNamespace(action_index=0))
                agent = online_client.OnlineBattleAgent(
                    policy=policy,
                    vocab=vocab,
                    dex=dex,
                    set_source=source,
                    our_name='p1',
                    spec=V2_1_REPLAY_OBSERVATION_SPEC,
                    simulator_revision=revision,
                )
                with patch.object(online_client, 'parse_showdown_replay', spy_online):
                    choice = agent.choose(dec_lines + [p1_line], 'battle-sweep-online')
                self.assertEqual(choice, 'move 1')
                self.assertEqual(len(seen_online), 1)
                self.assertEqual(seen_online[0].simulator_revision, revision)

                seen_sidecar = []
                real_parse_sidecar = sidecar.parse_showdown_replay

                def spy_sidecar(*args, **kwargs):
                    res = real_parse_sidecar(*args, **kwargs)
                    seen_sidecar.append(res)
                    return res

                room = sidecar.BeliefSidecarState(
                    room_id='battle-sweep-sidecar',
                    set_source=source,
                    format_id='gen3customgame',
                    simulator_revision=revision,
                )
                room.ingest_lines(dec_lines)
                with patch.object(sidecar, 'parse_showdown_replay', spy_sidecar):
                    room.payload()
                self.assertEqual(len(seen_sidecar), 1)
                self.assertEqual(seen_sidecar[0].simulator_revision, revision)

                for replay in (seen_online[0], seen_sidecar[0]):
                    phase = replay.truant_phase.get('p1')
                    if revision == DECEMBER:
                        self.assertIsNone(phase)
                    else:
                        self.assertIs(phase, True)

    def test_offline_projection_and_reference_routes_bind_parser_revision(self):
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.local_showdown import LocalShowdownConfig
        from pokezero.mcts_eval.search_over_raw_actor_projection import ActorObservationFold, digest
        from pokezero.mirror_value_probe import make_owning_wire_env
        from pokezero.randbat import load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.recorded_mirror_roots import new_recorded_environment
        from pokezero.saved_player_projection import (
            SavedSourcePlayerProjector,
            new_player_reference_environments,
        )
        from pokezero.set_posterior_reference import Reference
        from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC

        opening = self._minimal_request('p1')
        opening_sha = digest(opening)
        dec_run = witness(DECEMBER)['truant_repeat_residual_faint']
        dec_lines = dec_run['spectator'][:dec_run['boundaries'][4]['lines']]
        for revision in REVISIONS:
            root = _root(revision)
            vocab = gen3_category_vocabulary(root, include_turn_merged=True, include_feature_pack_v4=True)
            config = LocalShowdownConfig(
                showdown_root=root,
                set_belief_source=False,
                observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                category_vocab=vocab,
            )
            with self.subTest(revision=revision[:8]):
                recorded_env = new_recorded_environment(config, seed=1)
                ref_envs = new_player_reference_environments(config, battle_id='sweep-ref')
                owning_env = make_owning_wire_env(config)
                fold = ActorObservationFold(
                    config=config,
                    actor='p1',
                    opening_request=opening,
                    expected_opening_sha256=opening_sha,
                    battle_id='sweep-fold',
                )
                ref = Reference(
                    source=load_gen3_randbat_source_cached(root),
                    dex=load_showdown_dex_cached(root),
                    prior={},
                    owner='p1',
                    simulator_revision=revision,
                )
                parsers = [
                    recorded_env._parser,
                    ref_envs['p1']._parser,
                    ref_envs['p2']._parser,
                    owning_env.public_observers['p1']._parser,
                    owning_env.public_observers['p2']._parser,
                    fold.env._parser,
                    ref._parser(),
                ]
                for parser in parsers:
                    self.assertEqual(parser.simulator_revision, revision)
                    parser.feed(dec_lines)
                    phase = parser.snapshot().truant_phase.get('p1')
                    if revision == DECEMBER:
                        self.assertIsNone(phase)
                    else:
                        self.assertIs(phase, True)

        # SavedSourcePlayerProjector pins PINNED_SHOWDOWN_REVISION (December).
        projector = SavedSourcePlayerProjector(battle_id='sweep-proj')
        self.assertEqual(projector._parser.simulator_revision, DECEMBER)
        dec_run = witness(DECEMBER)['truant_repeat_residual_faint']
        projector._parser.feed(dec_run['spectator'][:dec_run['boundaries'][4]['lines']])
        self.assertIsNone(projector._parser.snapshot().truant_phase.get('p1'))

if __name__ == '__main__':
    unittest.main()


class MatrixRevisionBindingTests(unittest.TestCase):
    """The MCTS depth matrix records the commit of the simulator checkout it plays on, read from that checkout."""

    def test_the_matrix_names_its_checkouts_revision(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('run_mcts_depth_eval', ROOT / 'scripts/run_mcts_depth_eval.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for revision in REVISIONS:
            root = _root(revision)
            if root is None:
                self.skipTest('both simulator checkouts are needed')
            self.assertEqual(module._showdown_revision(str(root)), revision)
