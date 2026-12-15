"""End-to-end replay-rule tests for Forecast's observed-forme override.

Feeds real protocol lines and world specs through the production readers
(`world_battle_spec`, `battle_spec_from_payload`, and `phase_d_protocol_world.materialize_protocol`)
without computing expected values from the code under test:

1. Already-active Rainy Castform followed by an ordinary Cloud Nine or Air Lock switch-in:
   April (`reformed_on_switch_in`) and unbound callers keep main's Normal derivation;
   December (`reformed_after_entry_hazard`) keeps the observed Water forme — verified for both
   own (`_own_live_types`) and foe materialized types.
2. The committed simultaneous-replacement Forecast fixture (`forecast_with_suppressor.json` and
   its Sun control), replayed from its recorded Showdown protocol lines unchanged.
3. A December `world_battle_spec` world binds the authenticated December rule from
   `state.belief_engine.simulator_revision` with no default for unbound worlds, and refuses
   unregistered revisions and unauthenticated rule objects.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import numpy as np

from gpu_engine import (
    device_public_worlds as plans,
    phase_d_live_worlds as live,
    phase_d_protocol_world as protocol,
    phase_d_tail as tail,
    public_belief,
    v4_encoder,
)
from pokezero import replay_rules as rr
from pokezero.category_vocab import CategoryVocabulary
from pokezero.determinization import _fixture_from_variant_payload
from pokezero.dex import MoveInfo, ShowdownDex, SpeciesInfo, normalize_id
from pokezero.engine_world import battle_spec_from_payload, world_battle_spec
from pokezero.env import BattleStartOverride
from pokezero.gen3_damage import gen3_hp_stat, gen3_stat
from pokezero.live_protocol_actor import ActorContract, _vocab_sha
from pokezero.local_showdown import LocalShowdownConfig
from pokezero.observation import ObservationFeatureMasks
from pokezero.randbat import (
    Gen3RandbatSource,
    Gen3RandbatSpeciesUniverse,
    Gen3RandbatVariant,
    RandbatSourceMetadata,
)
from pokezero.recorded_encoder_runner import JaxRecordedAdapter
from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
from pokezero.showdown_fixture import pack_team
from pokezero.v5_contract import DecisionAddress, source_variant_census
from pokezero.v5_teacher_public_root import capture_root

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'


def _source_fixture():
    """Minimal six-species Gen 3 randbats source containing Castform, Cloud Nine, Air Lock, and fillers."""
    specs = (
        ('castform', 'forecast', ('Normal',), ('raindance', 'sunnyday', 'weatherball', 'tackle'), 70),
        ('golduck', 'cloudnine', ('Water',), ('surf', 'tackle', 'protect', 'splash'), 80),
        ('rayquaza', 'airlock', ('Dragon', 'Flying'), ('tackle', 'protect', 'splash'), 105),
        ('snorlax', 'immunity', ('Normal',), ('tackle', 'protect', 'splash'), 100),
        ('forretress', 'sturdy', ('Bug', 'Steel'), ('raindance', 'sunnyday', 'explosion', 'protect'), 75),
        ('pineco', 'sturdy', ('Bug',), ('spikes', 'tackle', 'protect', 'splash'), 50),
    )
    moves = {
        'raindance': 5,
        'sunnyday': 5,
        'weatherball': 10,
        'tackle': 35,
        'surf': 15,
        'protect': 10,
        'splash': 40,
        'explosion': 5,
        'spikes': 20,
        'struggle': 1,
    }
    universes = {}
    species_meta = {}
    for name, ability, types, move_list, base_val in specs:
        variant = Gen3RandbatVariant(
            name + '-fixture', 'authored', name, 'authored', 80, move_list, ability, 'leftovers'
        )
        universes[name] = Gen3RandbatSpeciesUniverse(name, 80, (variant,))
        species_meta[name] = dict(
            gender='N',
            types=list(types),
            baseStats={k: base_val for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')},
        )
    raw = Gen3RandbatSource(
        RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'forecast-replay-rule'),
        universes,
        move_metadata={name: dict(type='Normal', category='Physical') for name in moves},
        species_metadata=species_meta,
    )
    vocab_types = ['', 'Normal', 'Water', 'Fire', 'Ice', 'Dragon', 'Flying', 'Bug', 'Steel']
    vocabulary = dict(
        species=['', *(s[0] for s in specs)],
        abilities=['', *dict.fromkeys(s[1] for s in specs)],
        types=vocab_types,
        items=['', 'leftovers'],
        moves=['', *moves],
    )
    metadata = dict(vocabulary=vocabulary, moves=[None, *(dict(pp=pp) for pp in moves.values())])
    source = plans.compile_source(
        raw,
        metadata,
        expected_source_hash='forecast-replay-rule',
        expected_source_rows_sha256=source_variant_census(raw)['source_rows_sha256'],
    )
    dex_moves = {
        n: MoveInfo(n, n, 'Normal', 'Physical', 'Physical', 50, 100, 0, False, False, False, None, {}, 'normal', False, pp=pp)
        for n, pp in moves.items()
    }
    dex_species = {
        n: SpeciesInfo(n, n, tuple(v['types']), v['baseStats'])
        for n, v in species_meta.items()
    }
    dex = ShowdownDex(dex_moves, dex_species, {})
    return source, metadata, dex


def _team_order(source, lead, second=None):
    rest = [n for n in source.original.universes if n not in (lead, second)]
    return ([lead, second] if second is not None else [lead]) + rest


def _request_packet(source, names, owner, *, active_index=0, hp_override=None, pp_spent=None):
    """Build a valid Showdown move request for `owner` with `names` in party order."""
    hp_override = hp_override or {}
    pp_spent = pp_spent or {}
    party = []
    for slot, species in enumerate(names):
        variant = source.original.universe_for(species).variants[0]
        fixture = _fixture_from_variant_payload(
            variant.to_summary(), fallback_species=species, set_source=source.original, gender='N'
        )
        base = source.original.species_metadata[species]['baseStats']
        level = variant.level
        maximum = gen3_hp_stat(base['hp'], fixture.ivs['hp'], fixture.evs['hp'], level)
        stats = {k: gen3_stat(base[k], fixture.ivs[k], fixture.evs[k], level) for k in ('atk', 'def', 'spa', 'spd', 'spe')}
        hp = hp_override.get(species, maximum)
        condition = '0 fnt' if hp == 0 else f'{hp}/{maximum}'
        party.append(
            dict(
                ident=f'p{owner + 1}: {species}',
                details=f'{species}, L{level}',
                condition=condition,
                stats=stats,
                moves=list(variant.moves),
                baseAbility=variant.ability,
                item=variant.item,
                active=slot == active_index,
            )
        )
    active_species = names[active_index]
    active_moves = []
    for m in party[active_index]['moves']:
        maxpp = _MOVE_MAX_PP[m]
        active_moves.append(
            dict(id=m, move=m, pp=maxpp - pp_spent.get((active_species, m), 0), maxpp=maxpp, disabled=False)
        )
    return dict(rqid=1, side=dict(id=f'p{owner + 1}', pokemon=party), active=[dict(moves=active_moves)])


_MOVE_MAX_PP = {
    'raindance': 8,
    'sunnyday': 8,
    'weatherball': 16,
    'tackle': 56,
    'surf': 24,
    'protect': 16,
    'splash': 64,
    'explosion': 8,
    'spikes': 32,
    'struggle': 1,
}


def _pack_override(source, p1_names, p2_names):
    def fixtures(names):
        out = []
        for species in names:
            variant = source.original.universe_for(species).variants[0]
            out.append(
                _fixture_from_variant_payload(
                    variant.to_summary(), fallback_species=species, set_source=source.original, gender='N'
                )
            )
        return out

    return BattleStartOverride({'p1': pack_team(fixtures(p1_names)), 'p2': pack_team(fixtures(p2_names))})


class ForecastReplayRuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, cls.metadata, cls.dex = _source_fixture()
        raw = cls.source.original
        labels = {'field', 'stats', 'pokemon:self', 'pokemon:opponent', 'status:none'}
        labels |= {'belief:possible_ability:' + n for n in cls.metadata['vocabulary']['abilities'][1:]}
        labels |= {'belief:possible_item:leftovers'}
        for kind in ('species', 'abilities', 'items', 'moves', 'types'):
            token = {'abilities': 'ability', 'items': 'item', 'moves': 'move', 'types': 'type'}.get(kind, kind)
            labels |= {token + ':' + name for name in cls.metadata['vocabulary'][kind][1:]}
        cls.vocab = CategoryVocabulary(tuple(sorted(labels)))
        masks = dict(
            exact_state=True,
            feature_pack_last_move=True,
            investment_belief_narrowing=False,
            item_belief_narrowing=False,
            stats_block=True,
            tier2_investment=True,
            tier2_residuals=True,
            transition_token_budget=0,
        )
        cls.precision = jax.config.jax_default_matmul_precision
        jax.config.update('jax_default_matmul_precision', 'highest')
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions

        cls.catalogs = {}
        cls.functions = {}
        for rev in rr.DESCRIBED_REVISIONS:
            cat = v4_encoder.compile_encoder(
                public_belief.compile_source(raw),
                cls.dex,
                cls.vocab,
                checkpoint_sha256='a' * 64,
                feature_masks=masks,
                simulator_revision=rev,
            )
            cls.catalogs[rev] = cat
            cls.functions[rev] = CompiledEncoderFunctions(cat)

        env_masks = dict(masks)
        env_masks['opponent_tendency_stats_block'] = env_masks.pop('stats_block')
        cls.config = LocalShowdownConfig(
            showdown_root='/literal-source-only',
            set_belief_source=True,
            category_vocab=cls.vocab,
            observation_spec=V4_REPLAY_OBSERVATION_SPEC,
            feature_masks=ObservationFeatureMasks(**env_masks),
        )
        cls.contract = replace(
            ActorContract.champion(),
            category_vocab_sha256=_vocab_sha(cls.vocab),
            categorical_vocab_size=cls.vocab.size,
            belief_set_source_hash=cls.source.original.metadata.source_hash,
        )

    @classmethod
    def tearDownClass(cls):
        jax.config.update('jax_default_matmul_precision', cls.precision)

    def _capture(self, lines, owner, *, revision):
        """The PublicRoot of ``lines`` for ``owner``, its world bound to ``revision``.

        The capture itself always runs at the champion's (April) revision: this fixture's contract is the champion's, and
        a capture's contract must name the checkout's revision (live_protocol_actor.require_contract_simulator_revision).
        A December contract needs the declared sets-24c80eef lineage, which this fixture's own small source does not
        have. For a December case the captured state is then bound to December the way production binds it, at
        construction: the replay as the parser reads it at December (checked here to read these lines exactly as at
        April) and the belief engine rebuilt from the replay's public events at December (normalize_for_player's batch
        path; its April rebuild is checked equal to the captured engine). December wire capture through the parser, with a
        declared December contract, is tested by tests/test_engine_mechanics_guard.py::
        ContractSimulatorRevisionReplayTests::test_python_backend_dual_revision_sleep_talk_pressure_parity."""
        address = DecisionAddress(1, 1, owner)
        april = rr.CHAMPION_REVISION
        with (
            patch('subprocess.Popen', side_effect=AssertionError('no simulator')),
            patch('pokezero.local_showdown.load_gen3_randbat_source_cached', return_value=self.source.original),
            patch('pokezero.local_showdown.load_showdown_dex_cached', return_value=self.dex),
            patch('pokezero.local_showdown.checkout_simulator_revision', return_value=april),
        ):
            public = capture_root(
                config=self.config,
                contract=self.contract,
                lines=lines,
                address=address,
                battle_id='forecast-replay-rule',
                seed=7,
            )
        state = public.context.public_materialization_state
        self.assertEqual(state.belief_engine.simulator_revision, april)
        self.assertEqual(state.replay.simulator_revision, april)
        if revision != april:
            from pokezero.belief import PublicBattleBeliefEngine
            from pokezero.local_showdown import _public_materialization_payload
            from pokezero.showdown import parse_showdown_replay
            from pokezero.v5_teacher_public_root import _owning_lines
            side = ('p1', 'p2')[owner]
            owning = _owning_lines(lines, side)
            read = {
                rev: parse_showdown_replay(
                    owning, battle_id='forecast-replay-rule', complete_prefix=True,
                    hp_visibility={side: 'exact', 'p2' if side == 'p1' else 'p1': 'percentage'},
                    simulator_revision=rev)
                for rev in (april, revision)
            }
            # The parser reads these lines at the requested revision exactly as at April, but for the revision it names.
            self.assertEqual(replace(read[revision], simulator_revision=april), read[april])
            old = state.belief_engine
            def rebuilt(rev):
                return PublicBattleBeliefEngine.from_events(
                    state.replay.public_events, format_id=old.format_id, set_source=old.set_source,
                    item_belief_narrowing=old.item_belief_narrowing, simulator_revision=rev)
            # The batch rebuild is the captured engine at April (so the December rebuild differs only by its rules).
            self.assertEqual(rebuilt(april).snapshot(), old.snapshot())
            state = replace(state, replay=replace(state.replay, simulator_revision=revision),
                            belief_engine=rebuilt(revision))
            payload = _public_materialization_payload(state)
            counts = {}
            for side_payload in payload['sides'].values():
                for reason in side_payload['materializationBlockers']:
                    counts[reason] = counts.get(reason, 0) + 1
            if payload['pendingBatonPassSides']:
                counts['pending-baton-phase-needs-device-constructor'] = 1
            public = replace(public, context=replace(public.context, public_materialization_state=state),
                             materialization_payload=payload, unsupported_counts=tuple(sorted(counts.items())))
        bound = public.context.public_materialization_state
        # The bound state really is the requested revision's, before any world is built from it.
        self.assertEqual(bound.belief_engine.simulator_revision, revision)
        # The replay's world is the belief engine's: nothing masks a disagreement.
        self.assertEqual(bound.replay.simulator_revision, bound.belief_engine.simulator_revision)
        return public

    def _materialize_protocol(self, lines, last_packet, owner, p1_names, p2_names, *, revision):
        public = self._capture(lines, owner, revision=revision)
        catalog = self.catalogs[revision]
        adapter = JaxRecordedAdapter(catalog, owner_side=owner, compiled_functions=self.functions[revision])
        adapter.reset(stream_id=1, battle_id='forecast-replay-rule')
        adapter.feed(tuple(line for line in lines if not line.startswith('|request|')))
        facts = tail.facts(public, last_packet, lines)
        detached = live.from_b2(
            adapter,
            last_packet,
            self.source,
            self.metadata,
            address=public.address,
            defer_sleep=True,
            protocol_facts=facts,
            lines=lines,
        )
        packed = _pack_override(self.source, p1_names, p2_names)
        inputs = protocol.ProtocolInputs(detached, lines, catalog, self.metadata, self.source)
        made = protocol.materialize_protocol(public, packed, inputs=inputs, seed=17)
        self.assertIsNotNone(made.state, made.refusals)
        return public, made

    def _active_rainy_then_suppressor_lines(self, *, castform_seat, suppressor_species, owner):
        """Real protocol lines: Castform sets Rain Dance (becomes Castform-Rainy), then on turn 2
        the opponent switches in Cloud Nine / Air Lock with no -formechange revert line."""
        supp_seat = 'p2' if castform_seat == 'p1' else 'p1'
        cast_names = _team_order(self.source, 'castform')
        supp_names = _team_order(self.source, 'snorlax', suppressor_species)
        p1_names = cast_names if castform_seat == 'p1' else supp_names
        p2_names = supp_names if castform_seat == 'p1' else cast_names
        own_names = p1_names if owner == 0 else p2_names
        own_is_castform = f'p{owner + 1}' == castform_seat

        req1 = _request_packet(self.source, own_names, owner, active_index=0)
        req3 = _request_packet(
            self.source,
            own_names,
            owner,
            active_index=0 if own_is_castform else 1,
            pp_spent={('castform', 'raindance'): 1, ('castform', 'tackle'): 1} if own_is_castform else {('snorlax', 'tackle'): 1},
        )
        cast_hp = req1['side']['pokemon'][0]['condition'] if own_is_castform else '100/100'
        snor_hp = '100/100' if own_is_castform else req1['side']['pokemon'][0]['condition']
        supp_hp = '100/100' if own_is_castform else req3['side']['pokemon'][1]['condition']
        lines = (
            '|gen|3',
            '|gametype|singles',
            '|start',
            f'|switch|{castform_seat}a: castform|castform, L80|{cast_hp}',
            f'|switch|{supp_seat}a: snorlax|snorlax, L80|{snor_hp}',
            '|turn|1',
            '|request|' + json.dumps(req1),
            f'|move|{castform_seat}a: castform|Rain Dance|{castform_seat}a: castform',
            '|-weather|RainDance',
            f'|-formechange|{castform_seat}a: castform|Castform-Rainy|[msg]|[from] ability: Forecast',
            f'|move|{supp_seat}a: snorlax|Tackle|{castform_seat}a: castform',
            f'|-miss|{supp_seat}a: snorlax|{castform_seat}a: castform',
            '|-weather|RainDance|[upkeep]',
            '|upkeep',
            '|turn|2',
            f'|switch|{supp_seat}a: {suppressor_species}|{suppressor_species}, L80|{supp_hp}',
            f'|move|{castform_seat}a: castform|Tackle|{supp_seat}a: {suppressor_species}',
            f'|-miss|{castform_seat}a: castform|{supp_seat}a: {suppressor_species}',
            '|-weather|RainDance|[upkeep]',
            '|upkeep',
            '|turn|3',
            '|request|' + json.dumps(req3),
        )
        return lines, req3, p1_names, p2_names

    def test_already_active_rainy_castform_then_ordinary_suppressor_own_and_foe_types(self):
        """Named test 1: already-active Rainy Castform + ordinary Cloud Nine / Air Lock arrival.

        April gives main's Normal; December keeps the observed Water forme. Covers both own
        (`_own_live_types`) and foe materialized types through `phase_d_protocol_world.materialize_protocol`
        and through `world_battle_spec`.
        """
        type_vocab = self.metadata['vocabulary']['types']
        normal_id = type_vocab.index('Normal')
        water_id = type_vocab.index('Water')

        for suppressor in ('golduck', 'rayquaza'):
            for castform_seat in ('p1', 'p2'):
                castform_idx = 0 if castform_seat == 'p1' else 1
                for owner in (0, 1):
                    lines, req3, p1_names, p2_names = self._active_rainy_then_suppressor_lines(
                        castform_seat=castform_seat, suppressor_species=suppressor, owner=owner
                    )
                    override = _pack_override(self.source, p1_names, p2_names)
                    for revision, expected_name, expected_id in (
                        (rr.CHAMPION_REVISION, 'Normal', normal_id),
                        (rr.SUCCESSOR_REVISION, 'Water', water_id),
                    ):
                        with self.subTest(
                            suppressor=suppressor,
                            castform_seat=castform_seat,
                            owner=owner,
                            role='own' if owner == castform_idx else 'foe',
                            revision=revision[:8],
                        ):
                            public, made = self._materialize_protocol(
                                lines, req3, owner, p1_names, p2_names, revision=revision
                            )
                            # 1. Confirm the protocol payload actually carried the observed Rainy forme under Rain.
                            self.assertEqual(public.materialization_payload['weather'], 'raindance')
                            self.assertEqual(
                                public.materialization_payload['sides'][castform_seat]['liveTypeOverride'],
                                'forme:Castform-Rainy',
                            )
                            # 2. Check the JAX BattleState materialized type on Castform's seat (both own & foe paths).
                            cast_slot = int(made.state.active[0, castform_idx])
                            self.assertEqual(
                                np.asarray(made.state.types[0, castform_idx, cast_slot]).tolist(),
                                [expected_id, 0],
                            )
                            self.assertEqual(
                                np.asarray(made.state.base_types[0, castform_idx, cast_slot]).tolist(),
                                [normal_id, 0],
                            )
                            # 3. Check world_battle_spec on the same captured PublicBattleMaterializationState.
                            world = world_battle_spec(
                                public.context.public_materialization_state, override, dex=self.dex
                            )
                            side_spec = world.spec.side_one if castform_idx == 0 else world.spec.side_two
                            self.assertEqual(side_spec.pokemon[side_spec.active_index].types, (expected_name,))

    def test_existing_simultaneous_replacement_forecast_fixture_unchanged(self):
        """Named test 2: the committed simultaneous-replacement Forecast witness fixtures
        (`forecast_with_suppressor.json` and `forecast_with_suppressor_control.json`), replayed
        through the production reader from their recorded protocol lines."""
        cases = (
            ('forecast_with_suppressor.json', 'raindance', 'forme:Castform-Rainy', 'Water'),
            ('forecast_with_suppressor_control.json', 'sunnyday', 'forme:Castform-Sunny', 'Fire'),
        )
        p1_names = _team_order(self.source, 'forretress', 'castform')
        p2_names = _team_order(self.source, 'pineco', 'golduck')
        override = _pack_override(self.source, p1_names, p2_names)
        type_vocab = self.metadata['vocabulary']['types']

        for filename, expected_weather, expected_override, dec_type in cases:
            fixture = json.loads((FIXTURE_DIR / filename).read_text())
            raw_log = fixture['log']
            # Extract the exact recorded protocol prefix up to turn 3 (immediately after the double-faint
            # simultaneous replacement where Castform enters before Golduck).
            turn3_idx = raw_log.index('|turn|3')
            turn1_idx = raw_log.index('|turn|1')
            # Normalize foe HP lines to percentage form (owning-stream visibility) while preserving every
            # protocol event verbatim, including |-formechange| and both simultaneous-replacement |switch| lines.
            req1 = _request_packet(self.source, p1_names, 0, active_index=0)
            req3 = _request_packet(
                self.source,
                p1_names,
                0,
                active_index=1,
                hp_override={'forretress': 0, 'castform': 200},
            )
            own_cast_max = int(req3['side']['pokemon'][1]['condition'].split('/')[1])
            own_forr_max = int(req1['side']['pokemon'][0]['condition'].split('/')[1])
            lines = []
            for line in raw_log[: turn3_idx + 1]:
                if line == '|':
                    continue
                if line.startswith(('|tier|', '|rule|', '|raw|', '|teamsize|', '|player|')):
                    continue
                parts = line.split('|')
                if len(parts) > 4 and parts[1] == 'switch' and parts[2].startswith('p1a: Forretress'):
                    line = f'|switch|p1a: forretress|forretress, L80|{own_forr_max}/{own_forr_max}'
                elif len(parts) > 4 and parts[1] == 'switch' and parts[2].startswith('p1a: Castform'):
                    line = f'|switch|p1a: castform|castform, L80|{own_cast_max}/{own_cast_max}'
                elif len(parts) > 3 and parts[1] == '-damage' and parts[2].startswith('p1a: Castform'):
                    line = f'|-damage|p1a: castform|200/{own_cast_max}|[from] Spikes'
                elif len(parts) > 4 and parts[1] == 'switch' and parts[2].startswith('p2a: Pineco'):
                    line = '|switch|p2a: pineco|pineco, L80|100/100'
                elif len(parts) > 4 and parts[1] == 'switch' and parts[2].startswith('p2a: Golduck'):
                    line = '|switch|p2a: golduck|golduck, L80|100/100'
                elif len(parts) > 3 and parts[1] == '-formechange' and parts[2].startswith('p1a: Castform'):
                    parts[2] = 'p1a: castform'
                    line = '|'.join(parts)
                elif len(parts) > 2 and parts[2].startswith('p1a: Forretress'):
                    parts[2] = 'p1a: forretress'
                    if len(parts) > 4 and parts[4].startswith('p1a: Forretress'):
                        parts[4] = 'p1a: forretress'
                    if len(parts) > 4 and parts[4].startswith('p2a: Pineco'):
                        parts[4] = 'p2a: pineco'
                    line = '|'.join(parts)
                elif len(parts) > 2 and parts[2].startswith('p2a: Pineco'):
                    parts[2] = 'p2a: pineco'
                    if len(parts) > 4 and parts[4].startswith('p1a: Forretress'):
                        parts[4] = 'p1a: forretress'
                    line = '|'.join(parts)
                lines.append(line)
                if line == raw_log[turn1_idx]:
                    lines.append('|request|' + json.dumps(req1))
            lines.append('|request|' + json.dumps(req3))
            lines = tuple(lines)

            for revision, expected_name in (
                (rr.SUCCESSOR_REVISION, dec_type),
                (rr.CHAMPION_REVISION, 'Normal'),
            ):
                with self.subTest(fixture=filename, revision=revision[:8]):
                    public, made = self._materialize_protocol(
                        lines, req3, 0, p1_names, p2_names, revision=revision
                    )
                    self.assertEqual(public.materialization_payload['weather'], expected_weather)
                    self.assertEqual(
                        public.materialization_payload['sides']['p1']['liveTypeOverride'],
                        expected_override,
                    )
                    cast_slot = int(made.state.active[0, 0])
                    self.assertEqual(
                        np.asarray(made.state.types[0, 0, cast_slot]).tolist(),
                        [type_vocab.index(expected_name), 0],
                    )
                    world = world_battle_spec(
                        public.context.public_materialization_state, override, dex=self.dex
                    )
                    self.assertEqual(world.spec.side_one.pokemon[world.spec.side_one.active_index].types, (expected_name,))

    def test_december_world_battle_spec_binds_december_rule_with_no_default(self):
        """Named test 3: a December `world_battle_spec` world binds the authenticated December rule
        from `state.belief_engine.simulator_revision`; an April world binds April's; an unbound world
        (no belief-engine revision) is refused by name (REPLAY_RULES_REQUIRED), never given a default;
        an unregistered revision is refused."""
        lines, _, p1_names, p2_names = self._active_rainy_then_suppressor_lines(
            castform_seat='p1', suppressor_species='golduck', owner=0
        )
        override = _pack_override(self.source, p1_names, p2_names)

        # 1. December world binds described_rules(SUCCESSOR_REVISION) and keeps observed Water.
        dec_public = self._capture(lines, 0, revision=rr.SUCCESSOR_REVISION)
        seen_rules = []
        real_from_payload = battle_spec_from_payload

        def spy(*args, **kwargs):
            seen_rules.append(kwargs.get('replay_rules'))
            return real_from_payload(*args, **kwargs)

        with patch('pokezero.engine_world.battle_spec_from_payload', side_effect=spy):
            dec_world = world_battle_spec(dec_public.context.public_materialization_state, override, dex=self.dex)
        self.assertEqual(len(seen_rules), 1)
        self.assertIs(seen_rules[0], rr.described_rules(rr.SUCCESSOR_REVISION))
        self.assertEqual(dec_world.spec.side_one.pokemon[dec_world.spec.side_one.active_index].types, ('Water',))

        # 2. April world binds described_rules(CHAMPION_REVISION) and keeps main's Normal.
        apr_public = self._capture(lines, 0, revision=rr.CHAMPION_REVISION)
        seen_rules.clear()
        with patch('pokezero.engine_world.battle_spec_from_payload', side_effect=spy):
            apr_world = world_battle_spec(apr_public.context.public_materialization_state, override, dex=self.dex)
        self.assertEqual(len(seen_rules), 1)
        self.assertIs(seen_rules[0], rr.described_rules(rr.CHAMPION_REVISION))
        self.assertEqual(apr_world.spec.side_one.pokemon[apr_world.spec.side_one.active_index].types, ('Normal',))

        # 3. Unbound world (no belief-engine revision): refused by name, never a default to either revision.
        unbound_state = replace(
            apr_public.context.public_materialization_state,
            belief_engine=SimpleNamespace(
                simulator_revision=None,
                snapshot=apr_public.context.public_materialization_state.belief_engine.snapshot,
                knocked_off_keys=apr_public.context.public_materialization_state.belief_engine.knocked_off_keys,
            ),
        )
        with self.assertRaises(rr.ReplayRuleError) as refused:
            world_battle_spec(unbound_state, override, dex=self.dex)
        self.assertIn('REPLAY_RULES_REQUIRED', str(refused.exception))

        # 4. Also check the unobserved-forme half of the December rule on world_battle_spec:
        #    Castform in rain with no |-formechange| is Normal under December, Water under April and unbound.
        own_names = _team_order(self.source, 'castform')
        foe_names = _team_order(self.source, 'snorlax')
        req1 = _request_packet(self.source, own_names, 0, active_index=0)
        req2 = _request_packet(self.source, own_names, 0, active_index=0, pp_spent={('castform', 'raindance'): 1})
        cast_hp = req1['side']['pokemon'][0]['condition']
        unseen_lines = (
            '|gen|3',
            '|gametype|singles',
            '|start',
            f'|switch|p1a: castform|castform, L80|{cast_hp}',
            '|switch|p2a: snorlax|snorlax, L80|100/100',
            '|turn|1',
            '|request|' + json.dumps(req1),
            '|move|p1a: castform|Rain Dance|p1a: castform',
            '|-weather|RainDance',
            '|move|p2a: snorlax|Tackle|p1a: castform',
            '|-miss|p2a: snorlax|p1a: castform',
            '|-weather|RainDance|[upkeep]',
            '|upkeep',
            '|turn|2',
            '|request|' + json.dumps(req2),
        )
        unseen_override = _pack_override(self.source, own_names, foe_names)
        for revision, expected in (
            (rr.SUCCESSOR_REVISION, 'Normal'),
            (rr.CHAMPION_REVISION, 'Water'),
        ):
            with self.subTest(unseen_revision=revision):
                pub = self._capture(unseen_lines, 0, revision=revision)
                w = world_battle_spec(pub.context.public_materialization_state, unseen_override, dex=self.dex)
                self.assertEqual(w.spec.side_one.pokemon[w.spec.side_one.active_index].types, (expected,))
        # The same world with no belief-engine revision is refused by name, not derived either way.
        pub = self._capture(unseen_lines, 0, revision=rr.CHAMPION_REVISION)
        unseen_unbound = replace(
            pub.context.public_materialization_state,
            belief_engine=SimpleNamespace(
                simulator_revision=None,
                snapshot=pub.context.public_materialization_state.belief_engine.snapshot,
                knocked_off_keys=pub.context.public_materialization_state.belief_engine.knocked_off_keys,
            ),
        )
        with self.assertRaises(rr.ReplayRuleError) as refused:
            world_battle_spec(unseen_unbound, unseen_override, dex=self.dex)
        self.assertIn('REPLAY_RULES_REQUIRED', str(refused.exception))

        # 5. Unregistered non-None revision on state.belief_engine is refused, never defaulted.
        bad_state = replace(
            apr_public.context.public_materialization_state,
            belief_engine=SimpleNamespace(
                simulator_revision='0' * 40,
                snapshot=apr_public.context.public_materialization_state.belief_engine.snapshot,
                knocked_off_keys=apr_public.context.public_materialization_state.belief_engine.knocked_off_keys,
            ),
        )
        with self.assertRaises(rr.ReplayRuleError):
            world_battle_spec(bad_state, override, dex=self.dex)


if __name__ == '__main__':
    unittest.main()
