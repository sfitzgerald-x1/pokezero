"""Physical-only experimental level derivation; this does not qualify a search recipe."""
from contextlib import ExitStack
from dataclasses import replace
import copy
import hashlib
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import device_public_worlds as dw, public_opponent_levels as levels
from gpu_engine import phase_d_protocol_constructor as pc, phase_d_protocol_world as pw
from gpu_engine import prepare_pool as pp, world_split as ws
from pokezero import determinization as det
from pokezero.engine_world import unpack_team
from pokezero.gen3_damage import randbats_spread_details
from pokezero.showdown_fixture import pack_team
from pokezero.v5_teacher_public_root import PublicRoot
from tests.test_gpu_engine_device_public_worlds import compile_fixture, root_fixture, source_fixture
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION


def fixture(owner=0):
    source, _ = source_fixture()
    base = dict(hp=100, atk=100, **{'def': 100}, spa=100, spd=100, spe=100)
    source = replace(source, species_metadata={k: dict(gender='N', baseStats=base) for k in source.universes})
    mons = [det._fixture_from_variant_payload(u.variants[0].to_summary(), fallback_species=u.species,
            set_source=source, gender='N') for u in source.universes.values()]
    start = det.BattleStartOverride(player_teams={f'p{owner+1}': pack_team(mons[:6]),
                                                f'p{2-owner}': pack_team(mons[:6])})
    u = source.universe_for('Alpha')
    return source, start, ((0, u, tuple(enumerate(u.variants)), 'N', 'Alpha'),), base


class PhysicalLevels(unittest.TestCase):
    def test_both_seats_levels_stats_source_identity_and_private_bytes(self):
        for owner in (0, 1):
            source, start, rows, base = fixture(owner)
            saved = copy.deepcopy(source)
            for level in (79, 80, 81):
                with self.subTest(owner=owner, level=level):
                    view = np.full((1, 6), level, np.int32)
                    changed, notes = levels.physical_start(start, owner=owner, source=source, rows=rows, levels=view)
                    own, foe = f'p{owner+1}', f'p{2-owner}'
                    self.assertEqual(changed.player_teams[own], start.player_teams[own])
                    self.assertEqual(changed.player_teams[foe].split(']')[1:], start.player_teams[foe].split(']')[1:])
                    old, new = unpack_team(start.player_teams[foe])[0], unpack_team(changed.player_teams[foe])[0]
                    self.assertEqual((new.moves, new.ability, new.item), (old.moves, old.ability, old.item))
                    self.assertEqual(new.level, level)
                    expected = randbats_spread_details(base, level=level, moves=old.moves, item=old.item, has_physical_attack=True)
                    self.assertEqual(new.evs, expected.evs); self.assertEqual(new.ivs, expected.ivs)
                    self.assertEqual(det._computed_stats(base, evs=new.evs, ivs=new.ivs, level=level), expected.stats)
                    self.assertEqual(pw._drawn_indices(NS(original=source), old), (0,))
                    self.assertEqual(pw._drawn_indices(NS(original=source), new), (0,) if level == 80 else ())
                    self.assertEqual(notes, () if level == 80 else (dict(slot=0, source_level=80, public_level=level),))
                    if level == 80: self.assertIs(changed, start)
                    self.assertEqual(source, saved)
                    np.testing.assert_array_equal(view, np.full((1, 6), level, np.int32))

    def test_hidden_power_and_level_dependent_hp_ev_recipe_keep_other_packed_fields(self):
        source, start, _, base = fixture()
        universe = source.universe_for('Alpha')
        variant = replace(universe.variants[0], moves=('hiddenpowerfire', 'substitute', 'rest', 'protect'), item='salacberry')
        source = replace(source, universes={**source.universes, 'alpha': replace(universe, variants=(variant,))})
        mon = det._fixture_from_variant_payload(variant.to_summary(), fallback_species='Alpha', set_source=source, gender='N')
        entry = pack_team((mon,)).split('|'); entry[11] = '0'
        start = replace(start, player_teams={**start.player_teams, 'p2': '|'.join(entry)})
        rows = ((0, source.universe_for('Alpha'), ((0, variant),), 'N', 'Alpha'),)
        hp_evs = set()
        for level in (79, 80, 81):
            changed, _ = levels.physical_start(start, owner=0, source=source, rows=rows, levels=np.full((1, 6), level, np.int32))
            fields = changed.player_teams['p2'].split('|')
            self.assertEqual([x for i, x in enumerate(fields) if i not in (6, 8, 10)],
                             [x for i, x in enumerate(entry) if i not in (6, 8, 10)])
            out = unpack_team(changed.player_teams['p2'])[0]
            expected = randbats_spread_details(base, level=level, moves=variant.moves, item=variant.item, has_physical_attack=False)
            self.assertEqual(out.evs, expected.evs); self.assertEqual(out.ivs, expected.ivs)
            self.assertEqual(expected.stats['hp'] % 4, 0)
            hp_evs.add(out.evs['hp'])
        self.assertGreater(len(hp_evs), 1)

    def test_invalid_level_missing_identity_and_off_source_draw_refuse(self):
        source, start, rows, _ = fixture()
        for values in (np.full((1, 6), True), np.full((1, 6), 79.5), np.full((1, 6), 79.0)):
            with self.assertRaisesRegex(ValueError, 'integral non-boolean'):
                levels.physical_start(start, owner=0, source=source, rows=rows, levels=values)
        for level in (0, 101):
            with self.assertRaisesRegex(ValueError, 'outside'):
                levels.physical_start(start, owner=0, source=source, rows=rows, levels=np.full((1, 6), level, np.int32))
        with self.assertRaisesRegex(ValueError, 'contradicts public source facts'):
            levels.physical_start(start, owner=0, source=source,
                rows=((0, rows[0][1], ((1, rows[0][1].variants[1]),), 'N', 'Alpha'),),
                levels=np.full((1, 6), 79, np.int32))
        for field, value in ((2, 'unknownitem'), (3, 'unknownability'), (4, 'unknownmove'), (10, '79')):
            entry = start.player_teams['p2'].split(']')[0].split('|'); entry[field] = value
            bad = replace(start, player_teams={**start.player_teams, 'p2': '|'.join(entry)})
            with self.assertRaisesRegex(ValueError, 'original source variant'):
                levels.physical_start(bad, owner=0, source=source, rows=rows, levels=np.full((1, 6), 79, np.int32))
        bad = replace(start, player_teams={**start.player_teams, 'p2': ']'.join(start.player_teams['p2'].split(']')[1:])})
        with self.assertRaisesRegex(ValueError, 'missing public'):
            levels.physical_start(bad, owner=0, source=source, rows=rows, levels=np.full((1, 6), 79, np.int32))

    def test_public_history_payload_and_readout_must_agree(self):
        source, _, rows, _ = fixture()
        values = np.full((1, 6), 79, np.int32)
        line = '|switch|p2a: Alpha|Alpha, L79|100/100'
        payload = {'sides': {'p2': {'pokemon': [dict(species='Alpha', details='Alpha, L79')]}}}
        args = dict(owner=0, source=source, lines=(line, line.replace('|switch|', '|drag|')), payload=payload)
        np.testing.assert_array_equal(levels.checked_levels(rows, values, **args), values)
        for suffix in ('|switch|p2a: Alpha|Alpha, L81|100/100', '|replace|p2a: Alpha|Beta, L79|100/100',
                       '|-transform|p2a: Alpha|p1a: Beta', '|-formechange|p2a: Alpha|Beta'):
            with self.assertRaises(ValueError):
                levels.checked_levels(rows, values, **{**args, 'lines': (line, suffix)})
        for details in ('Alpha, L80', 'Alpha, L79.5', 'Alpha, L79, L79', 'Alpha, L0', 'Alpha, L101'):
            with self.assertRaises(ValueError):
                levels.checked_levels(rows, values, **{**args, 'payload': {'sides': {'p2': {
                    'pokemon': [dict(species='Alpha', details=details)]}}}})
        for bad in (np.full((1, 6), True), np.full((1, 6), 79.0), np.full((1, 6), 80, np.int32)):
            with self.assertRaises(ValueError):
                levels.checked_levels(rows, bad, **args)
        # An omitted level is the protocol's explicit default, 100, not source level.
        np.testing.assert_array_equal(levels.checked_levels(rows, np.full((1, 6), 100, np.int32), owner=0,
            source=source, lines=('|switch|p2a: Alpha|Alpha|100/100',),
            payload={'sides': {'p2': {'pokemon': [dict(species='Alpha', details='Alpha')]}}}),
            np.full((1, 6), 100, np.int32))

    def test_revealed_join_relaxes_only_level_and_default_is_unchanged(self):
        root, _ = root_fixture(); source = compile_fixture()
        original = dw._revealed(root, source)
        view = {**root.view, 'level': np.full((1, 6), 79, np.int32)}
        changed = replace(root, view=view)
        with self.assertRaisesRegex(ValueError, 'no source-consistent'):
            dw._revealed(changed, source)
        self.assertEqual(dw._revealed(changed, source, experimental_public_level_worlds=True), original)
        for name, value in (('error', np.ones(1, np.int32)), ('belief_mask', np.zeros((1, 6, 2), np.uint32))):
            with self.assertRaises(ValueError):
                dw._revealed(replace(changed, view={**view, name: value}), source, experimental_public_level_worlds=True)
        # Each public fact is source-valid in isolation, but this pair is contradictory.
        ability = np.zeros((1, 6), np.int32); ability[0, 0] = 1
        item = np.zeros((1, 6), np.int32); item[0, 0] = 2
        with self.assertRaisesRegex(ValueError, 'no source-consistent'):
            dw._revealed(replace(changed, view={**view, 'ability': ability, 'item': item}), source,
                         experimental_public_level_worlds=True)

    def test_protocol_checks_original_support_and_derives_only_when_enabled(self):
        source, start, rows, _ = fixture()
        _, metadata = source_fixture()
        detached, _ = root_fixture()
        detached = replace(detached, own={**detached.own, 'species': np.arange(1, 7, dtype=np.int32)},
                           view={**detached.view, 'level': np.full((1, 6), 79, np.int32)})
        lines = ('|switch|p2a: Alpha|Alpha, L79|100/100', '|turn|1')
        payload = {'sides': {'p2': {'pokemon': [dict(species='Alpha', details='Alpha, L79')]}}}
        state = NS(belief_engine=NS(set_source=source, simulator_revision=ENGINE_MECHANICS_REVISION), self_request={})
        root = PublicRoot(detached.address, hashlib.sha256(''.join(x+'\n' for x in lines).encode()).hexdigest(),
                          NS(public_materialization_state=state), payload, ())
        inputs = pw.ProtocolInputs(detached, lines, NS(source=NS(source_hash=source.metadata.source_hash), dex=None),
                                   metadata, NS(original=source))
        for enabled in (False, True):
            for support in ((True, False), (False, True)):
                with self.subTest(enabled=enabled, support=support), ExitStack() as stack:
                    for name, result in (('_removed_items', {}), ('preflight_checks', ()), ('_preflight', None),
                                         ('_project_effects', ({}, (), (), False, False, {}, False)), ('_sleep_origins', {}),
                                         ('_law', 3), ('_law_row', None), ('_law_posteriors', {'posts': {'alpha': NS(support=support)}})):
                        stack.enter_context(patch.object(pw, name, return_value=result))
                    stack.enter_context(patch.object(pw.tail, 'facts', return_value={}))
                    stack.enter_context(patch.object(pw.public_worlds, '_revealed', return_value=rows))
                    stack.enter_context(patch.object(pw.transform_facts, 'public_slots', return_value=()))
                    derive = stack.enter_context(patch.object(levels, 'physical_start', wraps=levels.physical_start))
                    mapper = stack.enter_context(patch.object(pw, 'battle_spec_from_payload', side_effect=ValueError('reached-mapper')))
                    made = pw.materialize_protocol(root, start,
                        inputs=replace(inputs, memo={}, experimental_public_level_worlds=enabled), seed=1)
                    if support[0]:
                        self.assertEqual(made.refusals, ('reached-mapper',)); mapper.assert_called_once()
                        mapped_start = mapper.call_args.args[1]
                        self.assertEqual(unpack_team(mapped_start.player_teams['p2'])[0].level, 79 if enabled else 80)
                        self.assertEqual(mapped_start.player_teams['p1'], start.player_teams['p1'])
                        if enabled:
                            derive.assert_called_once(); self.assertIs(derive.call_args.args[0], start)
                        else:
                            derive.assert_not_called(); self.assertEqual(mapped_start, start)
                    else:
                        self.assertEqual(made.refusals, ('sampled-foe-outside-b2-public-posterior',))
                        derive.assert_not_called(); mapper.assert_not_called()


class ModePlumbing(unittest.TestCase):
    def constructor(self, **kwargs):
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        catalog = NS(masks=NS(set_posterior_law=None))
        kwargs.setdefault('actor_contract',
                          pc.ActorContract.for_set_source('sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION))
        return pc.ProtocolConstructor(catalog=catalog, source=NS(original=None), metadata={}, owning_config=None,
                                      count=2, functions=NS(catalog=catalog), **kwargs)

    def test_default_off_boolean_guard_and_oracle_exclusion(self):
        self.assertFalse(self.constructor().experimental_public_level_worlds)
        self.assertFalse(pw.ProtocolInputs(None, (), None, {}, None).experimental_public_level_worlds)
        for bad in (None, 0, 1, 'true'):
            with self.assertRaisesRegex(ValueError, 'must be a bool'):
                self.constructor(experimental_public_level_worlds=bad)
        with self.assertRaisesRegex(ValueError, 'do not support oracle'):
            self.constructor(experimental_public_level_worlds=True, allow_oracle=True)

    def test_existing_positional_inputs_keep_batch_and_reuse_without_enabling_mode(self):
        inputs = pw.ProtocolInputs(None, (), None, {}, None, {}, None, {}, None, None, None, 'archived', True, True)
        self.assertTrue(inputs.batch_host_states)
        self.assertTrue(inputs.reuse_materialization_facts)
        self.assertFalse(inputs.experimental_public_level_worlds)

    def test_prepared_transport_and_binding_disagree_fail_closed(self):
        public = NS(context=NS(battle_id='b'), owner_lines_sha256='wire')
        root = NS(address='address', source_binding_sha256='bound')
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                con = self.constructor(experimental_public_level_worlds=enabled)
                matching = pc.PreparedRoot(public, root, (), (), 2, con.seed,
                                          experimental_public_level_worlds=enabled)
                mismatched = replace(matching, experimental_public_level_worlds=not enabled)
                with patch.object(pw, 'world_range', return_value='range') as call:
                    with self.assertRaisesRegex(ValueError, 'another experimental'):
                        con.sample_range(mismatched, 0, 2)
                    call.assert_not_called()
                    self.assertEqual(con.sample_range(pp.pickle.loads(pp.dumps(matching)), 0, 2), 'range')
                    self.assertIs(call.call_args.kwargs.get('experimental_public_level_worlds', False), enabled)
                blob = pp.dumps((public, root, (), 1, 0, 2, 2,
                                 dict(experimental_public_level_worlds=not enabled), {}))
                with self.assertRaisesRegex(ValueError, 'another experimental'):
                    ws.worker_range(con, blob)
                pool = pp.PreparePool('unused:factory', dict(experimental_public_level_worlds=not enabled), workers=1)
                with self.assertRaisesRegex(ValueError, 'another experimental'):
                    pool.attach_local(con)
        a = pw.world_range_binding(public, root, 1, 'game', None)
        b = pw.world_range_binding(public, root, 1, 'game', None, experimental_public_level_worlds=True)
        self.assertEqual(b, a + (('experimental_public_level_worlds', True),))
        self.assertIn('experimental_public_level_worlds', pp.IDENTITY)
        self.assertIn('experimental_public_level_worlds', ws.RANGE_OPTIONS)

    def test_real_world_range_passes_both_modes_into_protocol_inputs(self):
        from gpu_engine import v5_public_world
        from tests.test_depthn_world_range import WorldRanges
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                con, prepared = WorldRanges().fixture(count=2)
                con.experimental_public_level_worlds = enabled
                prepared = replace(prepared, experimental_public_level_worlds=enabled)
                seen = []
                def materialize(root, start, *, prepared, **kwargs):
                    self.assertIs(type(prepared), pw.ProtocolInputs)
                    seen.append(prepared.experimental_public_level_worlds)
                    return pw.ProtocolWorld(None, None, ('test-mapper-boundary',))
                with patch.object(pw, '_gen3_randbat_belief_start_override_result', return_value=('draw', None)), \
                        patch.object(v5_public_world, 'materialize', side_effect=materialize):
                    part = con.sample_range(prepared, 0, 2)
                self.assertEqual(seen, [enabled, enabled])
                self.assertEqual([w.refusals for w in part.worlds], [('test-mapper-boundary',)] * 2)

    def test_ready_events_accept_legacy_off_in_both_orders_and_after_restart(self):
        base = dict(jax='test', platforms=['cpu'], x64=False, matmul_precision='highest', binding='same', count=2)
        legacy, explicit = dict(base), dict(base, experimental_public_level_worlds=False)
        for first, second in ((legacy, explicit), (explicit, legacy)):
            with self.subTest(first=first):
                pool = pp.PreparePool('unused:factory', {}, workers=2)
                for index, ident in enumerate((first, second)):
                    worker = pool.workers[index]
                    self.assertEqual(pool.handle(('pool', index, worker.generation, ('ready', ident))), [])
                    self.assertEqual(worker.state, 'ready')
                self.assertIs(pool.identity['experimental_public_level_worlds'], False)
                # The same worker incarnation may restart with the other version's spelling of OFF.
                worker = pool.workers[0]
                worker.generation += 1; worker.state = 'starting'
                pool.handle(('pool', 0, worker.generation, ('ready', second)))
                pool.wait_ready()
                self.assertEqual(worker.state, 'ready')

    def test_ready_events_refuse_opposite_modes_in_both_orders(self):
        base = dict(jax='test', platforms=['cpu'], x64=False, matmul_precision='highest', binding='same', count=2)
        for off in (dict(base), dict(base, experimental_public_level_worlds=False)):
            on = dict(base, experimental_public_level_worlds=True)
            for first, second in ((off, on), (on, off)):
                with self.subTest(first=first, second=second):
                    pool = pp.PreparePool('unused:factory', {}, workers=2)
                    for index, ident in enumerate((first, second)):
                        worker = pool.workers[index]
                        pool.handle(('pool', index, worker.generation, ('ready', ident)))
                    self.assertEqual(pool.workers[0].state, 'ready')
                    self.assertEqual(pool.workers[1].state, 'failed')
                    with self.assertRaisesRegex(RuntimeError, 'another identity'):
                        pool.wait_ready()

    def test_remote_only_pool_requires_consumer_level_mode(self):
        import jax
        from gpu_engine.depthn_live_search import DepthNLiveSearch
        for consumer in (False, True):
            for reported in (False, True):
                with self.subTest(consumer=consumer, reported=reported):
                    search = NS(constructor=self.constructor(experimental_public_level_worlds=consumer),
                                device='cpu', binding='original-binding', W=2,
                                _redaction=lambda: {}, pricer_identity={'matmul_precision': 'highest'}, pool=None)
                    ident = dict(binding='original-binding', count=2, matmul_precision='highest',
                                 x64=bool(jax.config.jax_enable_x64), experimental_public_level_worlds=reported)
                    # No local slot: check every remote identity, not merely the first.
                    first = NS(index=0, state='ready', ident={**ident, 'experimental_public_level_worlds': consumer})
                    second = NS(index=1, state='ready', ident=ident)
                    pool = NS(workers=[first, second], local=None, options={'device': 'cpu', 'redaction': {}})
                    if consumer == reported:
                        DepthNLiveSearch.attach_pool(search, pool)
                        self.assertIs(search.pool, pool)
                    else:
                        with self.assertRaisesRegex(ValueError, 'worker 1 uses another experimental'):
                            DepthNLiveSearch.attach_pool(search, pool)
                        self.assertIsNone(search.pool)
                    self.assertEqual(search.binding, 'original-binding')
                    # Legacy off identities preserve the existing default-off binding contract.
                    if not consumer and not reported:
                        for worker in pool.workers:
                            worker.ident.pop('experimental_public_level_worlds')
                        DepthNLiveSearch.attach_pool(search, pool)
                        self.assertIs(search.pool, pool)

    def test_off_and_on_inputs_cannot_reuse_each_others_memo(self):
        off = pw.ProtocolInputs(None, (), None, {}, None, reuse_materialization_facts=True)
        on = replace(off, experimental_public_level_worlds=True)
        root = object()
        self.assertIs(on.memo, off.memo)
        self.assertEqual(pw._once(off, root, 'revealed', lambda: 'off'), 'off')
        self.assertEqual(pw._once(on, root, 'revealed', lambda: 'on'), 'on')
        calls = []
        def compute():
            calls.append(1); return len(calls)
        self.assertEqual(pw._range_fact(off, root, compute), 1)
        self.assertEqual(pw._range_fact(on, root, compute), 2)
        self.assertEqual(pw._range_fact(off, root, compute), 1)

    def test_cli_help_and_worker_payload_are_explicitly_not_playable(self):
        from scripts import depthn_live_server as server
        parser = server.parser(); option = parser._option_string_actions['--experimental-public-level-worlds']
        self.assertIs(option.default, False)
        self.assertIn('NOT SUFFICIENT FOR PLAY', option.help)
        self.assertIn('screens or ladder', option.help)
        self.assertIn('experimental_public_level_worlds', server.CONSTRUCTOR_ARGUMENTS)
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        args = NS(rung='DN2W16', seed=1, saved_root_admission=True, experimental_public_level_worlds=True,
                  set_source='sets-24c80eef', mechanics_revision=ENGINE_MECHANICS_REVISION)
        with patch.object(pc, 'load_inputs', return_value=(None, None, {}, None)), patch.object(pc, 'ProtocolConstructor') as construct:
            server.build_constructor(args)
            self.assertIs(construct.call_args.kwargs['experimental_public_level_worlds'], True)


if __name__ == '__main__':
    unittest.main()
