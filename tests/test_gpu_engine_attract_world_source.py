"""An infatuation's source on constructed worlds: bound from the world's own coordinates, or the world refuses."""
from dataclasses import replace
import re
import unittest
from unittest.mock import patch

import jax
import numpy as np

from gpu_engine import attract_world_source as attract
from gpu_engine import device_public_worlds as plans, phase_d_live_worlds as live
from gpu_engine import phase_d_protocol_world as protocol, phase_d_tail as tail, v5_hypothetical_state as mapping
from gpu_engine.state import ATTRACT, LEECH_SEED, empty_state
from pokezero.v5_contract import DecisionAddress


def host_state(**changes):
    state = jax.tree.map(np.asarray, empty_state(1))
    arrays = {name: np.array(value, copy=True) for name, value in state._asdict().items()}
    arrays['hp'][:] = 100
    for name, edit in changes.items():
        edit(arrays[name])
    return type(state)(**arrays)


def leaves(state, *, without=()):
    return {name: np.asarray(value).tobytes() for name, value in state._asdict().items() if name not in without}


class HelperTests(unittest.TestCase):
    def test_no_infatuation_is_neutral_and_moves_nothing_else(self):
        for state in (host_state(), host_state(volatile=lambda v: v.__setitem__((0, 1, 0), LEECH_SEED))):
            bound = attract.bind_state(state)
            self.assertEqual(np.asarray(bound.attract_source).tolist(), [[[-1]*6]*2])
            self.assertEqual(leaves(bound), leaves(state))

    def test_fills_the_opposing_physical_active_on_both_seats_and_resets_donor_values(self):
        for holder in (0, 1):
            def place(active):
                active[0, holder] = 2
                active[0, 1-holder] = 4
            def donor(source):
                source[0, holder, 2] = 1        # a donor's opposing coordinate is never kept
                source[0, 1-holder, 5] = 3      # nor a stale value on a non-holder
            state = host_state(active=place, attract_source=donor,
                volatile=lambda v: v.__setitem__((0, holder, 2), ATTRACT | LEECH_SEED))
            bound = attract.bind_state(state)
            expected = np.full((1, 2, 6), -1, np.int32)
            expected[0, holder, 2] = 4
            np.testing.assert_array_equal(np.asarray(bound.attract_source), expected)
            self.assertEqual(leaves(bound, without=('attract_source',)), leaves(state, without=('attract_source',)))
            arrays = state._asdict()
            arrays = {name: np.array(value, copy=True) for name, value in arrays.items()}
            attract.bind_arrays(arrays)
            np.testing.assert_array_equal(arrays['attract_source'], expected)

    def test_device_state_keeps_device_leaves_and_equal_values(self):
        state = host_state(volatile=lambda v: v.__setitem__((0, 1, 0), ATTRACT))
        device = jax.tree.map(jax.numpy.asarray, state)
        bound = attract.bind_state(device)
        self.assertIsInstance(bound.attract_source, jax.Array)
        np.testing.assert_array_equal(np.asarray(bound.attract_source), np.asarray(attract.bind_state(state).attract_source))

    def test_refusals(self):
        def faint_foe(hp):
            hp[0, 0, 0] = 0
        cases = (
            (dict(volatile=lambda v: v.__setitem__((0, 1, 0), ATTRACT), hp=faint_foe), attract.AMBIGUOUS),
            (dict(volatile=lambda v: v.__setitem__((0, 1, 3), ATTRACT)), attract.NOT_ACTIVE),
            (dict(volatile=lambda v: v.__setitem__((0, 1, 0), ATTRACT), hp=lambda hp: hp.__setitem__((0, 1, 0), 0)),
             attract.HOLDER_FAINTED),
            (dict(volatile=lambda v: v.__setitem__((0, 1, 0), ATTRACT), active=lambda a: a.__setitem__((0, 0), -1)),
             attract.AMBIGUOUS),
        )
        for changes, reason in cases:
            state = host_state(**changes)
            with self.assertRaisesRegex(ValueError, reason):
                attract.bind_state(state)
            arrays = {name: np.array(value, copy=True) for name, value in state._asdict().items()}
            with self.assertRaisesRegex(ValueError, reason):
                attract.bind_arrays(arrays)
        # The same fainted opposing active without an infatuation is not this helper's refusal.
        attract.bind_state(host_state(hp=faint_foe))

    def test_leaf_is_required(self):
        state = host_state()
        for bad in (None, np.full((1, 2, 6), -1, np.int64), np.full((1, 2, 5), -1, np.int32)):
            arrays = {name: np.array(value, copy=True) for name, value in state._asdict().items()}
            arrays['attract_source'] = bad
            with self.assertRaisesRegex(ValueError, 'leaf missing or malformed'):
                attract.bind_arrays(arrays)
        arrays.pop('attract_source')
        with self.assertRaisesRegex(ValueError, 'leaf missing or malformed'):
            attract.bind_arrays(arrays)

    def test_donor_roots_never_carry_the_leaf(self):
        self.assertNotIn(attract.FIELD, plans.OWN_MON_FIELDS + plans.OWN_SIDE_FIELDS)

    def test_reconstruction_builders_only(self):
        # Binding is for reconstructed roots; a step never rebinds a source.
        from pathlib import Path
        root = Path(attract.__file__).resolve().parent
        users = sorted(path.name for path in root.glob('*.py')
                       if re.search(rb'^\s*(from|import)\b[^\n]*\battract_world_source\b', path.read_bytes(), re.M))
        self.assertEqual(users, ['device_public_world_state.py', 'phase_d_protocol_world.py', 'v5_hypothetical_state.py'])


class SimulatorTranscriptTests(unittest.TestCase):
    """Recorded December simulator games: the source (Cute Charm, slot 4) leaves, its entrant faints to Spikes, the
    holder keeps the bit, and the source returns. Each case is the request served at that boundary."""

    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        cls.cases = json.loads((Path(__file__).parent / 'fixtures' / 'attract_source_return_transcripts.json').read_text())

    def _coordinates(self, case):
        def fill(name):
            def edit(array):
                for side, key in enumerate(('p1', 'p2')):
                    for slot, mon in enumerate(case['mons'][key]):
                        if name == 'hp':array[0, side, slot] = mon['hp']
                        elif mon['attract']:array[0, side, slot] = ATTRACT
            return edit
        def active(array):
            array[0] = case['active']
        return host_state(hp=fill('hp'), volatile=fill('volatile'), active=active)

    def _payload(self, case):
        sides = {}
        for side, key in enumerate(('p1', 'p2')):
            mon = case['mons'][key][case['active'][side]]
            sides[key] = dict(pokemon=[dict(active=True, condition='0 fnt' if mon['hp'] == 0 else f"{mon['hp']}/{mon['maxhp']}")],
                              volatiles=[])
        return dict(turn=case['turn'], selfPlayer='p1', selfRequestKind='force-switch', pendingBatonPassSides=[],
                    wishSetTurns={}, sides=sides)

    def test_intermediate_request_is_refused_and_the_returned_source_is_bound(self):
        for name in ('switch', 'drag'):
            case = self.cases[name]
            request, peer = case['requests']
            self.assertEqual((request.get('forceSwitch'), peer.get('wait')), ([True], True))   # the holder is never asked
            # The protocol route's replacement gate already refuses both recorded windows (a queued holder action;
            # a drag), before any world exists.
            with self.assertRaisesRegex(ValueError, 'PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE'):
                tail.replacement_phase(request, self._payload(case), tuple(case['lines']))
            # Independently, a world at these coordinates (holder's bit, opposing fainted entrant) refuses.
            state = self._coordinates(case)
            self.assertEqual(int(state.hp[0, 0, case['active'][0]]), 0)
            with self.assertRaisesRegex(ValueError, attract.AMBIGUOUS):
                attract.bind_state(state)
        returned = self.cases['switch_returned']
        self.assertTrue(all('active' in request for request in returned['requests']))
        bound = attract.bind_state(self._coordinates(returned))
        expected = np.full((1, 2, 6), -1, np.int32)
        expected[0, 1, returned['active'][1]] = returned['active'][0]
        np.testing.assert_array_equal(np.asarray(bound.attract_source), expected)
        self.assertIn('|-activate|p2a: Skarmory|move: Attract|[of] p1a: Clefable',
                      self.cases['drag']['lines'])   # the source's identity, which the returned active carries


class TruantWorldTests(unittest.TestCase):
    """Truant's clock and its volatile are one fact on a constructed world (the before-move check and Pursuit read
    the TRUANT bit)."""

    def test_protocol_transform_history_keeps_the_copied_truant_bit_with_its_clock(self):
        from types import SimpleNamespace
        from gpu_engine.state import TRUANT
        metadata = dict(vocabulary=dict(abilities=('', 'truant'), moves=('',), items=('',)))
        for owner in (0, 1):
            foe = 1-owner
            for loaf in (True, False):
                def place(active):
                    active[0, foe] = 3
                def ability(values):
                    values[0, foe, 3] = 1
                def flag(transformed):
                    transformed[0, foe] = True
                def stale(volatile):
                    volatile[0, foe, 3] = (0 if loaf else TRUANT) | LEECH_SEED   # a donor's opposite bit is replaced
                state = host_state(active=place, ability=ability, transformed=flag, volatile=stale)
                port = SimpleNamespace(known=np.ones((1, 2), bool), loaf=np.full((1, 2), loaf))
                public = SimpleNamespace(public_port=port, active_slot=np.zeros((1, 2), np.int32),
                                         last_moves=np.zeros((1, 2, 6), np.int32))
                detached = SimpleNamespace(public=public, address=SimpleNamespace(owner=owner))
                made = protocol._transform_history(state, detached, metadata)
                self.assertEqual(bool(np.asarray(made.truant_loaf)[0, foe, 3]), loaf)
                self.assertEqual(int(np.asarray(made.volatile)[0, foe, 3]), (TRUANT if loaf else 0) | LEECH_SEED)
                unknown = SimpleNamespace(public_port=SimpleNamespace(known=np.zeros((1, 2), bool), loaf=port.loaf),
                                          active_slot=public.active_slot, last_moves=public.last_moves)
                with self.assertRaisesRegex(ValueError, 'PUBLIC_TRANSFORM_TRUANT_PHASE_UNAVAILABLE'):
                    protocol._transform_history(state, SimpleNamespace(public=unknown, address=detached.address), metadata)

    def test_typed_mapper_writes_the_truant_clock_and_bit_together(self):
        from test_gpu_engine_v5_public_world import TypedMappingTests
        from gpu_engine.state import TRUANT
        spec, metadata = TypedMappingTests().fixture()
        mon = spec.side_one.pokemon[0]
        args = dict(metadata=metadata, seed=7, turn=2, active_turns=(1, 1), happiness=((255, 255), (255,)))
        base = replace(spec, side_one=replace(spec.side_one, pokemon=(mon, mon), active_index=1))
        for host in (False, True):
            arrays = (lambda: protocol._host_arrays(7, None)) if host else None
            for loafing in (False, True):
                side = replace(base.side_one, volatile_statuses=('truant',) if loafing else ())
                mapped = mapping.map_spec(replace(base, side_one=side), arrays=arrays, **args)
                self.assertFalse(mapped.refusals)
                self.assertEqual(np.asarray(mapped.state.truant_loaf).tolist(), [[[False, loafing] + [False]*4, [False]*6]])
                self.assertEqual(np.asarray(mapped.state.volatile).tolist(), [[[0, TRUANT if loafing else 0] + [0]*4, [0]*6]])


class OfflineRealignTests(unittest.TestCase):
    def test_true_world_realign_moves_our_source_with_the_foe_permutation(self):
        from types import SimpleNamespace
        from scripts import v2_offline_view_parity as parity
        sigma = (0, 3, 1, 2, 4, 5)
        def place(active):
            active[0, 0] = 1
            active[0, 1] = 2
        def bits(volatile):
            volatile[0, 0, 1] = ATTRACT
            volatile[0, 1, 2] = ATTRACT
        state = attract.bind_state(host_state(active=place, volatile=bits))
        self.assertEqual(np.asarray(state.attract_source).tolist(), [[[-1, 2, -1, -1, -1, -1], [-1, -1, 1, -1, -1, -1]]])
        moved, active = parity.realign(SimpleNamespace(state=state), sigma, [{}]*6, 0)
        self.assertEqual(active, sigma[2])
        # Ours names the foe's real index; the foe holder's cell follows the permutation and still names our slot.
        self.assertEqual(np.asarray(moved.attract_source).tolist(), [[[-1, sigma[2], -1, -1, -1, -1], [-1, 1, -1, -1, -1, -1]]])
        np.testing.assert_array_equal(np.asarray(attract.bind_state(moved).attract_source), np.asarray(moved.attract_source))


class TypedMapperTests(unittest.TestCase):
    def test_map_spec_fills_and_a_restored_fainted_cursor_refuses(self):
        from test_gpu_engine_v5_public_world import TypedMappingTests
        spec, metadata = TypedMappingTests().fixture()
        mon = spec.side_one.pokemon[0]
        args = dict(metadata=metadata, seed=7, turn=2, active_turns=(1, 1))
        plain = replace(spec, side_one=replace(spec.side_one, pokemon=(mon, mon), active_index=1))
        held = replace(plain, side_one=replace(plain.side_one, volatile_statuses=('attract',)))
        for host in (False, True):
            arrays = (lambda: protocol._host_arrays(7, None)) if host else None
            neutral = mapping.map_spec(plain, held_volatiles=True, arrays=arrays, happiness=((255, 255), (255,)), **args)
            self.assertFalse(neutral.refusals)
            self.assertEqual(np.asarray(neutral.state.attract_source).tolist(), [[[-1]*6]*2])
            mapped = mapping.map_spec(held, held_volatiles=True, arrays=arrays, happiness=((255, 255), (255,)), **args)
            self.assertFalse(mapped.refusals)
            self.assertEqual(np.asarray(mapped.state.attract_source).tolist(), [[[-1, 0, -1, -1, -1, -1], [-1]*6]])
            # Source-faint/hazard boundary: the mapper fills against its storage cursor; the protocol world's final
            # bind sees the restored fainted cursor and refuses.
            original = replace(held, side_two=replace(held.side_two, pokemon=(replace(mon, hp=0), mon)))
            facts = dict(replacement=dict(pending_residual=False, queued_actor=-1, turn=1, ages=(1, 1), queued_run_switch=(False, False)),
                         fresh_substitutes={}, substitute_origins={}, wish_set_turns={}, turn=2)
            projected, cursors = tail.mapping_spec(original, facts['replacement'])
            pending = mapping.map_spec(projected, held_volatiles=True, arrays=arrays, happiness=((255, 255), (255, 255)), **args)
            self.assertFalse(pending.refusals)
            restored = tail.restore(pending.state, original, cursors, facts, metadata=metadata, checks=[])
            self.assertEqual(int(restored.volatile[0, 0, 1]) & ATTRACT, ATTRACT)
            with self.assertRaisesRegex(ValueError, attract.AMBIGUOUS):
                attract.bind_state(restored)
            plain_original = replace(plain, side_two=replace(plain.side_two, pokemon=(replace(mon, hp=0), mon)))
            projected, cursors = tail.mapping_spec(plain_original, facts['replacement'])
            pending = mapping.map_spec(projected, held_volatiles=True, arrays=arrays, happiness=((255, 255), (255, 255)), **args)
            restored = tail.restore(pending.state, plain_original, cursors, facts, metadata=metadata, checks=[])
            self.assertEqual(np.asarray(attract.bind_state(restored).attract_source).tolist(), [[[-1]*6]*2])


class PublicWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_phase_d_device_worlds import WorldsTests
        WorldsTests.setUpClass()
        cls.helper = WorldsTests()

    def _root(self, owner, wire=()):
        h = self.helper
        adapter, request = h.adapter(owner), h.request(owner)
        adapter.feed(wire)
        return live.from_b2(adapter, request, h.source, h.metadata, address=DecisionAddress(1, 0, owner))

    def test_sampled_worlds_bind_each_worlds_own_opposing_active_and_change_nothing_else(self):
        h = self.helper
        for owner in (0, 1):
            for holder in (owner, 1-owner):
                name, source = ('Alpha', 'Beta') if holder == owner else ('Beta', 'Alpha')
                root = self._root(owner, (f'|-start|p{holder+1}a: {name}|Attract|[of] p{2-holder}a: {source}',))
                public = [np.asarray(x).tobytes() for x in jax.tree.leaves(root.public)]
                made = live.sample_worlds(root, h.source, h.tables, count=16, seed=17)
                self.assertTrue(made.fully_constructed, [w.refusals for w in made.worlds])
                for world in made.worlds:
                    expected = np.full((1, 2, 6), -1, np.int32)
                    expected[0, holder, int(world.state.active[0, holder])] = int(world.state.active[0, 1-holder])
                    np.testing.assert_array_equal(np.asarray(world.state.attract_source), expected)
                # Raw/public continuity: binding writes only the source leaf. The public carry and every other
                # state leaf equal a run whose bind leaves the neutral leaf in place.
                with patch.object(live.materializer.attract_world_source, 'bind_arrays', side_effect=lambda arrays: arrays):
                    unbound = live.sample_worlds(root, h.source, h.tables, count=16, seed=17)
                for world, other in zip(made.worlds, unbound.worlds):
                    self.assertEqual(leaves(world.state, without=('attract_source',)),
                                     leaves(other.state, without=('attract_source',)))
                    self.assertEqual([np.asarray(x).tobytes() for x in jax.tree.leaves(world.public)],
                                     [np.asarray(x).tobytes() for x in jax.tree.leaves(other.public)])
                    self.assertEqual(np.asarray(other.state.attract_source).tolist(), [[[-1]*6]*2])
                self.assertEqual(public, [np.asarray(x).tobytes() for x in jax.tree.leaves(root.public)])

    def test_no_infatuation_stays_neutral(self):
        h = self.helper
        for owner in (0, 1):
            made = live.sample_worlds(self._root(owner), h.source, h.tables, count=16, seed=17)
            self.assertTrue(made.fully_constructed, [w.refusals for w in made.worlds])
            for world in made.worlds:
                self.assertEqual(np.asarray(world.state.attract_source).tolist(), [[[-1]*6]*2])

    def test_replacement_root_with_a_foe_infatuation_refuses_on_the_device_route(self):
        import json
        from types import SimpleNamespace as NS
        h = self.helper
        for owner in (0, 1):
            adapter, packet = h.adapter(owner), h.request(owner)
            own, foe = 'p'+str(owner+1), 'p'+str(2-owner)
            wire = (f'|-start|{foe}a: Beta|Attract|[of] {own}a: Alpha', f'|move|{foe}a: Beta|Tackle|{own}a: Alpha',
                    f'|-damage|{own}a: Alpha|0 fnt', f'|faint|{own}a: Alpha')
            adapter.feed(wire);packet.pop('active');packet['forceSwitch'] = [True]
            packet['side']['pokemon'][0]['condition'] = '0 fnt'
            payload = dict(turn=1, selfPlayer=own, selfRequestKind='force-switch', pendingBatonPassSides=[], wishSetTurns={},
                sides={own: dict(pokemon=[dict(species='Alpha', condition='0 fnt', active=True)], volatiles=[]),
                       foe: dict(pokemon=[dict(species='Beta', condition='100/100', active=True)], volatiles=[])})
            lines = ('|start', f'|switch|{own}a: Alpha|Alpha, L80|291/291', f'|switch|{foe}a: Beta|Beta, L80|100/100',
                     '|turn|1')+wire+('|request|'+json.dumps(packet),)
            facts = tail.facts(NS(materialization_payload=payload), packet, lines)
            root = live.from_b2(adapter, packet, h.source, h.metadata, address=DecisionAddress(1, 0, owner),
                defer_sleep=True, protocol_facts=facts)
            made = live.sample_worlds(root, h.source, h.tables, count=16, seed=17)
            self.assertFalse(made.fully_constructed)
            self.assertTrue(all(w.state is None and any('replacement' in r for r in w.refusals) for w in made.worlds),
                            [w.refusals for w in made.worlds])


if __name__ == '__main__':
    unittest.main()
