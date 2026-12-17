"""Gen 3 batch W04 proof closure: the move proof compares the four timed side-condition durations.

The reviewer's W04 ruling (proof correction under T3) moves Reflect, Light Screen, Safeguard and Mist from
move_proof_contract.NOT_COMPARED to the compared side state, and requires:
- gpu_engine/effect_probe.cjs to export each side's sideConditions[id].duration for the four ids (absent -> 0);
- move_proof._compare_full to compare them BY NAME at every boundary against reflect_counter, light_screen_counter,
  safeguard_counter and mist_counter (gpu_engine/side_conditions.py orders Mist before Safeguard in its tuple);
- a snapshot without duration data to be a harness gap, never a silent zero.

No simulator and no engine step: the snapshots below are written in the bridge's output shape (effect_probe.cjs
snapshot(): turn, ended, winner, sides[active, mons, mask, spikes, side_conditions, side_durations, action_pending,
wish], log_tail, residual_pending, weather, weather_duration), and the engine lane view is a dict of numpy arrays, the
shape effect_probe.lane_view returns. effect_probe.compare_lane (the per-mon fields, unchanged here) is replaced by a
stub returning no differences, and every mon is fainted on both legs, so each test reads only the side-level part of
_compare_full that this batch changes.
"""
from collections import Counter
import copy
import importlib.util
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from gpu_engine import move_proof as mp
from gpu_engine import move_proof_contract as mc

ROOT = Path(__file__).resolve().parents[1]

# Showdown sideCondition ids (data/moves.ts:14856, :10331, :15588, :12090) -> the W04 BattleState leaves
# (gpu_engine/state.py reflect_counter .. mist_counter). Written out here, independently of the contract.
SIM_IDS = ('reflect', 'lightscreen', 'safeguard', 'mist')
LEAVES = {'reflect': 'reflect_counter', 'lightscreen': 'light_screen_counter',
          'safeguard': 'safeguard_counter', 'mist': 'mist_counter'}

STUB_EP = SimpleNamespace(compare_lane=lambda view, snap, vocab, **kw: [])
STUB_ENGINE = SimpleNamespace(destiny_bond=None)
VOCAB = dict(moves=['_none'], items=['_none'], abilities=['_none'], types=['_none'])


def bridge_mon():
    """One fainted mon in effect_probe.cjs snapshot() shape."""
    return dict(hp=0, maxhp=100, status='', fainted=True, gender=0, status_time=None, tox_stage=None,
                boosts=[0] * 7, item='', item_knocked=False, moves=['tackle'], pp=[35],
                volatiles=dict(confusion=None, choicelock=None, encore=None, perishsong=None, yawn=None,
                               partiallytrapped=None, mustrecharge=None, destinybond=False, attract=False,
                               attract_source=None, substitute=None, stall=None, stall_duration=None, trapped=False,
                               trapper=False, twoturnmove=None, names=[]),
                transform=dict(transformed=False, species='rattata', stats=[100] * 5, types=['normal'], ability='',
                               hp_type='', hp_power=None, base_moves=['tackle'], base_pp=[35]),
                natural=dict(ability='', types=['normal']), truant_turn=False)


def bridge_side(durations, *, layers=0, wish=None):
    """One side of the bridge snapshot; `durations` {sim id: turns left}, an absent id is 0 (as the bridge writes)."""
    names = sorted([k for k in SIM_IDS if durations.get(k)] + (['spikes'] if layers else []))
    return dict(active=0, mons=[bridge_mon() for _ in range(6)], mask=[False] * 9, spikes=layers,
                side_conditions=names, side_durations={k: durations.get(k, 0) for k in SIM_IDS},
                action_pending=False, wish=wish)


def bridge_snapshot(d0, d1, **side_kw):
    return dict(turn=3, ended=False, winner=None, sides=[bridge_side(d0, **side_kw), bridge_side(d1)], log_tail=[],
                residual_pending=False, weather='', weather_duration=None)


def engine_view(d0, d1, *, layers=(0, 0), wish=(0, 0)):
    """An engine lane view (effect_probe.lane_view shape) with the four counters set BY LEAF NAME."""
    view = dict(active=np.array([0, 0], np.int32), hp=np.zeros((2, 6), np.int32),
                max_hp=np.full((2, 6), 100, np.int32), spikes=np.array(layers, np.int32),
                wish_counter=np.array(wish, np.int32), weather=np.int32(0), weather_counter=np.int32(0))
    for sim_id, leaf in LEAVES.items():
        view[leaf] = np.array([d0.get(sim_id, 0), d1.get(sim_id, 0)], np.int32)
    return view


def compare(view, snap):
    return mp._compare_full(STUB_EP, STUB_ENGINE, view, snap, VOCAB, None, Counter())


def real(diffs):
    return [d for d in diffs if not d.get('gap')]


def gaps(diffs):
    return [d for d in diffs if d.get('gap')]


# Mid-battle durations: side 0 set Reflect this turn (4 after its first residual), Light Screen two turns ago, Mist
# four turns ago; side 1 has Safeguard only.
D0 = {'reflect': 4, 'lightscreen': 2, 'mist': 1}
D1 = {'safeguard': 3}


class ContractListTests(unittest.TestCase):
    def test_the_four_ids_map_by_name_to_the_engine_leaves(self):
        self.assertEqual(dict(mc.COMPARED_SIDE_DURATIONS), LEAVES)
        self.assertEqual(dict(mc.COMPARED_SIDE), {'spikes': 'spikes', **LEAVES})
        self.assertEqual(dict(mc.COMPARED_SLOT), {'wish': 'wish'})          # unchanged

    def test_lists_move_the_four_from_not_compared_to_compared(self):
        not_compared = ' '.join(mc.NOT_COMPARED)
        compared = ' '.join(mc.COMPARED)
        for name in ('Reflect', 'Light Screen', 'Safeguard', 'Mist'):
            self.assertNotIn(name, not_compared, name)
            self.assertIn(name, compared, name)
        for name in ('Mud Sport', 'Water Sport', 'Future Sight', 'Taunt', 'Snatch', 'Magic Coat'):   # still not compared
            self.assertIn(name, not_compared, name)

    def test_defining_state_counts_the_four_as_compared(self):
        def move(sid, condition):
            return dict(id=sid, volatileStatus=None, secondaries=[], self=None, sideCondition=condition,
                        slotCondition=None, pseudoWeather=None, weather=None, flags={})
        for sid in SIM_IDS:
            self.assertEqual(mc.defining_state(move(sid, sid)), [(f'side condition {sid}', True)], sid)
        self.assertEqual(mc.defining_state(move('spikes', 'spikes')), [('side condition spikes', True)])
        # negative control: an uncompared side condition still is not compared
        self.assertEqual(mc.defining_state(move('tailwind', 'tailwind')), [('side condition tailwind', False)])

    def test_the_four_setters_stay_out_of_filler(self):
        def move(sid, condition=None):
            return dict(id=sid, volatileStatus=None, secondaries=[], self=None, sideCondition=condition,
                        slotCondition=None, pseudoWeather=None, weather=None, flags={})
        facts = dict(moves={sid: move(sid, sid) for sid in SIM_IDS} | {'tackle': move('tackle')})
        species = dict(movepool=list(SIM_IDS) + ['tackle'])
        for sid in SIM_IDS:
            self.assertTrue(mc.filler_allowed(facts['moves'][sid]), sid)       # compared state now
            self.assertIn(sid, mp.FILLER_EXCLUDED, sid)
        self.assertEqual(mp._usable_pool(facts, species), ['tackle'])

    @unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX (gpu_engine.side_conditions, gpu_engine.state)')
    def test_mapping_agrees_with_the_side_condition_module_and_the_state_layout(self):
        from gpu_engine import side_conditions as sc
        from gpu_engine import state
        for sim_id, leaf in mc.COMPARED_SIDE_DURATIONS.items():
            self.assertEqual(sc.STATE_FIELDS[sc.CODE_FIELD[sc.SET_MOVES[sim_id]]], leaf, sim_id)
            self.assertIn(leaf, state.BattleState._fields, leaf)
        # negative control: pairing the ids with the helper tuple's positions would swap Mist and Safeguard
        positional = dict(zip(SIM_IDS, (sc.STATE_FIELDS[f] for f in sc.SideCounters._fields)))
        self.assertEqual(positional['safeguard'], 'mist_counter')
        self.assertNotEqual(positional, dict(mc.COMPARED_SIDE_DURATIONS))


class DurationComparisonTests(unittest.TestCase):
    def test_equal_durations_compare_equal(self):
        self.assertEqual(compare(engine_view(D0, D1), bridge_snapshot(D0, D1)), [])
        self.assertEqual(compare(engine_view({}, {}), bridge_snapshot({}, {})), [])

    def test_one_duration_off_by_one_is_caught_and_named(self):
        for side in (0, 1):
            for sim_id in SIM_IDS:
                for delta in (1, -1):
                    with self.subTest(side=side, sim_id=sim_id, delta=delta):
                        mutated = [dict(D0), dict(D1)]
                        mutated[side][sim_id] = mutated[side].get(sim_id, 0) + delta
                        want = [D0, D1][side].get(sim_id, 0)
                        got = compare(engine_view(*mutated), bridge_snapshot(D0, D1))
                        self.assertEqual(got, [dict(field=f'{side}:{LEAVES[sim_id]}', showdown=want, engine=want + delta)])
                        # the same mutation on the simulator leg
                        got = compare(engine_view(D0, D1), bridge_snapshot(*mutated))
                        self.assertEqual(got, [dict(field=f'{side}:{LEAVES[sim_id]}', showdown=want + delta, engine=want)])

    def test_a_snapshot_without_duration_data_is_a_harness_gap(self):
        view = engine_view(D0, {})
        # no side_durations at all (a bridge that predates the export): four named gaps on that side, no zero compared
        snap = bridge_snapshot(D0, {})
        del snap['sides'][1]['side_durations']
        d = compare(view, snap)
        self.assertEqual(real(d), [])
        self.assertEqual(sorted(g['field'] for g in gaps(d)), sorted(f'1:{leaf}' for leaf in LEAVES.values()))
        self.assertTrue(all('no ' in g['gap'] and g['showdown'] is None and g['engine'] == 0 for g in gaps(d)))
        # one id missing, null (a present condition without a duration), and a non-int each gap that id only
        for broken in ('missing', None, True, 2.0):
            with self.subTest(broken=broken):
                snap = bridge_snapshot(D0, {})
                if broken == 'missing':del snap['sides'][0]['side_durations']['mist']
                else:snap['sides'][0]['side_durations']['mist'] = broken
                d = compare(view, snap)
                self.assertEqual(real(d), [])
                self.assertEqual([g['field'] for g in gaps(d)], ['0:mist_counter'])
                self.assertIn('mist', gaps(d)[0]['gap'])
        # the engine leg without the leaf is a gap too, never a zero
        view = engine_view(D0, {})
        del view['safeguard_counter']
        d = compare(view, bridge_snapshot(D0, {}))
        self.assertEqual(real(d), [])
        self.assertEqual(sorted(g['field'] for g in gaps(d)), ['0:safeguard_counter', '1:safeguard_counter'])
        self.assertTrue(all('safeguard_counter' in g['gap'] for g in gaps(d)))
        # the harness separates gaps from differences
        self.assertEqual(mp._split_gaps(d), ([], d))

    def test_swapped_mist_and_safeguard_are_caught(self):
        sim = {'safeguard': 3, 'mist': 1}
        # the engine holding them swapped
        d = compare(engine_view({'safeguard': 1, 'mist': 3}, {}), bridge_snapshot(sim, {}))
        self.assertEqual(sorted(x['field'] for x in d), ['0:mist_counter', '0:safeguard_counter'])
        self.assertEqual(gaps(d), [])
        # a comparator mapping them swapped is caught by the same equal-state fixture
        swapped = MappingProxyType(dict(LEAVES, safeguard='mist_counter', mist='safeguard_counter'))
        with mock.patch.object(mc, 'COMPARED_SIDE_DURATIONS', swapped):
            d = compare(engine_view(sim, {}), bridge_snapshot(sim, {}))
        self.assertEqual(sorted(x['field'] for x in d), ['0:mist_counter', '0:safeguard_counter'])
        # negative control: the committed mapping on the equal state
        self.assertEqual(compare(engine_view(sim, {}), bridge_snapshot(sim, {})), [])

    def test_existing_compared_leaves_are_unaffected(self):
        base_view, base_snap = engine_view(D0, D1), bridge_snapshot(D0, D1)
        cases = []
        v = copy.deepcopy(base_view);v['spikes'][0] = 2
        cases.append(('0:spikes', v, base_snap))
        v = copy.deepcopy(base_view);v['wish_counter'][1] = 1
        cases.append(('1:wish_turns', v, base_snap))
        v = copy.deepcopy(base_view);v['max_hp'][0, 2] = 99
        cases.append(('0:2:max_hp', v, base_snap))
        v = copy.deepcopy(base_view);v['weather'] = np.int32(1)
        cases.append(('weather', v, base_snap))
        s = copy.deepcopy(base_snap);s['sides'][1]['spikes'] = 1
        cases.append(('1:spikes', base_view, s))
        for field, view, snap in cases:
            with self.subTest(field=field):
                self.assertEqual([x['field'] for x in compare(view, snap)], [field])
        # a duration gap hides no other difference
        s = copy.deepcopy(base_snap);s['sides'][0]['spikes'] = 1;del s['sides'][0]['side_durations']
        d = compare(base_view, s)
        self.assertEqual([x['field'] for x in real(d)], ['0:spikes'])
        self.assertEqual(len(gaps(d)), 4)


class LaneStatusTests(unittest.TestCase):
    def test_a_gap_lane_is_a_harness_gap_never_a_proof_or_a_failure(self):
        self.assertTrue(mp.SIDE_DURATION_GAP.startswith('HARNESS_GAP:'))
        verdict, reasons = mc.state_verdict({'EXACT': 3, mp.SIDE_DURATION_GAP: 1}, [], {}, [])
        self.assertEqual(verdict, 'HARNESS_GAP')
        self.assertTrue(any(r.startswith(mp.SIDE_DURATION_GAP) for r in reasons), reasons)
        # a real difference still fails
        self.assertEqual(mc.state_verdict({'MISMATCH': 1, mp.SIDE_DURATION_GAP: 1}, [], {}, [])[0], 'FAILED')
        # negative control: all lanes exact
        self.assertEqual(mc.state_verdict({'EXACT': 4}, [], {}, [])[0], 'PROVEN')
        # a gap lane contributes no coverage
        a, b = mc.new_coverage(), mc.new_coverage()
        a['uses'], b['uses'] = 3, 5
        self.assertEqual(mp.exact_lane_coverage([a, b], ['EXACT', mp.SIDE_DURATION_GAP])['uses'], 3)

    def test_lane_details_name_the_missing_duration(self):
        gap = dict(field='0:mist_counter', showdown=None, engine=0, gap='simulator snapshot carries no mist duration on side 0')
        out = mp.lane_details([dict(name='contract_1', not_exact=[
            dict(lane=0, status=mp.SIDE_DURATION_GAP, case=None, detail=dict(step=2, gaps=[gap]))])])
        self.assertIn('0:mist_counter', out[mp.SIDE_DURATION_GAP])
        self.assertIn('step 2', out[mp.SIDE_DURATION_GAP])
        self.assertIn('no mist duration', out[mp.SIDE_DURATION_GAP])


class BridgeExportTests(unittest.TestCase):
    """effect_probe.cjs, read as text (no Node run here): the export the comparator reads."""

    def test_snapshot_exports_the_four_durations_absent_as_zero_and_missing_as_null(self):
        src = (ROOT / 'gpu_engine/effect_probe.cjs').read_text(encoding='utf-8')
        start = src.index('function snapshot(battle)')
        body = src[start:src.index('\nfunction ', start + 1)]
        self.assertIn("side_durations:Object.fromEntries(['reflect', 'lightscreen', 'safeguard', 'mist'].map(id => {", body)
        self.assertIn('const state = side.sideConditions[id];', body)
        self.assertIn('return [id, !state ? 0 : Number.isInteger(state.duration) ? state.duration : null];', body)
        # the names export is kept, unchanged
        self.assertIn('side_conditions:Object.keys(side.sideConditions).sort(),', body)
        # the ids the bridge exports are exactly the contract's
        self.assertEqual(tuple(mc.COMPARED_SIDE_DURATIONS), SIM_IDS)


if __name__ == '__main__':
    unittest.main()
