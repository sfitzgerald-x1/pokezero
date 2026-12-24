"""Gen 3 batch W25 (M12 wire): Metronome, Assist, Mirror Move and Nature Power through the real step.

Engine changes under test (gpu_engine/callers.py is batch M12-mod's, frozen, tested in test_gpu_engine_gen3_callers.py):
- gpu_engine/caller_wire.py: the table for a real vocabulary, the party-order adapter (W17's hook), Nature Power's self-roll,
  the immediate caller's Pressure payment, and the attackedBy record's writes, clears and turn-start trim;
- gpu_engine/transition.py: MoveTable.callers (41); ChanceInputs.caller_pick / metronome (11, 12), saved in
  caller_pick_draws / metronome_draws while a turn is suspended; the dispatch block after Sleep Talk's choice;
- gpu_engine/state.py: the four record leaves and the two saved copies (84-89);
- gpu_engine/ported/m12.json: admits all four callers.

Rules are WIRE-RULINGS.md M12 (R1-R9). Classes ending in SimulatorTests replay the same scenarios on a built Showdown
(POKEZERO_ENGINE_SHOWDOWN_ROOT, node); the expected values on both sides are the literals written here.

Damage literals (Gen 3, level 100, A = D = 200, maximum roll, no crit): base = tr(tr(42 * BP * 200 / 200) / 50) + 2, STAB
x1.5: Swift (60) 52 -> 78, Tackle (35) 31 -> 46. Moves' nums and flags are the simulator's where test_gpu_engine_gen3_callers
lists them; the other rows are fixtures of this file's vocabulary, not simulator claims.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_callers as w12  # noqa: E402
import test_gpu_engine_gen3_w03 as w03  # noqa: E402

ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))
NODE = os.environ.get('NODE') or shutil.which('node')
TYPES = w03.TYPES
NORMAL, FIRE, BUG, GHOST = 1, 2, 12, 14
CALLERS = ('metronome', 'assist', 'mirrormove', 'naturepower')

MOVES = ['_none', 'struggle', 'splash', 'tackle', 'swift', 'protect', 'substitute', 'sleeptalk', 'batonpass', 'spikes',
         'futuresight', 'doomdesire', 'hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire', 'metronome', 'assist',
         'mirrormove', 'naturepower', 'roar', 'bide']
(STRUGGLE, SPLASH, TACKLE, SWIFT, PROTECT, SUBSTITUTE, SLEEPTALK, BATONPASS, SPIKES, FUTURESIGHT, DOOMDESIRE, HIDDENPOWER,
 HPBUG, HPFIRE, METRONOME, ASSIST, MIRRORMOVE, NATUREPOWER, ROAR, BIDE) = range(1, len(MOVES))
ABILITIES = ['_none', 'pressure', 'hustle', 'compoundeyes', 'sandveil', 'soundproof']
PRESSURE, HUSTLE, COMPOUNDEYES, SANDVEIL, SOUNDPROOF = range(1, 6)
ITEMS = ['_none', 'choiceband', 'brightpowder', 'laxincense']
CHOICEBAND, BRIGHTPOWDER, LAXINCENSE = range(1, 4)
# This vocabulary's Metronome candidates, num ascending (33, 46, 117, 119, 129, 150, 164, 191, 226, 237, 248, 267, 274, 353).
ORDER = ['tackle', 'roar', 'bide', 'mirrormove', 'swift', 'splash', 'substitute', 'spikes', 'batonpass', 'hiddenpower', 'futuresight',
         'naturepower', 'assist', 'doomdesire']
N = 8
SWIFT_DAMAGE, TACKLE_DAMAGE = 78, 46
ACCURACY, EVASION = 5, 6                      # state.boosts columns
RECORD = ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker')
LEAVES = RECORD + ('caller_pick_draws', 'metronome_draws')


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    met = {'metronome': 1}
    hit = dict(met, protect=1, mirror=1)
    sim = lambda name: dict(w12.SIMULATOR[name]['flags'])
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, sim('struggle')), row('splash', 0, NORMAL, 'Status', True, met),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(hit, contact=1)),
            row('swift', 60, NORMAL, 'Physical', True, sim('swift')),
            row('protect', 0, NORMAL, 'Status', True, {'noassist': 1}, priority=3),
            row('substitute', 0, NORMAL, 'Status', True, met),
            row('sleeptalk', 0, NORMAL, 'Status', True, sim('sleeptalk')),
            row('batonpass', 0, NORMAL, 'Status', True, met),
            row('spikes', 0, 9, 'Status', True, met),
            row('futuresight', 80, 11, 'Special', 90, met), row('doomdesire', 120, 17, 'Physical', 85, met),
            row('hiddenpower', 70, NORMAL, 'Physical', 100, sim('hiddenpower')),
            row('hiddenpowerbug', 70, BUG, 'Physical', 100, sim('hiddenpowerbug')),
            row('hiddenpowerfire', 70, FIRE, 'Special', 100, sim('hiddenpowerfire')),
            row('metronome', 0, NORMAL, 'Status', True, sim('metronome')),
            row('assist', 0, NORMAL, 'Status', True, sim('assist')),
            row('mirrormove', 0, 10, 'Status', True, sim('mirrormove')),
            row('naturepower', 0, NORMAL, 'Status', 95, sim('naturepower')),
            row('roar', 0, NORMAL, 'Status', 100, dict(hit, sound=1, bypasssub=1), priority=-6, pp=20),
            row('bide', 0, NORMAL, 'Physical', 100, dict(met, protect=1, contact=1, nosleeptalk=1))]
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=MOVES, abilities=ABILITIES, items=ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def own(field, value, *index):
    return {field: [((0, 0, *index), value)]}


def foe(field, value, *index):
    return {field: [((1, 0, *index), value)]}


def party(side, *members):
    """Every move slot of `side`: the listed members' moves, all other slots empty."""
    writes = []
    for mon in range(6):
        names = members[mon] if mon < len(members) else ()
        writes += [((side, mon, slot), names[slot] if slot < len(names) else 0) for slot in range(4)]
    return {'moves': writes}


def record(side, move, source, prev=(0, -1)):
    return {name: [((side, 0), value)] for name, value in zip(RECORD, (move, source, *prev))}


def seat(side, values, other=0):
    """[N,2] int32 with `values` (padded with `other`) in `side`'s column and `other` in the opposing one."""
    out = np.full((N, 2), other, np.int32)
    out[:len(values), side] = values
    return out


class W25Harness(w03.StepHarness):
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import caller_wire, callers, markers, mechanics, transition, weather
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.w, cls.c, cls.foresight, cls.sand = caller_wire, callers, markers.FORESIGHT, weather.SAND
        cls.table = transition.tables_from_metadata(transition_metadata())            # Metronome unwired: no order given
        cls.wired = cls.table._replace(callers=caller_wire.from_metadata(
            dict(transition_metadata(), metronome_order=ORDER), metronome_count=len(ORDER)))
        cls.step = staticmethod(jax.jit(lambda s, a, t, c: transition.step_with_chance(s, a, t, c)))

    @classmethod
    def tearDownClass(cls):
        import gc
        import jax
        cls.step = None
        jax.clear_caches()
        gc.collect()

    def build(self, lanes):
        self.assertLessEqual(len(lanes), N)
        return super().build([*lanes, *[(SPLASH, {})] * (N - len(lanes))])

    def chance(self, accuracy=(), pick=None, met=None):
        """Side 0's accuracy column per lane (0 past the list: a hit), the two caller streams [N,2]; no crit, maximum roll, no
        secondary, Sleep Talk's roll 0."""
        import jax.numpy as j
        d = np.zeros((N, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4:6] = 15
        d[:len(accuracy), 0, 6] = accuracy
        e = np.zeros((N, 2, 4), np.int32);e[:, :, :2] = 15
        z = j.zeros((N, 2), j.int32)
        two = lambda x: z if x is None else j.asarray(x, j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=j.full((N, 2), 59, j.int32), secondary=j.full((N, 2), 99, j.int32),
                                   sleep_talk=z, entry_ties=z, initial_tie=j.zeros(N, j.int32), effect=j.asarray(e),
                                   caller_pick=two(pick), metronome=two(met))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        a = np.zeros((N, 2), np.int32)
        if actions is not None:
            a[:len(actions)] = actions
        out = self.step(s, j.asarray(a), self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def run_lanes(self, lanes, table=None, actions=None, **chance):
        return self.play(self.build(lanes), self.chance(**chance), table, actions)

    def lost(self, s, n, side=1):
        return (320 - self.at(s, 'hp', side))[:n].tolist()

    def leaf(self, s, name, n, side=0, mon=0):
        return self.at(s, name, side, mon)[:n].tolist()

    def pp(self, s, lane, mon=0):
        return np.asarray(s.pp)[lane, 0, mon].tolist()


# ------------------------------------------------------------------------------------------------ declarations (no JAX)

class LayoutDeltaTests(unittest.TestCase):
    """W25's declared layout step on top of the frozen Wave 12 (W27) layout: appends only, nothing else moved."""
    DELTA = {
        'battle_state': LEAVES,                                          # 121-126
        'chance_inputs': ('caller_pick', 'metronome'),                   # 19, 20
        'move_table': ('callers',),                                      # 54
        'suspension_fields': ('caller_pick_draws', 'metronome_draws'),
        'storage_generations': ('+'.join(sorted(LEAVES)),),
        'jax_only_chance': ('caller_pick', 'metronome'),
    }

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_gen3_int_wave1_manifest as manifest
        cls.manifest = manifest
        cls.live = manifest.current_layout()
        cls.w27 = manifest.revert_delta(cls.live, 'W25', cls.DELTA)

    def test_live_tree_is_the_w27_layout_plus_exactly_this_delta(self):
        want = self.manifest.apply_delta(self.w27, 'W25', self.DELTA)
        self.assertEqual(self.manifest.layout_diff(self.live, want), [])
        self.assertEqual(self.manifest.revert_delta(self.live, 'W25', self.DELTA), self.w27)
        self.assertEqual([len(self.w27[k]) for k in ('battle_state', 'chance_inputs', 'move_table')], [121, 19, 54])
        self.assertEqual([len(self.live[k]) for k in ('battle_state', 'chance_inputs', 'move_table')], [127, 21, 55])
        self.assertEqual(self.w27['battle_state'][-1], 'bounce_accuracy_draws')
        self.assertEqual(self.w27['chance_inputs'][-1], 'bounce_accuracy')
        self.assertEqual(self.w27['move_table'][-1], 'reflect_steal')
        # The callers' streams are not planner coordinates: their holders are refused instead (PlannerRefusalTests).
        self.assertEqual(self.live['coordinates'], self.w27['coordinates'])

    def test_a_dropped_or_reordered_edit_is_rejected(self):
        for key, names in self.DELTA.items():
            short = {k: v for k, v in self.DELTA.items() if k != key}
            self.assertEqual(self.manifest.layout_diff(self.live, self.manifest.apply_delta(self.w27, 'W25', short)), [key])
            if len(names) > 1:
                with self.subTest(key=key), self.assertRaises(self.manifest.DeltaRefused):
                    self.manifest.revert_delta(self.live, 'W25', dict(self.DELTA, **{key: names[::-1]}))


class FragmentDeltaTests(unittest.TestCase):
    """X24: the admission change is this literal fragment and nothing else."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import ported
        cls.p = ported
        docs = [(path.name, ported.loads_fragment(path.read_text(encoding='utf-8')))
                for path in sorted(ported.FRAGMENT_DIR.glob('*.json'), key=lambda p: p.name)]
        cls.doc = dict(docs)['m12.json']
        cls.before = ported.build([x for x in docs if x[0] != 'm12.json'])
        cls.after = ported.build(docs)

    def test_literal_fragment(self):
        doc = json.loads(json.dumps(self.doc))
        self.assertEqual([row['id'] for row in doc['moves']], ['naturepower', 'assist', 'metronome', 'mirrormove'])
        self.assertEqual(doc['batch'], 'W25')
        self.assertEqual([row['source'] for row in doc['moves']],
                         ['data/mods/gen3/moves.ts:447', 'data/mods/gen3/moves.ts:23',
                          'data/mods/gen4/moves.ts:859', 'data/mods/gen3/moves.ts:428'])
        for row in doc['moves']:
            self.assertEqual(row['family'], 'single')
            self.assertTrue((ROOT / row['test']).is_file())
        self.assertEqual(doc['retires'], [])
        self.assertEqual(doc['conditional'], [])

    def test_the_delta_is_four_admitted_moves(self):
        self.assertEqual(self.after.moves - self.before.moves, set(CALLERS))
        self.assertFalse(self.before.moves - self.after.moves)
        for field in ('abilities', 'items', 'noop_moves', 'noop_abilities', 'noop_items', 'rules', 'retired'):
            self.assertEqual(getattr(self.after, field), getattr(self.before, field), field)
        self.assertEqual(set(self.after.batches) - set(self.before.batches), {'W25'})
        self.assertIn('swift', self.before.moves)                      # the only callee an admitted caller reaches

    def test_all_callers_admitted(self):
        vocabulary = dict(moves=['_none', *CALLERS], abilities=['_none'], items=['_none'], species=['_none', 'a'], types=TYPES)
        found = self.p.unported([self.p.Member(0, 0, 1, (1, 0), (1, 2, 3, 4), 0, 0)], vocabulary, ported=self.after)
        self.assertEqual(found, ())

    def test_proof_families(self):
        doc = json.loads((ROOT / 'gpu_engine/proof_families.json').read_text(encoding='utf-8'))
        rows = {k: (v['status'], v['wire_batch']) for section in doc.values() if isinstance(section, dict)
                for k, v in section.items() if isinstance(v, dict) and 'wire_batch' in v and k[3:] in CALLERS}
        self.assertEqual(rows, {'SG-naturepower': ('TODAY', None), 'SG-metronome': ('TODAY', None),
                                'SG-assist': ('TODAY', None), 'SG-mirrormove': ('TODAY', None)})


# ------------------------------------------------------------------------------------------------ the wire module

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class WireTableTests(unittest.TestCase):
    """M12.R1: Metronome is wired only with its complete ordered identity."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import caller_wire, callers
        cls.w, cls.c = caller_wire, callers

    def kinds(self, wire):
        return {MOVES[i]: int(k) for i, k in enumerate(np.asarray(wire.table.kind)) if k}

    def test_metronome_needs_order_and_count(self):
        md = transition_metadata()
        others = {'assist': 2, 'mirrormove': 3, 'naturepower': 4}
        self.assertEqual(self.kinds(self.w.from_metadata(md)), others)                        # no order: unwired, no guess
        partial = transition_metadata()
        partial['moves'][TACKLE]['num'] = 33
        self.assertEqual(self.kinds(self.w.from_metadata(partial)), others)                   # a num on some rows only
        wired = self.w.from_metadata(dict(md, metronome_order=ORDER), metronome_count=len(ORDER))
        self.assertEqual(self.kinds(wired), dict(others, metronome=1))
        self.assertEqual([MOVES[i] for i in np.asarray(wired.table.metronome_moves)], ORDER)
        with self.assertRaisesRegex(ValueError, 'METRONOME_COUNT'):                           # the step's own build: 336
            self.w.from_metadata(dict(md, metronome_order=ORDER))
        with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER'):
            self.w.from_metadata(dict(md, metronome_order=ORDER[:-1] + ['protect']), metronome_count=len(ORDER))
        self.assertEqual((self.w.METRONOME_COUNT, self.w.METRONOME_BOUND), (336, 336))

    def test_full_metronome_pool_rejects_same_set_permutations(self):
        order = list(self.c.GEN3_METRONOME_ORDER)
        self.assertEqual([name for name in order if name in ORDER], ORDER)
        md = json.loads((HERE / 'fixtures/kernel_witness/part1_pool_metadata.json').read_text())
        generated = self.w.from_metadata(md)
        self.assertEqual([md["vocabulary"]["moves"][int(i)] for i in generated.table.metronome_moves], order)
        self.w.from_metadata(dict(md, metronome_order=order))
        partial = json.loads(json.dumps(md))
        partial["moves"][partial["vocabulary"]["moves"].index("pound")]["num"] = 1
        with self.assertRaisesRegex(ValueError, "METRONOME_ORDER"):
            self.w.from_metadata(partial)
        order[0], order[1] = order[1], order[0]
        with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER: rank 0 expected pound, got karatechop'):
            self.w.from_metadata(dict(md, metronome_order=order))
        for row in md['moves']:
            if row and row['id'] in order:
                row['num'] = order.index(row['id']) + 1
        with self.assertRaisesRegex(ValueError, 'METRONOME_ORDER'):
            self.w.from_metadata(md)

    def test_a_vocabulary_without_callers_has_no_group(self):
        self.assertIsNone(self.w.from_metadata(w03.transition_metadata()))

    def test_record_rows(self):
        """M12.R5: only a move aimed at the opposing Pokemon can reach gotAttacked."""
        wire = self.w.from_metadata(transition_metadata())
        self.assertEqual([n for n, ok in zip(MOVES, np.asarray(wire.records)) if ok],
                         ['struggle', 'tackle', 'swift', 'hiddenpower', 'hiddenpowerbug', 'hiddenpowerfire', 'roar'])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PartyOrderTests(unittest.TestCase):
    """M12.R9: a -1 never reaches take_along_axis; and the one place W17's leaf plugs in."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import caller_wire, callers
        cls.j, cls.w, cls.c = j, caller_wire, callers

    def test_short_party_after_a_switch(self):
        """Three members, physical 1 switched in for 0: Showdown's order is [1, 0, 2]. Physical 5 holds a planted Swift that
        no real absent slot has, so a -1 that wrapped to the last member would show."""
        orders = self.j.asarray([[1, 0, 2, -1, -1, -1], [2, -1, 0, -1, 1, -1], [5, 4, 3, 2, 1, 0], [-1] * 6], self.j.int32)
        got = np.asarray(self.w.complete_permutation(orders))
        self.assertEqual(got.tolist(), [[1, 0, 2, 3, 4, 5], [2, 3, 0, 4, 1, 5], [5, 4, 3, 2, 1, 0], [0, 1, 2, 3, 4, 5]])
        moves = np.zeros((1, 6, 4), np.int32)
        moves[0, 0, 0], moves[0, 1, 0], moves[0, 2, 0], moves[0, 5, 0] = TACKLE, ASSIST, SPLASH, SWIFT
        raw = np.asarray(self.c.party_order_moves(moves, orders[:1]))
        self.assertIn(SWIFT, raw[0, 3])                              # the hazard: raw -1 reads physical slot 5
        done = np.asarray(self.c.party_order_moves(moves, got[:1]))
        self.assertEqual(done[0, :, 0].tolist(), [ASSIST, TACKLE, SPLASH, 0, 0, SWIFT])      # position 5 is slot 5 itself

    def test_provisional_order_and_the_w17_leaf(self):
        j = self.j
        side = j.asarray([0, 1, 0], j.int32)
        state = SimpleNamespace(active=j.asarray([[2, 0], [0, 3], [0, 0]], j.int32))
        order, position = self.w.party_order(state, side)
        self.assertEqual(np.asarray(order).tolist(), [[2, 1, 0, 3, 4, 5], [3, 1, 2, 0, 4, 5], [0, 1, 2, 3, 4, 5]])
        self.assertEqual(np.asarray(position).tolist(), [0, 0, 0])
        # W17's leaf wins as soon as the state has it. 0 -> 2 -> 1 gives [1, 2, 0], which the provisional order cannot know.
        leaf = np.full((3, 2, 6), -1, np.int32);leaf[:, :, :3] = [1, 2, 0]
        state = SimpleNamespace(active=j.asarray([[1, 1]] * 3, j.int32), party_order=j.asarray(leaf))
        order, position = self.w.party_order(state, side)
        self.assertEqual(np.asarray(order).tolist(), [[1, 2, 0, 3, 4, 5]] * 3)
        self.assertEqual(np.asarray(position).tolist(), [0, 0, 0])
        provisional, _ = self.w.party_order(SimpleNamespace(active=state.active), side)
        self.assertNotEqual(np.asarray(provisional).tolist(), np.asarray(order).tolist())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AttackRecordTests(unittest.TestCase):
    """P14: the pair that survives a delayed impact, and the trim at an actual turn start only."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import caller_wire, callers
        from gpu_engine.state import empty_state
        cls.j, cls.w, cls.c, cls.empty = j, caller_wire, callers, staticmethod(empty_state)

    def entry(self, state, lane):
        return [int(np.asarray(getattr(state, name))[lane, 0, 0]) for name in RECORD]

    def test_defaults(self):
        state = self.empty(2)
        for name, fill in zip(LEAVES, (0, -1, 0, -1, 0, 0)):
            leaf = np.asarray(getattr(state, name))
            self.assertEqual((leaf.shape, leaf.dtype), ((2, 2, 6) if name in RECORD else (2, 2), np.int32), name)
            self.assertTrue((leaf == fill).all(), name)

    def test_delayed_impact_then_turn_start(self):
        """The turn's hit is Swift from the active, physical 1; then a delayed attack lands from its setter: physical 0, off
        the field (lanes 0-1), or physical 1 itself, still active (lane 2). Lane 1 is a resumed turn, not a turn start."""
        j = self.j
        state = self.empty(3)._replace(active=j.asarray([[0, 1]] * 3, j.int32))
        zero, yes = j.zeros(3, j.int32), j.ones(3, bool)
        for delayed in (FUTURESIGHT, DOOMDESIRE):
            with self.subTest(delayed=MOVES[delayed]):
                r = self.c.record_attack(self.w.read_record(state), 0, zero, j.full(3, SWIFT), j.full(3, 1), yes)
                r = self.c.record_attack(r, 0, zero, j.full(3, delayed), j.asarray([0, 0, 1]), yes)
                hit = self.w.write_record(state, r)
                self.assertEqual([self.entry(hit, k) for k in range(3)],
                                 [[delayed, 0, SWIFT, 1], [delayed, 0, SWIFT, 1], [delayed, 1, 0, -1]])
                started = self.w.turn_start(hit, j.asarray([True, False, True]))
                self.assertEqual([self.entry(started, k) for k in range(3)],
                                 [[SWIFT, 1, 0, -1], [delayed, 0, SWIFT, 1], [delayed, 1, 0, -1]])
        # Nothing survives when neither source is active.
        gone = self.w.turn_start(hit._replace(active=j.asarray([[0, 4]] * 3, j.int32)), yes)
        self.assertEqual(self.entry(gone, 0), [0, -1, 0, -1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(unittest.TestCase):
    """M12.R7: two streams of their own, salts and bounds of g01_multi_hit.md 3.3."""
    def test_salts_bounds_and_no_key_advance(self):
        import jax
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(64, seed=25)
        sampled = transition.sample_chance_inputs(state)
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(state.keys)[:, 1]
        for name, salt, bound in (('caller_pick', 3162277, 232792560), ('metronome', 3316624, 336)):
            want = jax.vmap(lambda k: jax.random.randint(jax.random.fold_in(k, salt), (2,), 0, bound))(keys)
            got = np.asarray(getattr(sampled, name))
            np.testing.assert_array_equal(got, np.asarray(want), err_msg=name)
            self.assertTrue(((got >= 0) & (got < bound)).all())
            self.assertGreater(len(np.unique(got)), 32)
        self.assertFalse((np.asarray(sampled.caller_pick) % 60 == np.asarray(sampled.sleep_talk)).all())
        self.assertEqual(transition.ChanceInputs._fields[19:], ('caller_pick', 'metronome'))
        self.assertEqual(j.asarray(sampled.metronome).dtype, j.int32)


class PlannerRefusalTests(unittest.TestCase):
    """The planners declare neither stream, so a party that knows a wired caller is refused by name (both planners alike)."""
    def test_predicate_and_code(self):
        from gpu_engine import chance_consumers, phase_d_chance
        kind = [{'metronome': 1, 'assist': 2, 'mirrormove': 3, 'naturepower': 4}.get(n, 0) for n in MOVES]
        table = {'callers': {'table': {'kind': kind}}}
        plain = [[[SPLASH, TACKLE, 0, 0]] * 6] * 2
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner.CALLER_REFUSAL, 'CALLER_STREAMS_UNREGISTERED')
                self.assertFalse(planner._caller_known(table, {'moves': plain}))
                self.assertFalse(planner._caller_known({}, {'moves': plain}))
                for name in CALLERS:
                    bench = [[list(mon) for mon in side] for side in plain]
                    bench[1][5][3] = MOVES.index(name)                                       # any member, any slot
                    self.assertTrue(planner._caller_known(table, {'moves': bench}), name)


# ------------------------------------------------------------------------------------------------ the step

@unittest.skipUnless(HAS_JAX, 'requires JAX')
class NaturePowerTests(W25Harness, unittest.TestCase):
    def swift_landed(self, s, n):
        return [move == SWIFT for move in self.leaf(s, 'last_attacked_move', n, side=1)]

    def test_self_roll_boundary_evasion_foresight_and_bright_powder(self):
        """M12.R7. 95 against the USER: its own evasion +1 cuts it (60 hits, 80 misses), Foresight on the user clamps that,
        its own Bright Powder cuts it (80 hits, 90 misses). The foe's evasion and Bright Powder are never read."""
        up = own('boosts', 1, EVASION)
        lanes = [(NATUREPOWER, {}), (NATUREPOWER, {}), (NATUREPOWER, up), (NATUREPOWER, up),
                 (NATUREPOWER, merge(up, own('volatile', self.foresight))), (NATUREPOWER, own('item', BRIGHTPOWDER)),
                 (NATUREPOWER, own('item', BRIGHTPOWDER)),
                 (NATUREPOWER, merge(foe('boosts', 6, EVASION), foe('item', BRIGHTPOWDER)))]
        s = self.run_lanes(lanes, accuracy=[94, 95, 60, 80, 80, 80, 90, 94])
        hits = [True, False, True, False, True, True, False, True]
        self.assertEqual(self.lost(s, 8), [SWIFT_DAMAGE if h else 0 for h in hits])
        self.assertEqual(self.swift_landed(s, 8), hits)
        # Reached either way: PP, last_move and the action history are the caller's (R2, R3).
        self.assertEqual([self.pp(s, k)[0] for k in range(8)], [9] * 8)
        self.assertEqual(self.leaf(s, 'last_move', 8), [NATUREPOWER] * 8)

    def test_own_abilities_and_lax_incense(self):
        """M12.R7, the user's own modifiers. runEvent applies a Q12 ability modifier only to an integer value (sim/battle.ts:
        946-950; mechanics.accuracy_count). Evasion +1 is 95 / (4/3) = 71.25, so Compound Eyes is skipped and 72 rolls hit
        with or without it. Evasion +2 is 95 / (5/3) = 57.0, so it applies: (57 * 5324 + 2047) // 4096 = 74, not 57."""
        up, sand = own('boosts', 1, EVASION), {'weather': [((), self.sand)], 'weather_counter': [((), 3)]}
        lanes = [(NATUREPOWER, merge(up, own('ability', COMPOUNDEYES))), (NATUREPOWER, own('ability', HUSTLE)),
                 (NATUREPOWER, own('ability', HUSTLE)), (NATUREPOWER, merge(sand, own('ability', SANDVEIL))),
                 (NATUREPOWER, merge(sand, own('ability', SANDVEIL))), (NATUREPOWER, merge(sand, foe('ability', SANDVEIL))),
                 (NATUREPOWER, own('item', LAXINCENSE)), (NATUREPOWER, own('boosts', -1, ACCURACY))]
        s = self.run_lanes(lanes, accuracy=[80, 70, 80, 70, 80, 94, 94, 80])
        self.assertEqual(self.swift_landed(s, 8), [False, True, False, True, False, True, False, False])
        # Compound Eyes at both sides of each threshold, next to the same stages without it.
        up2, eyes = own('boosts', 2, EVASION), own('ability', COMPOUNDEYES)
        lanes = [(NATUREPOWER, merge(up, eyes)), (NATUREPOWER, merge(up, eyes)), (NATUREPOWER, up), (NATUREPOWER, up),
                 (NATUREPOWER, merge(up2, eyes)), (NATUREPOWER, merge(up2, eyes)), (NATUREPOWER, up2), (NATUREPOWER, up2)]
        s = self.run_lanes(lanes, accuracy=[71, 72, 71, 72, 73, 74, 56, 57])
        self.assertEqual(self.swift_landed(s, 8), [True, False] * 4)

    def test_swift_into_protect_substitute_and_ghost(self):
        lanes = [(NATUREPOWER, foe('moves', PROTECT, 0)), (NATUREPOWER, foe('substitute_hp', 100)),
                 (NATUREPOWER, foe('types', GHOST, 0)), (NATUREPOWER, {})]
        s = self.run_lanes(lanes)
        self.assertEqual(self.lost(s, 4), [0, 0, 0, SWIFT_DAMAGE])
        self.assertEqual(self.leaf(s, 'substitute_hp', 2, side=1)[1], 100 - SWIFT_DAMAGE)
        # R5: Substitute is recorded; Protect and type immunity are not.
        self.assertEqual(self.swift_landed(s, 4), [False, True, False, True])

    def test_history_choice_and_no_self_record(self):
        s = self.run_lanes([(NATUREPOWER, own('item', CHOICEBAND)), (SWIFT, own('item', CHOICEBAND))])
        self.assertEqual(self.leaf(s, 'choice_move', 2), [NATUREPOWER, SWIFT])
        self.assertEqual(np.asarray(s.last_action_kind)[:2, 0].tolist(), [2, 2])
        self.assertEqual(np.asarray(s.last_action_index)[:2, 0].tolist(), [0, 0])
        self.assertEqual(self.leaf(s, 'last_attacked_move', 2), [0, 0])

    def test_pressure_pays_the_immediate_callers_slot(self):
        """R4. Lane 0 the known slot pays 1 + 1; lane 1 a self-miss never calls; lane 2 no Pressure; lane 3 Protect does not
        spare it; lanes 4-5 Sleep Talk -> Nature Power: Sleep Talk pays its own 1, Nature Power's slot the extra; lane 6 Sleep
        Talk -> Swift: the existing branch charges Sleep Talk, once."""
        asleep = merge(own('status', self.m.SLP), own('status_counter', 4))
        press = foe('ability', PRESSURE)
        lanes = [(NATUREPOWER, press), (NATUREPOWER, press), (NATUREPOWER, {}), (NATUREPOWER, merge(press, foe('moves', PROTECT, 0))),
                 (SLEEPTALK, merge(asleep, press, own('moves', NATUREPOWER, 1))),
                 (SLEEPTALK, merge(asleep, press, own('moves', NATUREPOWER, 1))),
                 (SLEEPTALK, merge(asleep, press, own('moves', SWIFT, 1)))]
        s = self.run_lanes(lanes, accuracy=[0, 95, 0, 0, 0, 95, 0])
        self.assertEqual([self.pp(s, k)[:2] for k in range(7)],
                         [[8, 10], [9, 10], [9, 10], [8, 10], [9, 9], [9, 10], [8, 10]])
        self.assertEqual(self.lost(s, 7), [SWIFT_DAMAGE, 0, SWIFT_DAMAGE, 0, SWIFT_DAMAGE, 0, SWIFT_DAMAGE])
        self.assertEqual(self.leaf(s, 'last_move', 7), [NATUREPOWER] * 4 + [SLEEPTALK] * 3)

    def test_failed_sleep_talk_selection_leaves_sleep_talk(self):
        """R3: awake, or asleep with no callable slot: Sleep Talk is recorded and nothing is called."""
        asleep = merge(own('status', self.m.SLP), own('status_counter', 4))
        s = self.run_lanes([(SLEEPTALK, own('moves', NATUREPOWER, 1)), (SLEEPTALK, merge(asleep, party(0, [SLEEPTALK, METRONOME])))])
        self.assertEqual(self.leaf(s, 'last_move', 2), [SLEEPTALK] * 2)
        self.assertEqual(self.lost(s, 2), [0, 0])
        self.assertEqual([self.pp(s, k)[:2] for k in range(2)], [[9, 10]] * 2)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MirrorMoveTests(W25Harness, unittest.TestCase):
    KNOWS = merge(foe('last_move', SWIFT), foe('moves', SWIFT, 1))

    def test_rules(self):
        lanes = [(MIRRORMOVE, merge(self.KNOWS, record(0, SWIFT, 0))),                             # replays Swift
                 (MIRRORMOVE, self.KNOWS),                                                         # no record
                 (MIRRORMOVE, merge(record(0, SPIKES, 0), foe('last_move', SPIKES), foe('moves', SPIKES, 1))),   # noMirror
                 (MIRRORMOVE, merge(record(0, SWIFT, 0), foe('last_move', SWIFT))),                # source no longer has it
                 (MIRRORMOVE, merge(record(0, SWIFT, 0), foe('moves', SWIFT, 1))),                 # source's lastMove null
                 (MIRRORMOVE, merge(record(0, SWIFT, 0), foe('last_move', TACKLE), foe('moves', SWIFT, 1))),     # differs: fine
                 (MIRRORMOVE, merge(self.KNOWS, record(0, SWIFT, 2))),                             # source off the field: trimmed
                 (MIRRORMOVE, merge(record(0, HPBUG, 0), foe('last_move', HPBUG), foe('moves', HPBUG, 1),
                                    own('hidden_power_type', FIRE), own('hidden_power_power', 70)))]
        s = self.run_lanes(lanes)
        ok = [True, False, False, False, False, True, False]
        self.assertEqual(self.lost(s, 7), [SWIFT_DAMAGE if x else 0 for x in ok])
        self.assertEqual(self.leaf(s, 'last_attacked_move', 8, side=1), [SWIFT if x else 0 for x in ok] + [HPFIRE])   # R6
        self.assertEqual(self.leaf(s, 'last_move', 8), [MIRRORMOVE] * 8)
        self.assertEqual([self.pp(s, k)[0] for k in range(8)], [9] * 8)
        self.assertEqual((self.leaf(s, 'last_attacked_move', 7)[6], self.leaf(s, 'last_attacker', 7)[6]), (0, -1))

    def test_delayed_attack_sequences(self):
        """Both forced comparisons: a delayed hit from a setter off the field leaves the turn's Swift to replay; from a setter
        still active it is the last entry and noMirror fails Mirror Move."""
        lanes = []
        for delayed in (FUTURESIGHT, DOOMDESIRE):
            lanes += [(MIRRORMOVE, merge(self.KNOWS, record(0, delayed, 3, (SWIFT, 0)))),
                      (MIRRORMOVE, merge(self.KNOWS, record(0, delayed, 0)))]
        self.assertEqual(self.lost(self.run_lanes(lanes), 4), [SWIFT_DAMAGE, 0] * 2)

    def test_two_real_turns(self):
        """The record comes from the step: the foe's Swift, then Mirror Move; against a Substitute it is recorded as well, and
        a Protected or Splash turn leaves nothing to replay."""
        opening = own('moves', SPLASH, 1)
        lanes = [(MIRRORMOVE, merge(opening, foe('moves', SWIFT, 0))),
                 (MIRRORMOVE, merge(opening, foe('moves', SWIFT, 0), own('substitute_hp', 200))),
                 (MIRRORMOVE, merge(own('moves', PROTECT, 1), foe('moves', SWIFT, 0))), (MIRRORMOVE, opening)]
        first = self.run_lanes(lanes, actions=[[1, 0]] * 4)
        self.assertEqual(self.leaf(first, 'last_attacked_move', 4), [SWIFT, SWIFT, 0, 0])
        self.assertEqual(self.leaf(first, 'last_attacker', 4), [0, 0, -1, -1])
        second = self.play(first, self.chance())
        self.assertEqual(self.lost(second, 4), [SWIFT_DAMAGE, SWIFT_DAMAGE, 0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RecordWriteTests(W25Harness, unittest.TestCase):
    def test_what_is_recorded(self):
        """R5: the executed callee and the physical source; not a miss, Protect, immunity, a self or side move."""
        lanes = [(TACKLE, {}), (TACKLE, {}), (TACKLE, foe('moves', PROTECT, 0)), (TACKLE, foe('types', GHOST, 0)),
                 (TACKLE, foe('substitute_hp', 100)), (SPIKES, {}), (TACKLE, foe('hp', 10)), (NATUREPOWER, {'active': [((0,), 2)]})]
        s = self.run_lanes(lanes, accuracy=[94, 95, 0, 0, 0, 0, 0, 0])
        self.assertEqual(self.leaf(s, 'last_attacked_move', 8, side=1), [TACKLE, 0, 0, 0, TACKLE, 0, 0, SWIFT])
        self.assertEqual(self.leaf(s, 'last_attacker', 8, side=1), [0, -1, -1, -1, 0, -1, -1, 2])     # lane 6 fainted
        self.assertEqual(self.lost(s, 1), [TACKLE_DAMAGE])

    def test_soundproof_blocks_roar_before_recording(self):
        # No bench means the control cannot drag the target and erase its new record on departure.
        prior = merge(record(1, SWIFT, 0), {'hp': [((1, mon), 0) for mon in range(1, 6)]})
        s = self.run_lanes([(ROAR, merge(prior, foe('ability', SOUNDPROOF))), (ROAR, prior),
                            (ROAR, foe('ability', SOUNDPROOF))])
        self.assertEqual(self.leaf(s, 'last_attacked_move', 3, side=1), [SWIFT, ROAR, 0])
        self.assertEqual(self.leaf(s, 'last_attacker', 3, side=1), [0, 0, -1])

    def test_mirror_move_copies_only_the_opposing_bide_release(self):
        from gpu_engine import locked_moves
        # Faster Bide stores one Tackle. The slower foe uses Mirror Move on the release turn.
        s = self.run_lanes([(BIDE, merge(foe('moves', TACKLE, 0), foe('moves', MIRRORMOVE, 1)))])
        stored = int(s.bide_damage[0, 0, 0])
        self.assertGreater(stored, 0)
        for turn in (1, 2):
            if turn == 2:
                s = self.play(s, self.chance(), actions=[[0, 2]])  # Splash
            self.assertEqual(int(s.last_attacked_move[0, 1, 0]), 0)
            self.assertEqual(int(s.last_attacker[0, 1, 0]), -1)
        s = self.play(s, self.chance(), actions=[[0, 1]])
        self.assertEqual(self.lost(s, 1), [2 * stored])
        self.assertEqual(int(s.last_attacked_move[0, 1, 0]), BIDE)
        self.assertEqual(int(s.last_attacker[0, 1, 0]), 0)
        self.assertEqual(int(s.locked_move[0, 1, 0, locked_moves.SLOT_BIDE]), BIDE)

    def test_departure_clears_and_nothing_is_copied(self):
        """R8: switch-out and Baton Pass both clear; the Baton entrant starts empty."""
        full = record(0, SWIFT, 0, (TACKLE, 3))
        s = self.run_lanes([(SPLASH, full), (BATONPASS, full), (SPLASH, full)], actions=[[4, 0], [0, 0], [0, 0]])
        paused = np.asarray(s.pending_residual)[:3].tolist()
        self.assertEqual(paused, [False, True, False])
        s = self.play(s, self.chance(), actions=[[0, 0], [4, 0], [0, 0]])
        for name, fill in zip(RECORD, (0, -1, 0, -1)):
            for mon in (0, 1):
                self.assertEqual(self.leaf(s, name, 2, mon=mon), [fill] * 2, (name, mon))
        # Control: a mon that stayed keeps the entry of the still-active source; its older one was trimmed.
        self.assertEqual([self.leaf(s, name, 3)[2] for name in RECORD], [SWIFT, 0, 0, -1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class AssistTests(W25Harness, unittest.TestCase):
    USER = [ASSIST]

    def test_pools(self):
        """Lane 0 a singleton; 1 an empty pool (every teammate move is noassist); 2-3 duplicates, draws 2 and 0; 4 a fainted
        donor; 5 a zero-PP donor; 6 Assist -> Nature Power -> Swift; 7 a short party after a switch (physical 1 is out)."""
        dup = party(0, self.USER, [SPLASH, SWIFT], [SWIFT])
        lanes = [(ASSIST, party(0, self.USER, [], [], [SWIFT])),
                 (ASSIST, party(0, self.USER, [ASSIST, METRONOME], [MIRRORMOVE, SLEEPTALK])), (ASSIST, dup), (ASSIST, dup),
                 (ASSIST, merge(party(0, self.USER, [SWIFT]), {'hp': [((0, 1), 0)]})),
                 (ASSIST, merge(party(0, self.USER, [SWIFT]), {'pp': [((0, 1, 0), 0)]})),
                 (ASSIST, party(0, self.USER, [NATUREPOWER])),
                 (ASSIST, merge(party(0, [SWIFT], self.USER),
                                {'active': [((0,), 1)], 'party_order': [((0,), [1, 0, 2, 3, 4, 5])],
                                 'hp': [((0, k), 0) for k in (2, 3, 4, 5)]}))]
        s = self.run_lanes(lanes, pick=seat(0, [7, 7, 2, 0, 5, 5, 9, 11]))
        self.assertEqual(self.lost(s, 8), [SWIFT_DAMAGE, 0, SWIFT_DAMAGE, 0] + [SWIFT_DAMAGE] * 4)
        self.assertEqual(self.leaf(s, 'last_move', 7), [ASSIST] * 7)
        self.assertEqual([self.pp(s, k)[0] for k in range(7)], [9] * 7)                        # an empty pool is still executed
        self.assertEqual((self.leaf(s, 'last_move', 8, mon=1)[7], self.pp(s, 7, mon=1)[0]), (ASSIST, 9))

    def test_party_order_after_a_switch_and_donor_hidden_power(self):
        """Physical 2 is out after replacing physical 0: Showdown walks [2, 1, 0, 3], so draws 0-2 give Swift, Splash, Tackle.
        A teammate's Hidden Power Bug is the USER's Hidden Power Fire (R6). The other stream changes nothing (R7)."""
        roster = merge(party(0, [SPLASH], [SWIFT], self.USER, [TACKLE]),
                       {'active': [((0,), 2)], 'party_order': [((0,), [2, 1, 0, 3, 4, 5])]})
        fire = merge(party(0, self.USER, [HPBUG]), own('hidden_power_type', FIRE), own('hidden_power_power', 70))
        lanes = [(ASSIST, roster)] * 3 + [(ASSIST, fire)]
        picks = seat(0, [0, 1, 2, 0])
        s = self.run_lanes(lanes, pick=picks)
        self.assertEqual(self.leaf(s, 'last_attacked_move', 4, side=1), [SWIFT, 0, TACKLE, HPFIRE])
        again = self.run_lanes(lanes, pick=picks, met=seat(0, [335] * 8, 17))
        np.testing.assert_array_equal(np.asarray(again.hp), np.asarray(s.hp))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MetronomeTests(W25Harness, unittest.TestCase):
    def test_wired_chains(self):
        """Lanes: Swift; Nature Power that hits and that misses; Hidden Power as the user's own Fire; Assist -> Nature Power ->
        Swift; then Pressure: the known Nature Power slot pays, an unknown one pays nothing, and a direct callee charges
        Metronome's own slot (R4)."""
        press, at = foe('ability', PRESSURE), ORDER.index
        lanes = [(METRONOME, {}), (METRONOME, {}), (METRONOME, {}),
                 (METRONOME, merge(own('hidden_power_type', FIRE), own('hidden_power_power', 70))),
                 (METRONOME, party(0, [METRONOME], [NATUREPOWER])), (METRONOME, merge(press, own('moves', NATUREPOWER, 1))),
                 (METRONOME, press), (METRONOME, press)]
        met = [at('swift'), at('naturepower'), at('naturepower'), at('hiddenpower'), at('assist'), at('naturepower'),
               at('naturepower'), at('swift')]
        s = self.run_lanes(lanes, self.wired, accuracy=[0, 94, 95, 0, 94, 0, 0, 0], met=seat(0, met))
        self.assertEqual(self.leaf(s, 'last_attacked_move', 8, side=1), [SWIFT, SWIFT, 0, HPFIRE, SWIFT, SWIFT, SWIFT, SWIFT])
        self.assertEqual([self.pp(s, k)[:2] for k in range(8)], [[9, 10]] * 5 + [[9, 9], [9, 10], [8, 10]])
        self.assertEqual(self.leaf(s, 'last_move', 8), [METRONOME] * 8)

    def test_boundary_ranks_nested_failures_and_a_known_move(self):
        """Ranks 0 and N-1 (Tackle; Doom Desire, a placeholder here); nested Mirror Move and Assist that fail; a move the user
        already knows is still a candidate in Gen 3."""
        at = ORDER.index
        lanes = [(METRONOME, {}), (METRONOME, {}), (METRONOME, {}), (METRONOME, party(0, [METRONOME])),
                 (METRONOME, own('moves', SWIFT, 1))]
        s = self.run_lanes(lanes, self.wired, met=seat(0, [0, len(ORDER) - 1, at('mirrormove'), at('assist'), at('swift')]))
        self.assertEqual(self.leaf(s, 'last_attacked_move', 5, side=1), [TACKLE, 0, 0, 0, SWIFT])
        self.assertEqual(self.leaf(s, 'last_move', 5), [METRONOME] * 5)
        self.assertEqual([self.pp(s, k)[:2] for k in range(5)], [[9, 10]] * 5)

    def test_unwired_without_an_order(self):
        """R1: the default build guesses no order: Metronome keeps its pre-W25 no-effect placeholder."""
        s = self.run_lanes([(METRONOME, {})] * 3, met=seat(0, [0, 2, 335]))
        self.assertEqual((self.lost(s, 3), self.leaf(s, 'last_move', 3)), ([0] * 3, [METRONOME] * 3))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspensionTests(W25Harness, unittest.TestCase):
    """R7: side 0 Baton Passes and side 1's caller stays queued. The resumed step must replay the paused step's draws."""
    LANES = [(BATONPASS, party(1, [ASSIST], [SWIFT, SPLASH])), (BATONPASS, foe('moves', METRONOME, 0)),
             (BATONPASS, merge(foe('moves', MIRRORMOVE, 0), record(1, SWIFT, 0))), (SPLASH, {})]
    PAUSED = [True, True, True, False]

    def test_saved_draws_replay(self):
        import jax.numpy as j
        old = dict(pick=seat(1, [0, 40, 41, 42], 5), met=seat(1, [30, ORDER.index('swift'), 31, 32], 6))
        new = dict(pick=seat(1, [1, 50, 51, 52], 7), met=seat(1, [33, ORDER.index('splash'), 34, 35], 8))
        paused = self.play(self.build(self.LANES), self.chance(**old), self.wired)
        self.assertEqual(np.asarray(paused.pending_residual)[:4].tolist(), self.PAUSED)
        mask = np.asarray(paused.pending_residual)[:, None]
        for leaf, name in (('caller_pick_draws', 'pick'), ('metronome_draws', 'met')):
            np.testing.assert_array_equal(np.asarray(getattr(paused, leaf)), np.where(mask, old[name], 0), err_msg=leaf)
        actions = [[4, 0]] * 3 + [[0, 0]]
        resumed = self.play(paused, self.chance(**new), self.wired, actions)
        self.assertEqual(np.asarray(resumed.hp)[:3, 0, 1].tolist(), [320 - SWIFT_DAMAGE, 320 - SWIFT_DAMAGE, 320])
        for leaf in ('caller_pick_draws', 'metronome_draws'):
            self.assertFalse(np.asarray(getattr(resumed, leaf))[:3].any(), leaf)
        # Negative control: with the saved copies replaced by the new draws, both callers call Splash.
        swapped = paused._replace(caller_pick_draws=j.asarray(new['pick']), metronome_draws=j.asarray(new['met']))
        swapped = self.play(swapped, self.chance(**old), self.wired, actions)
        self.assertEqual(np.asarray(swapped.hp)[:2, 0, 1].tolist(), [320, 320])
        # R5/R8: lane 2's record names the passer, now off the field. The resume is no turn start; the next step is.
        self.assertEqual([self.leaf(resumed, name, 3, side=1)[2] for name in RECORD[:2]], [SWIFT, 0])
        later = self.play(resumed, self.chance(), self.wired, [[1, 0]] * 3)
        self.assertEqual([self.leaf(later, name, 3, side=1)[2] for name in RECORD[:2]], [0, -1])


# ------------------------------------------------------------------------------------------------ simulator proofs

SCRIPT = r'''
const fs=require('node:fs'),path=require('node:path');
const root=process.argv[1],hooks=process.argv[2];
const {Battle}=require(path.join(root,'dist/sim/battle.js'));
const {PRNG}=require(path.join(root,'dist/sim/prng.js'));
const {Dex}=require(path.join(root,'dist/sim'));
let tape=null,events=[];
require(hooks).install(Battle,PRNG,()=>tape,e=>events.push(e),()=>null,path.join(root,'dist/sim/pokemon.js'));
const order=Dex.forGen(3).moves.all().filter(m=>(!m.isNonstandard||m.isNonstandard==='Unobtainable')&&m.flags.metronome)
  .sort((a,b)=>a.num-b.num).map(m=>m.id);
const row=()=>[0,99,99,99,15,0,0,0,0,0,0,0];
const out={order,cases:{}};
for(const c of JSON.parse(fs.readFileSync(0,'utf8'))){
  tape=null;
  const b=new Battle({formatid:'gen3customgame',seed:[1,2,3,4]});
  c.teams.forEach((team,s)=>b.setPlayer('p'+(s+1),{name:'p'+(s+1),team}));
  // `raw` cases have no tape (Future Sight's impact has no hook yet): likely events happen, crits do not.
  if(c.raw)b.randomChance=(n,d)=>2*n>=d;
  const turns=[];
  c.turns.forEach((turn,k)=>{
    for(const [s,op,...a] of turn.setup){
      const p=b.sides[s].active[0];
      if(op==='boost')p.boosts[a[0]]=a[1];
      else if(op==='volatile'){if(!p.addVolatile(a[0]))throw Error('volatile '+a[0]);}
      else if(op==='sleep'){if(!p.setStatus('slp'))throw Error('sleep');p.statusState.time=4;p.statusState.startTime=4;}
      else throw Error(op);
    }
    if(!c.raw)tape={schema:'pokezero.gpu_chance_tape.v6',nonce:c.name+':'+k,draws:[row(),row()],secondary:[99,99],
      sleep_talk:[0,0],phazing:[59,59],effect:[[15,0,0,0,1],[15,0,0,0,1]],entry_ties:[0,0],resuming:false,
      caller_pick:[turn.pick,0],metronome:[turn.metronome===null?0:order.indexOf(turn.metronome),0]};
    if(tape)tape.draws[0][6]=turn.accuracy;
    events=[];const first=b.log.length,hp=b.sides[1].active[0].hp;let error=null;
    try{b.makeChoices(...turn.choices);}catch(e){error=String(e&&e.message||e);}finally{tape=null;}
    const p=b.sides[0].active[0],q=b.sides[1].active[0],hits=m=>m.attackedBy.map(x=>x.move);
    turns.push({error,roles:events.filter(e=>e.side===0).map(e=>e.role),
      moves:b.log.slice(first).filter(l=>l.startsWith('|move|p1a')).map(l=>l.split('|')[3]),
      spent:Object.fromEntries(p.moveSlots.filter(m=>m.pp<m.maxpp).map(m=>[m.id,m.maxpp-m.pp])),
      last:p.lastMove&&p.lastMove.id,choice:p.volatiles.choicelock?p.volatiles.choicelock.move:null,
      foe:hits(q),own:hits(p),hurt:q.hp<hp});
  });
  out.cases[c.name]=turns;
}
process.stdout.write(JSON.stringify(out));
'''


def mon(species, *moves, ability='No Ability', item='', level=100):
    flat = {k: 31 for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}
    return dict(species=species, ability=ability, item=item, moves=list(moves), level=level, gender='F', nature='Serious',
                evs={k: 0 for k in flat}, ivs=flat)


IDLE = [mon(species, 'sleeptalk') for species in ('Chansey', 'Blissey', 'Jynx', 'Miltank', 'Kangaskhan')]   # noassist only


def togetic(*moves, **kw):                 # faster than Snorlax
    return mon('Togetic', *moves, **kw)


def snorlax(*moves, **kw):
    return mon('Snorlax', *(moves or ('splash',)), **kw)


def turn(p1='move 1', p2='move 1', *setup, accuracy=0, pick=0, metronome=None):
    return dict(choices=[p1, p2], setup=[list(x) for x in setup], accuracy=accuracy, pick=pick, metronome=metronome)


def case(name, lead, foe_lead, *turns, bench=IDLE, foe_bench=IDLE, raw=False):
    return dict(name=name, teams=[[lead, *bench], [foe_lead, *foe_bench]], turns=list(turns), raw=raw)


def simulator_cases():
    np1, press = togetic('naturepower', 'splash'), snorlax(ability='Pressure')
    up = (0, 'boost', 'evasion', 1)
    cases = [case('np_94', np1, snorlax(), turn(accuracy=94)), case('np_95', np1, snorlax(), turn(accuracy=95)),
             case('np_up_60', np1, snorlax(), turn('move 1', 'move 1', up, accuracy=60)),
             case('np_up_80', np1, snorlax(), turn('move 1', 'move 1', up, accuracy=80)),
             case('np_foresight_80', np1, snorlax(), turn('move 1', 'move 1', up, (0, 'volatile', 'foresight'), accuracy=80)),
             case('np_foe_powder_94', np1, snorlax(item='Bright Powder'), turn(accuracy=94)),
             case('np_protect', np1, snorlax('protect'), turn()),
             case('np_substitute', np1, snorlax('substitute', 'splash'), turn('move 2', 'move 1'), turn('move 1', 'move 2')),
             case('np_ghost', np1, mon('Dusclops', 'splash'), turn()),
             case('np_pressure', np1, press, turn()), case('np_pressure_miss', np1, press, turn(accuracy=95)),
             case('np_choice', togetic('naturepower', 'splash', item='Choice Band'), snorlax(), turn()),
             case('st_np_pressure', togetic('sleeptalk', 'naturepower'), press, turn('move 1', 'move 1', (0, 'sleep'))),
             case('st_awake', togetic('sleeptalk', 'naturepower'), snorlax(), turn())]
    for roll in (80, 90):
        cases.append(case(f'np_powder_{roll}', togetic('naturepower', item='Bright Powder'), snorlax(), turn(accuracy=roll)))
    for stage, roll in ((1, 80), (2, 73), (2, 74)):              # 71.25 skips Compound Eyes (72 hit); 57.0 takes it (74 hit)
        cases.append(case(f'np_eyes_up{stage}_{roll}', togetic('naturepower', ability='Compound Eyes'), snorlax(),
                          turn('move 1', 'move 1', (0, 'boost', 'evasion', stage), accuracy=roll)))
    mirror = togetic('mirrormove', 'splash')
    cases += [case('mm_replay', mirror, snorlax('swift', 'splash'), turn('move 2', 'move 1'), turn('move 1', 'move 2')),
              case('mm_none', mirror, snorlax(), turn()),
              case('mm_no_mirror', mirror, snorlax('roleplay', 'splash'), turn('move 2', 'move 1'), turn('move 1', 'move 2')),
              case('mm_protected', togetic('mirrormove', 'protect'), snorlax('swift', 'splash'),
                   turn('move 2', 'move 1'), turn('move 1', 'move 2')),
              case('mm_source_left', mirror, snorlax('swift'), turn('move 2', 'move 1'), turn('move 2', 'switch 2'), turn())]
    for delayed in ('futuresight', 'doomdesire'):
        setter = togetic(delayed, 'swift', 'splash', level=50)
        # Level 100: she must survive the replayed Swift (at most 423 of 641 HP), since a faint empties attackedBy. At
        # level 50 it always knocked her out (at least 660 damage into 325 HP).
        bench = [mon('Chansey', 'swift', 'splash'), *IDLE[1:]]
        user = snorlax('mirrormove', 'splash')
        cases += [case(f'{delayed}_setter_left', user, setter, turn('move 2', 'move 1'), turn('move 2', 'switch 2'),
                       turn('move 2', 'move 1'), turn('move 1', 'move 2'), foe_bench=bench, raw=True),
                  case(f'{delayed}_setter_active', user, setter, turn('move 2', 'move 1'), turn('move 2', 'move 3'),
                       turn('move 2', 'move 2'), turn('move 1', 'move 3'), raw=True)]
    # Roster [Togetic: Splash, Chansey: Swift, Blissey: Assist, Jynx: Tackle]; Blissey replaces Togetic, then uses Assist.
    bench = [mon('Chansey', 'swift'), mon('Blissey', 'assist'), mon('Jynx', 'tackle'), *IDLE[3:]]
    for draw in range(3):
        cases.append(case(f'assist_order_{draw}', togetic('splash'), snorlax(), turn('switch 3'), turn(pick=draw), bench=bench))
    cases += [case('assist_empty', togetic('assist'), snorlax(), turn()),
              case('assist_np', togetic('assist'), snorlax(), turn(), bench=[mon('Chansey', 'naturepower'), *IDLE[1:]])]
    met = togetic('metronome', 'splash')
    np_bench = [mon('Chansey', 'naturepower'), *IDLE[1:]]
    cases += [case('met_swift', met, snorlax(), turn(metronome='swift')),
              case('met_known', togetic('metronome', 'swift'), snorlax(), turn(metronome='swift')),
              case('met_np_miss', met, snorlax(), turn(metronome='naturepower', accuracy=95)),
              case('met_hidden_power', met, snorlax(), turn(metronome='hiddenpower')),
              case('met_mirror_fails', met, snorlax(), turn(metronome='mirrormove')),
              case('met_assist_np', met, press, turn(metronome='assist'), bench=np_bench),
              case('met_np_unknown', met, press, turn(metronome='naturepower')),
              case('met_np_known', togetic('metronome', 'naturepower'), press, turn(metronome='naturepower')),
              case('met_swift_pressure', met, press, turn(metronome='swift'))]
    return cases


NP, SW, MM, MT, AS = 'Nature Power', 'Swift', 'Mirror Move', 'Metronome', 'Assist'
# case: (p1's move lines on the last turn, p1's spent PP over the case, p1's lastMove, the foe's attackedBy moves).
EXPECTED = {
    'np_94': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']), 'np_95': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_up_60': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'np_up_80': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_foresight_80': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'np_foe_powder_94': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'np_powder_80': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'np_powder_90': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_eyes_up1_80': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_eyes_up2_73': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'np_eyes_up2_74': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_protect': ([NP, SW], {'naturepower': 1}, 'naturepower', []),
    'np_substitute': ([NP, SW], {'naturepower': 1, 'splash': 1}, 'naturepower', ['swift']),
    'np_ghost': ([NP, SW], {'naturepower': 1}, 'naturepower', []),
    'np_pressure': ([NP, SW], {'naturepower': 2}, 'naturepower', ['swift']),
    'np_pressure_miss': ([NP], {'naturepower': 1}, 'naturepower', []),
    'np_choice': ([NP, SW], {'naturepower': 1}, 'naturepower', ['swift']),
    'st_np_pressure': (['Sleep Talk', NP, SW], {'sleeptalk': 1, 'naturepower': 1}, 'sleeptalk', ['swift']),
    'st_awake': (['Sleep Talk'], {'sleeptalk': 1}, 'sleeptalk', []),
    'mm_replay': ([MM, SW], {'mirrormove': 1, 'splash': 1}, 'mirrormove', ['swift']),
    'mm_none': ([MM], {'mirrormove': 1}, 'mirrormove', []),
    'mm_no_mirror': ([MM], {'mirrormove': 1, 'splash': 1}, 'mirrormove', []),
    'mm_protected': ([MM], {'mirrormove': 1, 'protect': 1}, 'mirrormove', []),
    'mm_source_left': ([MM], {'mirrormove': 1, 'splash': 2}, 'mirrormove', []),
    'futuresight_setter_left': ([MM, SW], {'mirrormove': 1, 'splash': 3}, 'mirrormove', ['swift']),
    'futuresight_setter_active': ([MM], {'mirrormove': 1, 'splash': 3}, 'mirrormove', []),
    'doomdesire_setter_left': ([MM, SW], {'mirrormove': 1, 'splash': 3}, 'mirrormove', ['swift']),
    'doomdesire_setter_active': ([MM], {'mirrormove': 1, 'splash': 3}, 'mirrormove', []),
    'assist_order_0': ([AS, SW], {'assist': 1}, 'assist', ['swift']), 'assist_order_1': ([AS, 'Splash'], {'assist': 1}, 'assist', []),
    'assist_order_2': ([AS, 'Tackle'], {'assist': 1}, 'assist', ['tackle']),
    'assist_empty': ([AS], {'assist': 1}, 'assist', []), 'assist_np': ([AS, NP, SW], {'assist': 1}, 'assist', ['swift']),
    'met_swift': ([MT, SW], {'metronome': 1}, 'metronome', ['swift']), 'met_known': ([MT, SW], {'metronome': 1}, 'metronome', ['swift']),
    'met_np_miss': ([MT, NP], {'metronome': 1}, 'metronome', []),
    'met_hidden_power': ([MT, 'Hidden Power'], {'metronome': 1}, 'metronome', ['hiddenpower']),
    'met_mirror_fails': ([MT, MM], {'metronome': 1}, 'metronome', []),
    'met_assist_np': ([MT, AS, NP, SW], {'metronome': 1}, 'metronome', ['swift']),
    'met_np_unknown': ([MT, NP, SW], {'metronome': 1}, 'metronome', ['swift']),
    'met_np_known': ([MT, NP, SW], {'metronome': 1, 'naturepower': 1}, 'metronome', ['swift']),
    'met_swift_pressure': ([MT, SW], {'metronome': 2}, 'metronome', ['swift']),
}


def engine_root():
    root = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT') or os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root).resolve() if root and (Path(root) / 'dist/sim/battle.js').is_file() else None


@unittest.skipUnless(NODE and engine_root(), 'requires node and a built Showdown (POKEZERO_ENGINE_SHOWDOWN_ROOT)')
class ChainSimulatorTests(unittest.TestCase):
    """The scenarios above on the simulator itself, through chance_hooks.cjs with W25's two tape streams."""
    @classmethod
    def setUpClass(cls):
        out = subprocess.run([NODE, '-e', SCRIPT, str(engine_root()), str(ROOT / 'gpu_engine/chance_hooks.cjs')],
                             input=json.dumps(simulator_cases()), capture_output=True, text=True, timeout=900)
        if out.returncode:
            raise RuntimeError('simulator run failed: ' + out.stderr[-2000:])
        out = json.loads(out.stdout)
        cls.order, cls.cases = out['order'], out['cases']

    def test_every_case(self):
        self.assertEqual(set(self.cases), set(EXPECTED))
        for name, (moves, spent, last, foe_record) in EXPECTED.items():
            with self.subTest(case=name):
                self.assertEqual([t['error'] for t in self.cases[name]], [None] * len(self.cases[name]))
                end = self.cases[name][-1]
                self.assertEqual((end['moves'], end['spent'], end['last'], end['foe']), (moves, spent, last, foe_record))

    def test_choice_lock_is_the_caller(self):
        self.assertEqual(self.cases['np_choice'][-1]['choice'], 'naturepower')

    def test_draws_are_consumed_only_when_reached(self):
        """R7: one sample per reached caller, a singleton pool included, none for an empty pool."""
        used = {name: [r for t in turns for r in t['roles'] if r in ('caller_pick', 'metronome', 'sleep_talk')]
                for name, turns in self.cases.items()}
        self.assertEqual(used['assist_empty'], [])
        self.assertEqual(used['assist_np'], ['caller_pick'])
        self.assertEqual(used['met_assist_np'], ['metronome', 'caller_pick'])
        self.assertEqual(used['met_swift'], ['metronome'])
        self.assertEqual(used['np_94'], [])

    def test_delayed_impact_keeps_the_older_entry(self):
        """The simulator prunes at the end of turn 3 (its next turn start). Setter gone: only Swift is left. Setter active:
        its delayed hit is the last entry."""
        for delayed in ('futuresight', 'doomdesire'):
            with self.subTest(delayed=delayed):
                self.assertEqual(self.cases[f'{delayed}_setter_left'][2]['own'], ['swift'])
                self.assertEqual(self.cases[f'{delayed}_setter_active'][2]['own'], ['swift', delayed])

    def test_metronome_order_is_complete(self):
        self.assertEqual((len(self.order), len(set(self.order))), (336, 336))
        self.assertEqual((self.order[0], self.order[1], self.order[-1]), ('pound', 'karatechop', 'psychoboost'))
        self.assertEqual(self.order.count('hiddenpower'), 1)


@unittest.skipUnless(HAS_JAX and NODE and engine_root(), 'requires JAX, node and a built Showdown')
class MetronomeOrderSimulatorTests(unittest.TestCase):
    def test_the_wired_table_is_the_simulators_336_moves_in_order(self):
        """R1 on the step's own build: the simulator's nums on every row give its exact ordered list, and so does the list
        itself; a permutation of the nums does not pass as that list."""
        from gpu_engine import caller_wire, callers, move_proof
        facts = move_proof.load_facts(NODE, engine_root())['moves']
        out = subprocess.run([NODE, '-e', w12.METRONOME_SCRIPT, str(engine_root())], check=True, capture_output=True, text=True,
                             timeout=600)
        sim = json.loads(out.stdout)
        names = ['_none', *sorted(facts)]
        rows = [None] + [dict(id=n, flags=facts[n]['flags'], num=sim['nums'].get(n), category=facts[n]['category'])
                         for n in names[1:]]
        md = {'vocabulary': dict(moves=names, types=TYPES), 'moves': rows}
        for given in (md, dict(md, metronome_order=sim['order'])):
            wire = caller_wire.from_metadata(given)
            self.assertEqual(int(wire.table.kind[names.index('metronome')]), callers.KIND_METRONOME)
            self.assertEqual([names[i] for i in np.asarray(wire.table.metronome_moves)], sim['order'])


if __name__ == '__main__':
    unittest.main()
